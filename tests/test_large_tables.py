"""Large tables: the classification context threshold (`context_threshold`), the members'
preprocessing in threads (`n_jobs`, `available_cpus`, `preprocess_batch_bytes`), and the GPU
budget of the cell state (`ColumnRowTransformer.state_device_budget`)."""

import threading
import time

import numpy as np
import pytest
import torch
from helpers import tiny_model

from tabsil.inference import ensemble as ens
from tabsil.inference.ensemble import available_cpus, context_rows
from tabsil.models import column_row_transformer as crt
from tabsil.recipe import with_caller_kwargs
from tabsil.tasks.classification import TabSilClassifier
from tabsil.tasks.regression import TabSilRegressor


def test_the_cap_applies_above_the_threshold():
    rng = np.random.default_rng(0)
    # 150 rows: at or below the threshold every member keeps every row
    assert context_rows(None, 150, 3, 50, "per_member", rng, threshold=200) == [None] * 3
    # 250 rows: above it each member gets the cap
    rows = context_rows(None, 250, 3, 50, "per_member", rng, threshold=200)
    assert [len(r) for r in rows] == [50, 50, 50]
    # no threshold: the cap itself
    assert all(len(r) == 50 for r in context_rows(None, 150, 3, 50, "per_member", rng))
    with pytest.raises(ValueError, match="context_threshold"):
        context_rows(None, 250, 3, 50, "per_member", rng, threshold=40)
    with pytest.raises(ValueError, match="context_threshold"):
        TabSilClassifier(tiny_model(), max_context_rows=50, context_threshold=40)


def _fit_predict(task: str, n_jobs: int | None) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((260, 7)).astype(np.float32)
    score = x[:, :3].sum(1)
    common = {"n_estimators": 4, "max_context_rows": 120, "n_jobs": n_jobs}
    if task == "regression":
        est = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), **common)
        return est.fit(x[:200], score[:200]).predict(x[200:])
    est = TabSilClassifier(tiny_model(), **common)
    return est.fit(x[:200], (score[:200] > 0).astype(int)).predict_proba(x[200:])


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_threads_give_the_same_outputs(task):
    # every member's preprocessing is its own, seeded by the member: threads change no value
    ref = _fit_predict(task, 1)
    np.testing.assert_array_equal(_fit_predict(task, 3), ref)
    np.testing.assert_array_equal(_fit_predict(task, None), ref)
    with pytest.raises(ValueError, match="n_jobs"):
        TabSilClassifier(tiny_model(), n_jobs=0)


def test_a_caller_cap_drops_the_package_threshold():
    defaults = {"max_context_rows": 50_000, "context_threshold": 200_000, "n_estimators": 8}
    # the key is left out (the ensemble's default, None), as `eval.py --max-context-rows` does
    assert with_caller_kwargs(defaults, {"max_context_rows": 30_000}) == {
        "max_context_rows": 30_000,
        "n_estimators": 8,
    }
    both = {"max_context_rows": 30_000, "context_threshold": 90_000}
    assert with_caller_kwargs(defaults, both)["context_threshold"] == 90_000
    assert with_caller_kwargs(defaults, {"n_estimators": 4})["context_threshold"] == 200_000


def test_available_cpus(tmp_path):
    none = tuple(str(tmp_path / name) for name in ("a", "b", "c"))  # no cgroup files
    cpus = available_cpus({}, none)
    assert cpus >= 1
    # OMP_NUM_THREADS bounds it (a list: the first level); an unusable value is ignored
    assert available_cpus({"OMP_NUM_THREADS": "1"}, none) == 1
    assert available_cpus({"OMP_NUM_THREADS": "1,4"}, none) == 1
    assert available_cpus({"OMP_NUM_THREADS": "0"}, none) == cpus
    assert available_cpus({"OMP_NUM_THREADS": "x"}, none) == cpus
    # the container's quota, rounded up (cgroup v2, then v1)
    v2, quota, period = (tmp_path / name for name in ("cpu.max", "quota", "period"))
    files = (str(v2), str(quota), str(period))
    v2.write_text("100000 100000\n")
    assert available_cpus({}, files) == 1
    v2.write_text("max 100000\n")
    assert available_cpus({}, files) == cpus
    v2.unlink()
    quota.write_text("-1\n")
    period.write_text("100000\n")
    assert available_cpus({}, files) == cpus
    quota.write_text("50000\n")
    assert available_cpus({}, files) == 1


class _Concurrency:
    """Wraps `MemberPreprocessor.transform`: counts the calls and the most running at once."""

    def __init__(self, monkeypatch, fail: bool = False):
        self.lock = threading.Lock()
        self.running = self.most = self.started = 0
        self.fail = fail
        original = ens.MemberPreprocessor.transform

        def transform(prep, *args, **kwargs):
            with self.lock:
                self.started += 1
                self.running += 1
                self.most = max(self.most, self.running)
            try:
                time.sleep(0.05)  # long enough for the threads to overlap
                if self.fail:
                    raise RuntimeError("member failed")
                return original(prep, *args, **kwargs)
            finally:
                with self.lock:
                    self.running -= 1

        monkeypatch.setattr(ens.MemberPreprocessor, "transform", transform)


def _table():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((260, 7)).astype(np.float32)
    return x[:200], x[:200, :3].sum(1), x[200:]


def test_the_fit_threads_follow_the_memory_bound(monkeypatch):
    x, y, x_test = _table()
    ref = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), n_estimators=4, n_jobs=1)
    ref = ref.fit(x, y).predict(x_test)
    est = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), n_estimators=4, n_jobs=4)
    # each member's input: 200 rows x 7 columns of float64; the bound holds two of them
    est.preprocess_batch_bytes = 2 * 200 * 7 * 8
    seen = _Concurrency(monkeypatch)
    est.fit(x, y)
    assert seen.started == 4 and seen.most <= 2
    monkeypatch.undo()
    np.testing.assert_array_equal(est.predict(x_test), ref)
    # the bound and the thread count: at least 1, at most the members and the threads
    assert est._members_at_once(8, 10**12) == 1
    assert est._members_at_once(8, 1) == 4  # n_jobs
    assert est._members_at_once(3, 1) == 3


@pytest.mark.parametrize("ahead", [1, 2])
def test_the_test_inputs_are_prepared_a_bounded_number_ahead(monkeypatch, ahead):
    x, y, x_test = _table()
    est = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), n_estimators=6, n_jobs=6)
    est.fit(x, y)
    # members of 60 test rows x 7 columns of float64 prepared ahead of the one asked for
    est.preprocess_batch_bytes = ahead * 60 * 7 * 8
    seen = _Concurrency(monkeypatch)
    with est._test_inputs(x_test) as inputs:
        first = inputs(0)
        time.sleep(0.2)  # the pool works ahead while the caller holds member 0
        assert seen.started == 1 + ahead  # member 0 and the ones ahead, no more
        rest = [inputs(i) for i in range(1, 6)]
    assert seen.started == 6 and seen.most <= ahead and seen.running == 0
    monkeypatch.undo()
    # the same inputs as one member after another
    est.n_jobs = 1
    with est._test_inputs(x_test) as serial_inputs:
        for i, got in enumerate([first, *rest]):
            np.testing.assert_array_equal(got, serial_inputs(i))


def test_the_test_input_pool_stops_on_an_error(monkeypatch):
    x, y, x_test = _table()
    est = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), n_estimators=6, n_jobs=6)
    est.fit(x, y)
    est.preprocess_batch_bytes = 60 * 7 * 8  # one member ahead
    seen = _Concurrency(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="member failed"):
        est.predict(x_test)
    # the members after the look-ahead were never started, and no transform is still running
    assert seen.started <= 2 and seen.running == 0


def test_the_state_budget_follows_the_gpu(monkeypatch):
    model = tiny_model()
    assert model.interleaved_state_device_bytes is None
    # off CUDA: the floor (the budget before it followed the GPU)
    assert model.state_device_budget(torch.device("cpu")) == crt.STATE_DEVICE_FLOOR

    class Properties:
        def __init__(self, total):
            self.total_memory = total

    def gpu(total, free, reserved=0, allocated=0):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (int(free), int(total)))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: int(reserved))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: int(allocated))

    cuda = torch.device("cuda", 0)
    headroom, share = crt.STATE_DEVICE_HEADROOM, crt.STATE_DEVICE_SHARE
    # an otherwise empty 80 GB H100 (85.5 GB): about 47 GB, near the 48 GB measured
    gpu(85.5e9, 84.5e9)
    assert model.state_device_budget(cuda) == int(84.5e9 - headroom)
    assert 46e9 < model.state_device_budget(cuda) <= share * 85.5e9
    # a larger GPU: at most the share
    gpu(141e9, 140e9)
    assert model.state_device_budget(cuda) == int(share * 141e9)
    # a 40 or 48 GB GPU, or a busy one: the floor
    for total, free in ((40e9, 39e9), (48e9, 47e9), (85.5e9, 40e9)):
        gpu(total, free)
        assert model.state_device_budget(cuda) == crt.STATE_DEVICE_FLOOR, total
    # the allocator's unused cache counts as usable
    gpu(85.5e9, 44.5e9, reserved=50e9, allocated=10e9)
    assert model.state_device_budget(cuda) == int(84.5e9 - headroom)
    model.interleaved_state_device_bytes = 1000  # a number is that many bytes
    assert model.state_device_budget(cuda) == 1000


def test_the_host_state_estimate_does_not_touch_cuda(monkeypatch):
    model = tiny_model()

    def refuse(*args, **kwargs):
        raise AssertionError("CUDA was touched")

    for name in ("mem_get_info", "get_device_properties", "current_device", "init"):
        monkeypatch.setattr(torch.cuda, name, refuse)
    token = model.config.emsize * 4
    # a state above the floor counts on the CPU with the default budget (an upper estimate)
    rows = crt.STATE_DEVICE_FLOOR // (100 * token) + 1_000
    assert model.inference_host_state_bytes(rows, 100) == rows * 100 * token
    below = crt.STATE_DEVICE_FLOOR // (100 * token) - 1_000
    assert model.inference_host_state_bytes(below, 100) == 0
    model.interleaved_state_device_bytes = 2 * crt.STATE_DEVICE_FLOOR
    assert model.inference_host_state_bytes(rows, 100) == 0


def _compare_with_full_conversion(monkeypatch, predict):
    """Run the 0.2.4 converter on the entire input before selecting any member's rows."""
    with monkeypatch.context() as patch:
        convert = ens.to_numeric
        patch.setattr(ens, "to_numeric", lambda x, cat, **kwargs: convert(x, cat))
        expected = np.asarray(predict())
    actual = np.asarray(predict())
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    "table", ["float32", "wide", "numeric-frame", "explicit-cat", "mixed", "text"]
)
def test_sampled_fit_matches_full_conversion(monkeypatch, task, table):
    import pandas as pd

    rng = np.random.default_rng(42)
    x = rng.standard_normal((80, 9), dtype=np.float32)
    y = x[:, 0].copy()
    x[::7, 1] = np.nan
    kw = {"n_estimators": 4, "n_jobs": 2, "max_context_rows": 24, "device": "cpu"}
    if table == "wide":
        x = np.asfortranarray(x)[:, ::-1]
        kw["max_features_per_member"] = 4
    elif table == "explicit-cat":
        x[:, 2] = rng.integers(0, 3, len(x))
        kw["categorical_features_indices"] = [2]
    elif table in ("numeric-frame", "mixed", "text"):
        x = pd.DataFrame(x, index=np.arange(len(x))[::-1])
        if table != "numeric-frame":
            x["group"] = pd.Categorical(["a", "b", None, "c"] * 20)
            x["notes"] = ["a red apple", None, "two green apples", "pear"] * 20
            x.iloc[-1, -1] = "unseen"
        if table == "text":
            kw.update(text_features="tfidf", text_features_indices=[10])

    def predict():
        train, test = (
            (x.iloc[:64], x.iloc[64:]) if isinstance(x, pd.DataFrame) else (x[:64], x[64:])
        )
        if task == "regression":
            est = TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), **kw)
            return est.fit(train, y[:64]).predict(test)
        est = TabSilClassifier(tiny_model(), **kw)
        return est.fit(train, y[:64] > 0).predict_proba(test)

    _compare_with_full_conversion(monkeypatch, predict)


def test_sampled_float32_fit_casts_only_member_rows(monkeypatch):
    x, y, _ = _table()
    convert = ens.to_numeric
    prep_fit = ens.MemberPreprocessor.fit
    sizes = []

    def table(values, *args, **kwargs):
        encoded, cats, encoder = convert(values, *args, **kwargs)
        assert encoded is x and cats == [] and encoder is None
        return encoded, cats, encoder

    def fit(prep, rows):
        assert rows.dtype == np.float64 and rows.flags.c_contiguous
        sizes.append(rows.shape)
        return prep_fit(prep, rows)

    monkeypatch.setattr(ens, "to_numeric", table)
    monkeypatch.setattr(ens.MemberPreprocessor, "fit", fit)
    TabSilRegressor(
        tiny_model(), torch.linspace(-4, 4, 33), n_estimators=2, max_context_rows=24, n_jobs=1
    ).fit(x, y)
    assert sizes == [(24, 7), (24, 7)]


@pytest.mark.parametrize("task", ["causal", "forecast", "impute"])
def test_task_outputs_match_full_conversion(monkeypatch, task):
    import pandas as pd

    from tabsil.tasks.causal import TabSilCATE
    from tabsil.tasks.forecast import TabSilForecaster
    from tabsil.tasks.unsupervised import TabSilUnsupervised

    x = np.random.default_rng(17).standard_normal((64, 3), dtype=np.float32)
    borders = torch.linspace(-4, 4, 33)
    options = {"n_estimators": 2, "max_context_rows": 16, "device": "cpu"}

    def predict():
        if task == "causal":
            est = TabSilCATE(tiny_model(), borders, learner="t", **options)
            return est.fit(x[:56], np.arange(56) % 2, x[:56, 1]).effect(x[56:])
        if task == "forecast":
            frame = pd.DataFrame(
                {
                    "item_id": "s",
                    "timestamp": pd.date_range("2024-01-01", periods=64),
                    "target": x[:, 0],
                }
            )
            est = TabSilForecaster(tiny_model(), borders, **options)
            return est.fit(frame).predict(3).select_dtypes("number").to_numpy()
        est = TabSilUnsupervised(tiny_model(), borders, categorical_features=[], **options)
        test = x[56:].copy()
        test[:, 0] = np.nan
        return est.fit(x[:56]).impute(test)

    _compare_with_full_conversion(monkeypatch, predict)
