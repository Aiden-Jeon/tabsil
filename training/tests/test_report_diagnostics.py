"""The technical report's diagnostic switches (`training/scripts/report_checks/diagnostics.py`,
eval.py `--log-n`, `--no-autocast`, `--no-cudnn-attention`, `--attention-stats`): off by default
they change nothing; on, they do what the report's runs assume, including the identity that a
k-times repeated context equals the context with the temperature of k n keys."""

import copy
import json
import math

import numpy as np
import pytest
import torch
import train_helpers as helpers

from tabsil.inference.ensemble import EnsembleClassifier, EnsembleRegressor


def _diagnostics():
    return helpers.load_script("scripts/report_checks/diagnostics.py", "report_diagnostics_test")


def _eval_script():
    return helpers.load_script("scripts/eval.py", "eval_script_report_diagnostics")


def _tables(n=9, m=5, c=4, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, n + m, c, generator=g, dtype=dtype)
    y_reg = torch.randn(1, n, generator=g, dtype=dtype)
    y_cls = torch.randint(0, 3, (1, n), generator=g).to(dtype)
    return x, y_reg, y_cls


def test_parse_log_n():
    d = _diagnostics()
    assert d.parse_log_n("icl=cap:8293,summary=set:200000") == {
        "icl": ("cap", 8293.0),
        "summary": ("set", 200000.0),
    }
    assert d.parse_log_n("icl=mult:0.8") == {"icl": ("mult", 0.8)}
    for bad in ("icl=cap", "foo=cap:3", "icl=scale:2", "icl=set:0", "icl=mult:-1", ""):
        with pytest.raises(ValueError):
            d.parse_log_n(bad)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_a_cap_above_the_key_count_changes_nothing(task):
    d = _diagnostics()
    model = helpers.tiny_model()
    x, y_reg, y_cls = _tables(dtype=torch.float32)
    y = y_reg.float() if task == "regression" else y_cls.float()
    capped = copy.deepcopy(model)
    changed = d.apply_log_n(capped, {g: ("cap", 1e9) for g in ("icl", "summary", "decoder", "row")})
    assert changed == {"icl": 2, "summary": 1, "decoder": 1, "row": 1}
    with torch.no_grad():
        assert torch.equal(capped(x, y, task), model(x, y, task))


@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("k", [2, 3])
def test_the_temperature_of_kn_keys_equals_the_k_times_repeated_context(task, k):
    # Section 8.3.6 of the report: identical copies cancel in every softmax over train rows, so
    # the repeated context differs from the plain one only in the key count of the temperatures
    d = _diagnostics()
    model = helpers.tiny_model().double()
    n = 9
    x, y_reg, y_cls = _tables(n=n)
    y = y_reg if task == "regression" else y_cls
    train, test = x[:, :n], x[:, n:]
    repeated = torch.cat([train.repeat(1, k, 1), test], dim=1)
    groups = ("icl", "summary", "decoder") if task == "classification" else ("icl", "summary")
    tempered = copy.deepcopy(model)
    d.apply_log_n(tempered, {g: ("set", k * n) for g in groups})
    with torch.no_grad():
        want = model(repeated, y.repeat(1, k), task)
        got = tempered(x, y, task)
        plain = model(x, y, task)
    # float64 throughout, except the retrieval decoder, which computes its scores, softmax and
    # label average in float32 (`RetrievalDecoder.forward`)
    tol = 1e-10 if task == "regression" else 1e-6
    assert torch.allclose(got, want, atol=tol, rtol=0), (got - want).abs().max()
    # and the temperature does matter: the plain context is far further from the repeated one
    assert (plain - want).abs().max() > 100 * tol


def test_mult_is_a_power_of_the_key_count():
    d = _diagnostics()
    model = helpers.tiny_model().double()
    x, y, _ = _tables(n=9)
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    d.apply_log_n(a, {"icl": ("mult", 2.0)})
    d.apply_log_n(b, {"icl": ("set", 81)})
    with torch.no_grad():
        assert torch.equal(a(x, y, "regression"), b(x, y, "regression"))
    assert d.effective_keys("mult", 0.5, 400) == pytest.approx(20.0)
    assert d.effective_keys("cap", 8293, 200_000) == 8293.0
    assert d.effective_keys("cap", 8293, 50) == 50.0


def test_log_n_is_applied_once():
    d = _diagnostics()
    model = helpers.tiny_model()
    d.apply_log_n(model, {"icl": ("cap", 10)})
    with pytest.raises(RuntimeError):
        d.apply_log_n(model, {"icl": ("cap", 10)})


def _regression_data(n_train=40, n_test=10, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_train + n_test, 5))
    y = X[:, 0] + 0.3 * rng.normal(size=n_train + n_test)
    return X[:n_train], y[:n_train], X[n_train:]


def test_float32_forwards_keep_cpu_predictions():
    d = _diagnostics()
    model = helpers.tiny_model()
    X, y, X_test = _regression_data()
    kw = {"n_estimators": 4, "device": "cpu"}
    base = EnsembleRegressor(model, torch.linspace(-4, 4, 51), **kw).fit(X, y)
    f32 = EnsembleRegressor(model, torch.linspace(-4, 4, 51), **kw)
    d.force_float32(f32)
    f32.fit(X, y)
    assert f32.train_context is False and f32.contexts_ is None
    with f32._forward_mode(10):
        assert not torch.is_autocast_enabled("cpu")
    np.testing.assert_allclose(f32.predict(X_test), base.predict(X_test), rtol=1e-5, atol=1e-6)


def test_no_cudnn_attention_lifts_the_threshold():
    d = _diagnostics()
    est = EnsembleClassifier(helpers.tiny_model(), n_estimators=2)
    d.no_cudnn_attention(est)
    assert est.cudnn_attention_pairs == math.inf
    assert EnsembleClassifier.cudnn_attention_pairs == 1 << 31  # the class default is untouched


def _by_member(rows: list[dict]) -> dict:
    # (member ordinal, layer, head) -> line: a stored-context prediction runs the members as one
    # batch (forward 0, member i), the joint path one forward per member (forward i, member 0)
    order = sorted({(r["forward"], r["member"]) for r in rows})
    ordinal = {key: i for i, key in enumerate(order)}
    return {(ordinal[(r["forward"], r["member"])], r["layer"], r["head"]): r for r in rows}


@pytest.mark.parametrize("train_context", [True, False])
def test_the_attention_probe_records_without_changing_predictions(tmp_path, train_context):
    d = _diagnostics()
    X, y, X_test = _regression_data()
    borders = torch.linspace(-4, 4, 51)
    kw = {"n_estimators": 4, "device": "cpu", "train_context": train_context}
    want = EnsembleRegressor(helpers.tiny_model(), borders, **kw).fit(X, y).predict(X_test)
    model = helpers.tiny_model()
    path = tmp_path / "attention.jsonl"
    probe = d.AttentionProbe(path, queries=6)
    probe.install(model)
    est = d.ProbeTagged(EnsembleRegressor(model, borders, **kw), probe)
    got = est.fit(X, y).predict(X_test)
    np.testing.assert_array_equal(got, want)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    cfg = model.config
    # every member, row ICL layer and head once (one prediction)
    assert len(lines) == len(_by_member(lines)) == 4 * cfg.nlayers * cfg.nhead
    for r in lines:
        assert r["n_keys"] == 40 and r["queries"] == 6
        assert r["fit"] == 0 and r["train_rows"] == 40 and r["features"] == 5
        assert 1 - 1e-6 <= r["neff_q10"] <= r["neff_median"] <= r["neff_q90"] <= 40 + 1e-6
        assert 0 <= r["entropy_mean"] <= math.log(40) + 1e-6
        assert math.exp(r["log_neff_mean"]) <= math.exp(r["entropy_mean"]) * (1 + 1e-6)


def test_the_probe_reads_the_same_attention_on_both_paths(tmp_path):
    # the statistics of the stored-context path and of the joint forward agree (same queries and
    # keys, other matrix shapes)
    d = _diagnostics()
    X, y, X_test = _regression_data()
    out = {}
    for train_context in (True, False):
        model = helpers.tiny_model()
        path = tmp_path / f"attention_{train_context}.jsonl"
        probe = d.AttentionProbe(path, queries=6)
        probe.install(model)
        kw = {"n_estimators": 2, "device": "cpu", "train_context": train_context}
        d.ProbeTagged(EnsembleRegressor(model, torch.linspace(-4, 4, 51), **kw), probe).fit(
            X, y
        ).predict(X_test)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        out[train_context] = {k: r["neff_median"] for k, r in _by_member(rows).items()}
    assert out[True].keys() == out[False].keys()
    for key, value in out[True].items():
        assert out[False][key] == pytest.approx(value, rel=1e-4)


def test_eval_flags_are_off_by_default_and_enter_the_fingerprint(monkeypatch, tmp_path):
    script = _eval_script()
    model, borders = helpers.tiny_model(), torch.linspace(-4, 4, 51)
    monkeypatch.setattr(script, "load_model", lambda *a, **k: (copy.deepcopy(model), borders))
    monkeypatch.setattr(script, "weights_digest", lambda model, borders=None: "0" * 40)
    hub = "hf://aiden-jeon/tabsil"
    paths = {"classification": hub, "regression": hub}
    base = ["--suite", "beyondarena", "--classifier-path", hub, "--regressor-path", hub]
    args = script.parse_args([*base, "--out-dir", str(tmp_path)])
    assert script.diagnostic_settings(args) == {}
    _, factories = script.arena_estimator_factory(args, paths)
    plain = json.loads(script.arena_fingerprint(args, paths, factories))
    assert not {"log_n", "no_autocast", "no_cudnn_attention", "attention_stats"} & set(plain)
    flags = [
        "--log-n",
        "icl=cap:8293,summary=cap:8293",
        "--no-autocast",
        "--no-cudnn-attention",
        "--attention-stats",
        "64",
    ]
    args = script.parse_args([*base, *flags, "--out-dir", str(tmp_path)])
    assert script.diagnostic_settings(args) == {
        "log_n": "icl=cap:8293,summary=cap:8293",
        "no_autocast": True,
        "no_cudnn_attention": True,
        "attention_stats": 64,
    }
    make, factories = script.arena_estimator_factory(args, paths)
    value = json.loads(script.arena_fingerprint(args, paths, factories))
    assert {k: value[k] for k in script.diagnostic_settings(args)} == script.diagnostic_settings(
        args
    )
    # the model of each task got the temperatures and the probe; the estimators the switches
    reg = factories["regression"].model
    assert reg.icl_layers[0].attention.log_scale._report_log_n_rule == ("cap", 8293.0)
    assert reg.column_blocks[0].summarize.log_scale._report_log_n_rule == ("cap", 8293.0)
    assert getattr(reg.row_blocks[0].attention.log_scale, "_report_log_n_rule", None) is None
    assert reg._report_probe is not None
    est = make("regression", [])
    assert type(est).__name__ == "ProbeTagged"
    inner = est.estimator
    assert inner.train_context is False and inner.cudnn_attention_pairs == math.inf
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--attention-stats", "8", "--shards", "2"])
    with pytest.raises(SystemExit):
        script.parse_args([*base, "--log-n", "icl=cap"])
