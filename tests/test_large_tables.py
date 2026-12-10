"""Large tables: the classification context threshold (`context_threshold`), the members'
preprocessing in threads (`n_jobs`), and the GPU budget of the cell state
(`ColumnRowTransformer.state_device_budget`)."""

import numpy as np
import pytest
import torch
from helpers import tiny_model

from tabsil.inference.ensemble import context_rows
from tabsil.models import column_row_transformer as crt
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


def test_the_state_budget_follows_the_gpu(monkeypatch):
    model = tiny_model()
    assert model.interleaved_state_device_bytes is None
    # without CUDA, or on the CPU: the floor (the budget before it followed the GPU)
    assert model.state_device_budget(torch.device("cpu")) == crt.STATE_DEVICE_FLOOR

    class Properties:
        def __init__(self, total):
            self.total_memory = total

    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: Properties(85.5e9))
    assert model.state_device_budget(cuda) == int(crt.STATE_DEVICE_SHARE * 85.5e9)  # about 48 GB
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: Properties(24e9))
    assert model.state_device_budget(cuda) == crt.STATE_DEVICE_FLOOR  # never below the floor
    model.interleaved_state_device_bytes = 1000  # a number is that many bytes
    assert model.state_device_budget(cuda) == 1000
