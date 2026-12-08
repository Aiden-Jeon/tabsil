"""Row ICL positions (`ColumnRowTransformerConfig.icl_row_positions`): off unless configured, the
identity while the gates are 0, only for the tables marked as ordered, the same values through the
train-context path, and read by the forecaster only for weights that have them."""

from __future__ import annotations

from dataclasses import replace

import helpers
import numpy as np
import pandas as pd
import pytest
import torch

from tabsil import TabSilForecaster
from tabsil.inference.ensemble import EnsembleRegressor
from tabsil.models.column_row_transformer import ColumnRowTransformer

BORDERS = torch.linspace(-3, 3, 33)
GATE = "attention.position_gate"


def _pair(seed: int = 0) -> tuple[ColumnRowTransformer, ColumnRowTransformer]:
    """A tiny model without positions and the same weights in a model with them (gates 0)."""
    plain = helpers.tiny_model(seed)
    positioned = ColumnRowTransformer(replace(plain.config, icl_row_positions=True))
    missing, unexpected = positioned.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.endswith(GATE) for k in missing)
    return plain, positioned.eval()


def _set_gates(model: ColumnRowTransformer, value: float) -> None:
    with torch.no_grad():
        for layer in model.icl_layers:
            layer.attention.position_gate.fill_(value)


def _table(b: int = 2, n_train: int = 12, n_test: int = 5, c: int = 3, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, n_train + n_test, c, generator=g), torch.randn(b, n_train, generator=g)


def test_positions_are_off_by_default():
    plain = helpers.tiny_model()
    assert not plain.config.icl_row_positions
    assert not any(name.endswith(GATE) for name, _ in plain.named_parameters())
    _, positioned = _pair()
    gates = [p for name, p in positioned.named_parameters() if name.endswith(GATE)]
    assert len(gates) == positioned.config.nlayers and all(float(g) == 0 for g in gates)


def test_zero_gates_are_the_identity():
    plain, positioned = _pair()
    x, y = _table()
    with torch.no_grad():
        ref = plain(x, y, "regression")
        for ordered in (None, torch.ones(2, dtype=torch.bool)):
            assert torch.equal(positioned(x, y, "regression", ordered=ordered), ref)


def test_gates_move_only_the_ordered_tables():
    plain, positioned = _pair()
    _set_gates(positioned, 0.5)
    x, y = _table()
    with torch.no_grad():
        ref = plain(x, y, "regression")
        out = positioned(x, y, "regression", ordered=torch.tensor([True, False]))
        unmarked = positioned(x, y, "regression")
    assert not torch.allclose(out[0], ref[0])
    assert torch.equal(out[1], ref[1])
    assert torch.equal(unmarked, ref)


def test_train_context_path_continues_the_order():
    """`train_context` + `forward_test` in chunks of one test row equal `forward`: the test rows'
    positions continue after the train rows in every chunk."""
    _, positioned = _pair()
    _set_gates(positioned, 0.3)
    x, y = _table()
    n_train = y.shape[1]
    ordered = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        ref = positioned(x, y, "regression", inference=True, ordered=ordered)
        context = positioned.train_context(x[:, :n_train], y, "regression", ordered=ordered)
        positioned.inference_chunk_cells = 1  # one test row per chunk
        out = positioned.forward_test(x[:, n_train:], context)
        unordered = positioned.forward_test(
            x[:, n_train:], positioned.train_context(x[:, :n_train], y, "regression")
        )
    assert context.ordered is not None and context.ordered.all()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(unordered, ref, atol=1e-3)


def _series(length: int = 60) -> pd.DataFrame:
    t = np.arange(length)
    y = 3 + np.sin(2 * np.pi * t / 12) + 0.02 * t
    ts = pd.date_range("2024-01-01", periods=length, freq="D")
    return pd.DataFrame({"item_id": "s", "timestamp": ts, "target": y})


def _forecast(model, **kwargs) -> pd.DataFrame:
    fc = TabSilForecaster(model, BORDERS, n_estimators=2, **kwargs)
    return fc.fit(_series()).predict(6)


def test_forecaster_marks_its_rows_for_weights_with_positions():
    plain, positioned = _pair()
    _set_gates(positioned, 0.5)
    # weights without positions: the flag changes nothing
    pd.testing.assert_frame_equal(_forecast(plain), _forecast(plain, ordered_rows=False))
    # weights with positions read the time order
    a, b = _forecast(positioned), _forecast(positioned, ordered_rows=False)
    assert not np.allclose(a["predictions"], b["predictions"])


def test_ordered_rows_needs_the_whole_context():
    with pytest.raises(ValueError, match="max_context_rows"):
        EnsembleRegressor(
            helpers.tiny_model(), BORDERS, n_estimators=2, ordered_rows=True, max_context_rows=8
        )
