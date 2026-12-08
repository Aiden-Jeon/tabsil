"""Bounded keys in the row ICL of training forwards: `ColumnRowTransformer.training_bounds`
(`TrainingBounds`) and the training setting `TrainConfig.bounded_keys_min_train_rows`. Off, below
the threshold, in validation and in inference the forward is unchanged; on, context rows read
the anchors only, test rows the anchors and their nearest train rows, each softmax with its own
temperature."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import train_helpers as helpers

from tabsil.models import column_row_transformer as M
from tabsil.models import randomize_zero_weights
from tabsil_train.training.config import TrainConfig
from tabsil_train.training.loop import train


def _model() -> M.ColumnRowTransformer:
    torch.manual_seed(0)
    model = M.ColumnRowTransformer(M.ColumnRowTransformerConfig.tiny())
    return randomize_zero_weights(model).train()


def _batch(task: str, b: int = 2, r: int = 60, c: int = 5, n_train: int = 45):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, r, c, generator=g)
    if task == "classification":
        return x, torch.randint(0, 3, (b, n_train), generator=g).float()
    return x, torch.randn(b, n_train, generator=g)


def test_counts():
    bounds = M.TrainingBounds(2_048)
    assert bounds.counts(50_000) == (6_144, 2_048)  # the study's inference setting
    assert bounds.counts(2_048) == (252, 84)
    assert bounds.counts(2_047) is None
    assert M.TrainingBounds(10, 0.5, 0.0).counts(10) == (5, 0)
    for bad in ((1,), (10, 0.0), (10, 0.6, 0.4), (10, 0.5, -0.1)):
        with pytest.raises(ValueError):
            M.TrainingBounds(*bad)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_unchanged_below_the_threshold_and_outside_training(task):
    model = _model()
    x, y = _batch(task)
    ref = model(x, y, task)
    model.training_bounds = M.TrainingBounds(46)  # 45 train rows: not bounded
    assert torch.equal(model(x, y, task), ref)
    model.training_bounds = M.TrainingBounds(2, 0.3, 0.1)
    assert not torch.allclose(model(x, y, task), ref, atol=1e-4)
    # validation and inference read every row
    model.eval()
    with torch.no_grad():
        for inference in (False, True):
            model.training_bounds = None
            dense = model(x, y, task, inference=inference)
            model.training_bounds = M.TrainingBounds(2, 0.3, 0.1)
            assert torch.equal(model(x, y, task, inference=inference), dense)


def _reference_attention(a: M.Attention, x, n_ctx, anchors, allowed):
    """The bounded row ICL attention written out in float64: context rows over the first
    `anchors` rows with every head, test rows over `allowed` (B, T, n_ctx) with the first head's
    keys and values, each with its own temperature."""
    b, length, dim = x.shape
    heads, d = a.nhead, dim // a.nhead
    w = a.qkv.weight.double()
    x = x.double()

    def split(t):
        return t.view(b, -1, heads, d).transpose(1, 2)

    q = a.q_norm(split(x @ w[:dim].T))
    k = a.k_norm(split(x[:, :n_ctx] @ w[dim : 2 * dim].T))
    v = split(x[:, :n_ctx] @ w[2 * dim :].T)
    t = length - n_ctx
    keys_per_test = allowed.sum(-1)
    assert (keys_per_test == keys_per_test.flatten()[0]).all()
    qc = a.log_scale(q[:, :, :n_ctx], anchors)
    qt = a.log_scale(q[:, :, n_ctx:], int(keys_per_test.flatten()[0]))
    sc = qc @ k[:, :, :anchors].transpose(-1, -2) / math.sqrt(d)
    ctx = torch.softmax(sc, -1) @ v[:, :, :anchors]
    st = qt @ k[:, :1].transpose(-1, -2) / math.sqrt(d)  # (B, H, T, n_ctx)
    st = st.masked_fill(~allowed[:, None], float("-inf"))
    test = torch.softmax(st, -1) @ v[:, :1]
    out = torch.cat([ctx, test], dim=2).transpose(1, 2).reshape(b, length, dim)
    assert t == test.shape[2]
    return out @ a.out.weight.double().T


def test_bounded_attention_matches_the_written_out_form():
    model = _model()
    x, y = _batch("regression")
    n_ctx = y.shape[1]
    model.training_bounds = M.TrainingBounds(2, 0.2, 0.15)
    with torch.no_grad():
        rows = model._rows(x, y, "regression")
        rows = rows + model._target("icl", "regression", y, x.shape[1], rows)
        bounds = model._training_bounds(rows, n_ctx)
        a = model.icl_layers[0].attention
        normed = model.icl_layers[0].attention_norm(rows)
        got = a(
            normed,
            n_context=n_ctx,
            anchors=bounds.anchors,
            test_keys=bounds.test_keys,
            test_mask=bounds.icl_mask,
        )
        allowed = torch.isfinite(bounds.decoder_mask[:, 0])
        ref = _reference_attention(a, normed, n_ctx, bounds.anchors, allowed)
    assert bounds.anchors == 9 and bounds.test_keys == 9 + 7
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-6)


def test_neighbours_are_the_nearest_by_the_first_key_head():
    model = _model()
    x, y = _batch("classification")
    n_ctx = y.shape[1]
    model.training_bounds = M.TrainingBounds(2, 0.2, 0.15)
    with torch.no_grad():
        rows = model._rows(x, y, "classification")
        rows = rows + model._target("icl", "classification", y, x.shape[1], rows)
        bounds = model._training_bounds(rows, n_ctx)
        layer = model.icl_layers[0]
        a = layer.attention
        dim = rows.shape[-1]
        d = dim // a.nhead
        k0 = a.k_norm(
            torch.nn.functional.linear(layer.attention_norm(rows), a.qkv.weight[dim : dim + d])
        )
        scores = k0[:, n_ctx:] @ k0[:, bounds.anchors : n_ctx].transpose(1, 2)
    allowed = torch.isfinite(bounds.decoder_mask[:, 0])  # (B, T, n_ctx)
    assert allowed[:, :, : bounds.anchors].all()
    assert (allowed.sum(-1) == bounds.test_keys).all()
    near = scores.topk(bounds.test_keys - bounds.anchors, dim=-1).indices + bounds.anchors
    expected = torch.zeros_like(allowed)
    expected[:, :, : bounds.anchors] = True
    expected.scatter_(2, near, True)
    assert torch.equal(allowed, expected)
    # the row ICL mask is the same set, folded over the heads as the test queries are
    b, t = allowed.shape[:2]
    folded = torch.isfinite(bounds.icl_mask).view(b, a.nhead, t, n_ctx)
    assert torch.equal(folded, allowed[:, None].expand_as(folded))
    assert bounds.icl_mask.stride(-2) % 16 == 0


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_bounded_forward_trains(task):
    model = _model()
    x, y = _batch(task)
    model(x, y, task).square().mean().backward()
    dense = {n for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    model.training_bounds = M.TrainingBounds(2, 0.2, 0.1)
    out = model(x, y, task)
    assert torch.isfinite(out).all()
    out.square().mean().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == dense
    assert all(torch.isfinite(g).all() for g in grads.values())


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_with_activation_checkpointing(task):
    # the bounds pass through the recomputed blocks: the same loss and gradients
    model = _model()
    model.training_bounds = M.TrainingBounds(2, 0.2, 0.1)
    x, y = _batch(task)
    results = []
    for rows in (None, 0):
        model.activation_checkpointing_rows = rows
        model.zero_grad(set_to_none=True)
        loss = model(x, y, task).square().mean()
        loss.backward()
        results.append(
            (loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None])
        )
    (l0, g0), (l1, g1) = results
    assert torch.equal(l0, l1)
    assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(g0, g1, strict=True))


def test_config():
    config = helpers.tabsil_smoke()
    assert config.bounded_keys_min_train_rows is None and config.training_bounds() is None
    on = replace(config, bounded_keys_min_train_rows=2_048)
    assert on.training_bounds() == M.TrainingBounds(2_048)
    with pytest.raises(ValueError):
        replace(config, bounded_keys_min_train_rows=100, bounded_anchors_fraction=0.0)
    # not part of the model config (checkpoint file, config.json)
    assert not hasattr(on.model_config(), "bounded_keys_min_train_rows")


def _smoke(**changes) -> TrainConfig:
    small = dict(
        max_features=6,
        min_rows=48,
        max_rows=80,
        max_cells=80 * 6,
        log_uniform_rows=True,
        steps=4,
        warmup_steps=1,
        val_every=2,
        log_every=1,
        checkpoint_every=2,
        keep_every=None,
        collapse_threshold=None,
        border_datasets=20,
    )
    return replace(helpers.tabsil_smoke(), **{**small, **changes})


def test_training_loop(tmp_path, monkeypatch):
    # the loop sets the bounds on its model: training losses change, validation (dense) at step 0
    # of the first validation is the same weights' and therefore equal
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    off = train(_smoke(), tmp_path / "off", mlflow_log=False)
    on = train(_smoke(bounded_keys_min_train_rows=10), tmp_path / "on", mlflow_log=False)
    assert all(np.isfinite(on["history"]["train_loss"]))
    assert on["history"]["train_loss"][0] != off["history"]["train_loss"][0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="block compile needs a GPU")
def test_training_loop_compiled(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    config = _smoke(
        bounded_keys_min_train_rows=10, activation_checkpointing_rows=60, compile=True, stop_step=3
    )
    out = train(config, tmp_path, mlflow_log=False)
    assert all(np.isfinite(out["history"]["train_loss"]))
