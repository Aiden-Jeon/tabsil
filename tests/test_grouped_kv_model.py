"""Opt-in model contract: task shapes, gradients, transfer and serialization."""

import pytest
import torch
import torch.nn.functional as F
from helpers import tiny_model

from tabsil import hub, models
from tabsil.models import column_row_transformer as backbone
from tabsil.models.grouped_kv_column_row_transformer import (
    GroupedKVColumnRowTransformer,
    GroupedKVColumnRowTransformerConfig,
)


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_transfer_forward_backward_and_cached_queries(groups, task):
    source = tiny_model(nhead=4)
    model = GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=groups)
    assert model.num_parameters() == source.num_parameters()
    assert model.state_dict().keys() == source.state_dict().keys()
    for key, tensor in source.state_dict().items():
        assert torch.equal(model.state_dict()[key], tensor)
    torch.manual_seed(7)
    x = torch.randn(2, 9, 3)
    x[0, 1, 0] = torch.nan
    y = torch.randint(0, 3, (2, 5)).float() if task == "classification" else torch.randn(2, 5)
    output = model(x, y, task)
    assert output.shape == (2, 4, 3 if task == "classification" else 999)
    assert torch.isfinite(output).all()
    loss = (
        F.cross_entropy(output.flatten(0, 1), torch.arange(8) % 3)
        if task == "classification"
        else (output - 0.7).square().mean()
    )
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert model.icl_layers[0].attention.qkv.weight.grad.abs().sum() > 0
    with torch.no_grad():
        if groups == 1:
            torch.testing.assert_close(output, source(x, y, task), rtol=0, atol=0)
        context = model.train_context(x[:, :5], y, task)
        assert all(k.shape[1] == groups for k, _ in context.icl_kv)
        torch.testing.assert_close(output, model.forward_test(x[:, 5:], context))
        # Force the row/column chunk path, with learned (nonzero) branches.
        model.inference_chunk_cells = 6
        model.inference_column_chunk = 2
        torch.testing.assert_close(output, model(x, y, task, inference=True), atol=2e-5, rtol=2e-5)
        # Other query values, order and batch size cannot change this query's answer.
        one = torch.cat([x[:, :5], x[:, 7:8]], dim=1)
        torch.testing.assert_close(output[:, 2:3], model(one, y, task))


def test_registry_checkpoint_and_local_hub_roundtrip(tmp_path):
    model = GroupedKVColumnRowTransformer.from_shared(tiny_model(), query_kv_heads=2)
    borders = torch.linspace(-4, 4, 33)
    models.save_checkpoint(tmp_path / "model.pt", model, borders)
    local = hub.save_pretrained(model, borders, tmp_path / "hub")
    for loaded, actual_borders in (
        models.load_checkpoint(tmp_path / "model.pt"),
        hub.from_pretrained(local),
    ):
        assert isinstance(loaded, GroupedKVColumnRowTransformer)
        assert loaded.config == model.config
        assert all(layer.attention.query_kv_heads == 2 for layer in loaded.icl_layers)
        torch.testing.assert_close(actual_borders, borders)
        for key, tensor in model.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], tensor)


@pytest.mark.parametrize("groups", [0, -1, 3, 8, True, 2.0])
def test_config_rejects_invalid_group_counts(groups):
    with pytest.raises(ValueError, match="query_kv_heads"):
        GroupedKVColumnRowTransformerConfig.tiny(nhead=4, query_kv_heads=groups)


def test_transfer_rejects_an_already_modified_model_and_preserves_dtype():
    source = tiny_model().double()
    model = GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=1)
    assert next(model.parameters()).dtype == torch.float64
    with pytest.raises(ValueError, match="unmodified"):
        GroupedKVColumnRowTransformer.from_shared(model, query_kv_heads=1)
    source.icl_layers[0].attention.query_kv_heads = 2
    with pytest.raises(ValueError, match="unmodified"):
        GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=1)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grouped_activation_checkpointing_preserves_gradients(task, monkeypatch):
    # The stage2 training route recomputes these attentions in backward. Compare
    # with the same decoder arithmetic so this isolates checkpointing, not fusion.
    monkeypatch.setattr(backbone, "CHECKPOINT_FUSED_DECODER", False)
    model = GroupedKVColumnRowTransformer.from_shared(tiny_model(), query_kv_heads=2).train()
    x = torch.randn(1, 8, 3)
    y = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.float32)
    gradients = []
    outputs = []
    for threshold in (None, 0):
        model.zero_grad(set_to_none=True)
        model.activation_checkpointing_rows = threshold
        output = model(x, y, task)
        output.square().mean().backward()
        outputs.append(output.detach())
        gradients.append(
            {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        )
    torch.testing.assert_close(*outputs)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name])
