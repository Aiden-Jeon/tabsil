"""Query-facing grouped KV attention: numerical reference, leakage and cache contracts."""

import pytest
import torch
import torch.nn.functional as F

from tabsil.models import randomize_zero_weights
from tabsil.models.column_row_transformer import (
    Attention,
    ColumnRowTransformer,
    ColumnRowTransformerConfig,
)


def _attention(groups):
    torch.manual_seed(71)
    return Attention(32, 4, temperature="logscale", zero_out=False, query_kv_heads=groups)


@pytest.mark.parametrize("groups", (1, 2, 4))
def test_grouped_queries_match_explicit_repeated_kv_reference(groups):
    attention = _attention(groups)
    x = torch.randn(2, 10, 32)
    n = 6
    w = attention.qkv.weight
    q = attention.q_norm(attention._heads(F.linear(x, w[:32])))
    k = attention.k_norm(attention._heads(F.linear(x[:, :n], w[32:64])))
    v = attention._heads(F.linear(x[:, :n], w[64:]))
    q = attention.log_scale(q, n)
    # Each adjacent group of H/G query heads uses one of the first G support KV heads.
    # This deliberately repeats KV tensors, unlike the implementation's folded queries.
    keys = k[:, :groups].repeat_interleave(4 // groups, dim=1)
    values = v[:, :groups].repeat_interleave(4 // groups, dim=1)
    support = F.scaled_dot_product_attention(q[:, :, :n], k, v)
    queries = F.scaled_dot_product_attention(q[:, :, n:], keys, values)
    combined = torch.cat((support, queries), dim=2).transpose(1, 2).reshape(2, 10, 32)
    expected = attention.out(combined)
    torch.testing.assert_close(attention(x, n_context=n), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("groups", (1, 2, 4))
def test_grouped_cache_matches_direct_and_query_chunks(groups):
    attention = _attention(groups)
    x = torch.randn(2, 11, 32)
    n = 6
    direct = attention(x, n_context=n)
    support, k, v = attention.forward_context(x[:, :n])
    assert k.shape == v.shape == (2, groups, n, 8)
    torch.testing.assert_close(support, direct[:, :n])
    cached = attention.forward_queries(x[:, n:], k, v, n)
    chunks = torch.cat(
        [attention.forward_queries(x[:, i : i + 1], k, v, n) for i in range(n, x.shape[1])],
        dim=1,
    )
    torch.testing.assert_close(cached, direct[:, n:])
    torch.testing.assert_close(chunks, cached)
    # The cached tensors own only G heads, rather than views retaining all H heads.
    assert k.untyped_storage().nbytes() == k.numel() * k.element_size()
    assert v.untyped_storage().nbytes() == v.numel() * v.element_size()


@pytest.mark.parametrize("groups", (1, 2, 4))
def test_grouped_attention_queries_use_support_only(groups):
    attention = _attention(groups)
    x = torch.randn(2, 10, 32, requires_grad=True)
    n = 6
    out = attention(x, n_context=n)
    out[:, n].square().sum().backward()
    assert x.grad[:, :n].abs().sum() > 0
    assert x.grad[:, n].abs().sum() > 0
    assert torch.count_nonzero(x.grad[:, n + 1 :]) == 0
    changed = x.detach().clone()
    changed[:, n + 1] += torch.randn_like(changed[:, n + 1]) * 20
    other = attention(changed, n_context=n)
    keep = [i for i in range(x.shape[1]) if i != n + 1]
    assert torch.equal(out[:, keep], other[:, keep])
    assert not torch.equal(out[:, n + 1], other[:, n + 1])
    permutation = torch.tensor([3, 0, 2, 1])
    permuted = torch.cat((x[:, :n], x[:, n:][:, permutation]), dim=1)
    torch.testing.assert_close(attention(permuted, n_context=n)[:, n:], out[:, n:][:, permutation])


def test_group_count_leaves_support_self_attention_and_parameter_shapes_unchanged():
    x = torch.randn(2, 10, 32)
    baseline = _attention(1)
    for groups in (2, 4):
        grouped = _attention(groups)
        grouped.load_state_dict(baseline.state_dict(), strict=True)
        assert grouped.state_dict().keys() == baseline.state_dict().keys()
        assert torch.equal(grouped(x), baseline(x))
        assert torch.equal(grouped(x, n_context=6)[:, :6], baseline(x, n_context=6)[:, :6])


def test_grouped_queries_reject_a_cache_with_the_wrong_head_count():
    attention = _attention(2)
    x = torch.randn(2, 10, 32)
    _, k, v = attention.forward_context(x[:, :6])
    with pytest.raises(ValueError, match="2 cached key/value heads"):
        attention.forward_queries(x[:, 6:], k[:, :1], v[:, :1], 6)


@pytest.mark.parametrize("groups", (0, -1, 3, 5, 1.5, True))
def test_invalid_group_counts_fail_at_construction_and_assignment(groups):
    with pytest.raises(ValueError, match="positive divisor"):
        _attention(groups)
    attention = _attention(1)
    with pytest.raises(ValueError, match="positive divisor"):
        attention.query_kv_heads = groups
    assert attention.query_kv_heads == 1


@pytest.mark.parametrize("task", ("classification", "regression"))
@pytest.mark.parametrize("groups", (1, 2, 4))
def test_model_context_memory_accounts_for_retained_kv_heads(task, groups):
    torch.manual_seed(73)
    model = randomize_zero_weights(
        ColumnRowTransformer(ColumnRowTransformerConfig.tiny(nhead=4))
    ).eval()
    for layer in model.icl_layers:
        layer.attention.query_kv_heads = groups
    x = torch.randn(2, 9, 3)
    y = torch.randint(0, 3, (2, 6)).float() if task == "classification" else torch.randn(2, 6)
    with torch.no_grad():
        context = model.train_context(x[:, :6], y, task)
        direct = model(x, y, task, inference=True)
        cached = model.forward_test(x[:, 6:], context)
    torch.testing.assert_close(cached, direct, atol=1e-5, rtol=1e-5)
    assert model.train_context_bytes(
        6, 3, batch=2, classes=3 if task == "classification" else None, attention_itemsize=4
    ) == context.nbytes
