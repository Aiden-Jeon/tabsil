"""Diagnostic switches for the technical report's experiments
(`training/docs/tabsil-technical-report.md`, appendix E.6), set from `training/scripts/eval.py`
flags. Each one changes a model or an estimator object at runtime; the `tabsil` package code and
its defaults are not touched, and nothing here runs unless its flag is given.

- `apply_log_n` (`--log-n`): the number of keys n that the log-scaled attentions put into their
  temperature a_h log n (`tabsil.models.column_row_transformer.LogScale`), per group of
  attentions: `cap:N` uses min(n, N), `set:N` uses N, `mult:m` uses n^m (that is m log n, the
  same as multiplying a_h by m). Groups: `icl` (row ICL layers), `summary` (column summaries,
  inducing points -> train rows), `decoder` (the classification retrieval decoder), `row` (row
  stage, whose n is the token count of one row). The keys themselves are unchanged
- `force_float32` (`--no-autocast`): an estimator's forwards on CUDA run without bfloat16
  autocast, so every matrix product and attention is float32 (TF32 stays off, PyTorch's default),
  and the training and test rows go through the model together at each prediction (no stored
  train context, whose keys and values are kept in bfloat16 on CUDA)
- `no_cudnn_attention` (`--no-cudnn-attention`): an estimator never lets cuDNN's attention kernel
  run (flash, memory-efficient or math only, as on small attentions)
- `AttentionProbe` (`--attention-stats P`): for the first P test rows of every prediction forward,
  per row ICL layer and query head, the effective number of keys n_eff = 1 / sum_i w_i^2 and the
  entropy of the attention weights w over the train rows, the largest weight and the key count,
  written as JSON lines. It computes the weights again from the same queries and keys (float32);
  the forward's own values are unchanged

The repeated-context identity behind `set:N`: if every context row appears k times (the same
values, the same identifier), every softmax over train rows has each key k times, and
sum_copies exp(s_i) / sum_j k exp(s_j) = exp(s_i) / sum_j exp(s_j), so the attention outputs equal
those of the rows taken once, except that the log-scaled temperature reads k n keys. So `set:kN`
on an n-row context computes the k-times repeated context (appendix E.5 of the report).
"""

from __future__ import annotations

import contextlib
import json
import math
import types
from pathlib import Path

import torch
import torch.nn.functional as F

LOG_N_KINDS = ("cap", "set", "mult")
LOG_N_GROUPS = ("icl", "summary", "decoder", "row")


def parse_log_n(value: str) -> dict[str, tuple[str, float]]:
    """`icl=cap:8293,summary=set:200000` -> {group: (kind, number)}."""
    rules = {}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        group, _, rule = part.partition("=")
        kind, _, number = rule.partition(":")
        group, kind = group.strip(), kind.strip()
        if group not in LOG_N_GROUPS:
            raise ValueError(f"--log-n group is one of {LOG_N_GROUPS}: {group!r}")
        if kind not in LOG_N_KINDS:
            raise ValueError(f"--log-n rule is one of {LOG_N_KINDS} (kind:number): {rule!r}")
        x = float(number)
        if x <= 0 or (kind != "mult" and x < 1):
            raise ValueError(
                f"--log-n {kind} needs a positive number (at least 1 for a count): {x}"
            )
        rules[group] = (kind, x)
    if not rules:
        raise ValueError(f"--log-n names no group: {value!r}")
    return rules


def log_scale_modules(model, group: str) -> list:
    """The `LogScale` modules of one group of `model` (a `ColumnRowTransformer`)."""
    if group == "icl":
        out = [layer.attention.log_scale for layer in model.icl_layers]
    elif group == "summary":
        out = [block.summarize.log_scale for block in model.column_blocks]
    elif group == "decoder":
        out = [model.heads["classification"].log_scale]
    elif group == "row":
        out = [block.attention.log_scale for block in model.row_blocks]
    else:
        raise ValueError(f"unknown group {group!r}")
    if any(m is None for m in out):
        raise ValueError(f"group {group!r} has an attention without a temperature")
    return out


def effective_keys(kind: str, x: float, n_keys: int) -> float:
    """The key count the temperature reads under a rule (`parse_log_n`)."""
    n = max(n_keys, 1)
    if kind == "cap":
        return float(min(n, x))
    if kind == "set":
        return float(x)
    return float(n) ** x  # mult: log(n^m) = m log n


def apply_log_n(model, rules: dict[str, tuple[str, float]]) -> dict[str, int]:
    """Make each group's temperatures read the key count of its rule. Returns the number of
    modules changed per group. Applied once per model (a second call on the same modules fails)."""
    changed = {}
    for group, (kind, x) in rules.items():
        modules = log_scale_modules(model, group)
        for module in modules:
            if getattr(module, "_report_log_n_rule", None) is not None:
                raise RuntimeError(f"--log-n already applied to the {group} temperatures")
            original = module.forward

            def forward(self, q, n_keys, _original=original, _kind=kind, _x=x):
                return _original(q, effective_keys(_kind, _x, n_keys))

            module.forward = types.MethodType(forward, module)
            module._report_log_n_rule = (kind, x)
        changed[group] = len(modules)
    return changed


@contextlib.contextmanager
def _float32_forward_mode(self, attention_pairs: int):
    # the estimator's `_forward_mode` without bfloat16 autocast (no autograd, as there)
    with torch.inference_mode():
        yield


def force_float32(estimator) -> None:
    """Run the estimator's forwards in float32 (module docstring, `--no-autocast`)."""
    estimator.train_context = False
    estimator._forward_mode = types.MethodType(_float32_forward_mode, estimator)


def no_cudnn_attention(estimator) -> None:
    """Never use cuDNN's attention kernel (module docstring, `--no-cudnn-attention`)."""
    estimator.cudnn_attention_pairs = math.inf


class AttentionProbe:
    """Records the attention statistics of the first `queries` test rows of every prediction
    forward of `model`, per row ICL layer and query head (module docstring). Install once per
    model (`install`); `tag` sets the labels of the lines that follow (dataset, fit)."""

    def __init__(self, path: Path, queries: int = 64) -> None:
        if queries < 1:
            raise ValueError(f"--attention-stats needs at least 1 query row: {queries}")
        self.path, self.queries = Path(path), int(queries)
        self.labels: dict = {}
        self.fits = 0  # fits of the probed estimators so far (`ProbeTagged`)
        self.forward_index = -1
        self.seen: set[int] = set()  # layers recorded in the current forward

    def tag(self, **labels) -> None:
        self.labels = dict(labels)

    def install(self, model) -> None:
        if getattr(model, "_report_probe", None) is not None:
            raise RuntimeError("an attention probe is already installed on this model")
        model._report_probe = self
        for name in ("forward", "forward_test"):
            original = getattr(model, name)

            def wrapped(*args, _original=original, **kwargs):
                self.forward_index += 1
                self.seen = set()
                return _original(*args, **kwargs)

            setattr(model, name, wrapped)
        for index, layer in enumerate(model.icl_layers):
            self._wrap_attention(layer.attention, index)

    def _wrap_attention(self, attention, layer: int) -> None:
        probe = self
        forward, forward_queries = attention.forward, attention.forward_queries

        def wrapped_forward(x, context=None, n_context=None):
            # test rows of a joint forward: the rows after the first n_context
            if n_context is not None and context is None and layer not in probe.seen:
                rows = x[:, n_context : n_context + probe.queries]
                if rows.shape[1]:
                    w = attention.qkv.weight
                    dim = x.shape[-1]
                    k = attention._heads(F.linear(x[:, :n_context], w[dim : 2 * dim]))[:, :1]
                    probe._record(attention, layer, rows, attention.k_norm(k), n_context)
            return forward(x, context=context, n_context=n_context)

        def wrapped_queries(x, k, v, n_keys):
            if layer not in probe.seen and x.shape[1]:
                probe._record(attention, layer, x[:, : probe.queries], k, n_keys)
            return forward_queries(x, k, v, n_keys)

        attention.forward = wrapped_forward
        attention.forward_queries = wrapped_queries

    @torch.no_grad()
    def _record(self, attention, layer: int, rows, k, n_keys: int) -> None:
        """Statistics of the queries `rows` (B, P, D) against the first head's normalized keys
        `k` (B, 1, n, d): the queries go through the attention's own projection, norm and
        temperature, so the logits are those of the forward (computed again in float32)."""
        self.seen.add(layer)
        dim = rows.shape[-1]
        q = attention.q_norm(attention._heads(F.linear(rows, attention.qkv.weight[:dim])))
        q = attention.log_scale(q, n_keys) if attention.log_scale is not None else q
        b, h, p, d = q.shape
        lines = []
        for i in range(b):
            keys = k[i, 0].float()  # (n, d)
            for j in range(h):
                s = (q[i, j].float() @ keys.T) / math.sqrt(d)  # (P, n)
                lse = torch.logsumexp(s, dim=-1)
                w = torch.exp(s - lse[:, None])
                n_eff = torch.exp(2 * lse - torch.logsumexp(2 * s, dim=-1))
                entropy = lse - (w * s).sum(-1)
                top = w.max(-1).values
                lines.append(
                    {
                        **self.labels,
                        "forward": self.forward_index,
                        "member": i,
                        "layer": layer,
                        "head": j,
                        "n_keys": int(n_keys),
                        "queries": int(p),
                        "neff_median": float(n_eff.median()),
                        "neff_q10": float(n_eff.quantile(0.1)),
                        "neff_q90": float(n_eff.quantile(0.9)),
                        "log_neff_mean": float(n_eff.log().mean()),
                        "entropy_mean": float(entropy.mean()),
                        "top_weight_mean": float(top.mean()),
                        "logit_sd_mean": float(s.std(-1).mean()),
                    }
                )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")


class ProbeTagged:
    """The outermost estimator wrapper of a probed run: it labels the probe's lines (`tag`) with
    the run's fit count and the table the fit gets (training rows before any subsampling,
    features), before each fit and each prediction. The TabArena / BeyondArena system does not
    pass the dataset name to the estimator factory; the training row count tells the splits of
    these tables apart. Everything else is the wrapped estimator's (as `RecordedEstimator` in
    eval.py)."""

    def __init__(self, estimator, probe: AttentionProbe) -> None:
        self.estimator, self.probe = estimator, probe
        self.labels: dict = {}

    def __getattr__(self, name: str):
        if name.startswith("__") or name in ("estimator", "probe", "labels"):
            raise AttributeError(name)
        attribute = getattr(self.estimator, name)
        if name in ("predict", "predict_proba", "predict_distribution", "predict_full"):

            def labelled(*args, **kwargs):
                self.probe.tag(**self.labels)
                return attribute(*args, **kwargs)

            return labelled
        return attribute

    def fit(self, X, y, **fit_kwargs):
        shape = getattr(X, "shape", None) or (len(X), len(X[0]))
        self.labels = {
            "fit": self.probe.fits,
            "train_rows": int(shape[0]),
            "features": int(shape[1]),
        }
        self.probe.fits += 1
        self.probe.tag(**self.labels)
        self.estimator.fit(X, y, **fit_kwargs)
        return self
