"""Facts read from saved weights, for the technical report (tabsil-technical-report.md).

No forward pass: the script opens weight files and prints numbers about some parameters as JSON.
It downloads the weights, so it runs as a remote CPU job (`weights_facts_job.json`), not on a
laptop. What it prints, per source:

- `parameters`: the parameter count per stage (`tabsil.models.column_row_transformer.STAGES`)
- `head_scale`: the learned attention temperature a_h of every `LogScale`: per group and per
  layer the mean and the largest value, per head for the first row ICL layer, the column
  summaries and the decoder, and how far every source's values are from the first source's
- `borders`: the regression bucket borders (count, ends, the inner range, the widths of the outer
  buckets)
- `frequencies`: the learned Fourier frequencies of the cell encoder
- `target_encoders`: for the regression target embeddings (`cell_target.regression`,
  `icl_target.regression`, each Linear(1, width) followed by a LayerNorm), the numbers that set
  how the LayerNorm resolves a target value y. The LayerNorm of w y + b depends on y only through
  the direction of w~ y + b~ (w~, b~: w and b minus their means over the channels), which turns by
  the angle atan((y - y0) / r) in one plane, with y0 = -<b~, w~> / |w~|^2 and
  r = |b~ - <b~, w^> w^| / |w~| (w^ = w~ / |w~|). The report derives what that means
- `quantile_head`: the regression output layer's bias at a few quantile levels and its weight norm

Sources are Hub references (`owner/name@revision`, the `model.safetensors` of that revision) or
MLflow artifacts (`runs:/<run id>/<path>` of a `.pt` checkpoint; needs torch and mlflow).

    python weights_facts.py aiden-jeon/tabsil-1-5@v1.5 aiden-jeon/tabsil-1-5@stage1-500k \
        aiden-jeon/tabsil@v1.2 runs:/<run_id>/model/final.pt
"""

from __future__ import annotations

import json
import math
import re
import sys

import numpy as np

# Top-level module -> stage (copied from `tabsil.models.column_row_transformer.STAGES`, so that the
# job needs no tabsil install)
STAGES = {
    "cell_encoder": "cell_encoder",
    "cell_target": "cell_encoder",
    "cell_target_norm": "cell_encoder",
    "column_blocks": "column_stage",
    "cls_tokens": "row_stage",
    "row_blocks": "row_stage",
    "row_norm": "row_stage",
    "icl_target": "row_icl",
    "icl_target_norm": "row_icl",
    "icl_layers": "row_icl",
    "icl_norm": "row_icl",
    "pre_head": "output",
    "heads": "output",
}
SUFFIX = ".log_scale.head_scale"
N_QUANTILES = 999


class _Storage:
    """A tensor storage of a torch zip checkpoint: its dtype and the bytes of its file."""

    def __init__(self, dtype: str, raw: bytes) -> None:
        self.dtype, self.raw = dtype, raw


# torch storage class name -> numpy dtype ("bfloat16" is converted by hand)
_STORAGE_DTYPES = {
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
}


def _storage_array(storage: _Storage) -> np.ndarray:
    if storage.dtype == "bfloat16":
        bits = np.frombuffer(storage.raw, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32)
    return np.frombuffer(storage.raw, dtype=storage.dtype)


def _rebuild_tensor(storage, offset, size, stride, *_args):
    flat = _storage_array(storage)
    if not size:
        return np.asarray(flat[offset])
    view = np.lib.stride_tricks.as_strided(
        flat[offset:], shape=tuple(size), strides=[s * flat.itemsize for s in stride]
    )
    return np.array(view)  # a copy in the stored dtype (bfloat16 as float32)


def load_torch_zip(path: str) -> dict:
    """A torch zip checkpoint (`torch.save`) read without torch: tensors become float64 numpy
    arrays. Only the plain containers a `weights_only` checkpoint holds are accepted."""
    import collections
    import pickle
    import zipfile

    archive = zipfile.ZipFile(path)
    names = archive.namelist()
    root = names[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                return _rebuild_tensor
            if module == "torch" and name in _STORAGE_DTYPES:
                return name
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module == "torch" and name in ("Size", "device"):
                return tuple if name == "Size" else str
            raise pickle.UnpicklingError(f"not a plain checkpoint object: {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _location, _numel = pid
            dtype = _STORAGE_DTYPES[
                storage_type if isinstance(storage_type, str) else "FloatStorage"
            ]
            return _Storage(dtype, archive.read(f"{root}/data/{key}"))

    with archive.open(f"{root}/data.pkl") as f:
        return Unpickler(f).load()


def load(source: str) -> dict[str, np.ndarray]:
    """name -> array in its stored dtype (and `borders`), from a Hub reference or an MLflow `.pt`
    artifact."""
    if source.startswith("runs:/"):
        import mlflow

        mlflow.set_tracking_uri("databricks")
        path = mlflow.artifacts.download_artifacts(source)
        state = load_torch_zip(path)
        weights = state["state_dict"] if "state_dict" in state else state["model"]
        out = {
            re.sub(r"^(module\.|_orig_mod\.)+", "", k): np.asarray(v) for k, v in weights.items()
        }
        if state.get("borders") is not None:
            out["borders"] = np.asarray(state["borders"])
        return out
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    repo, _, revision = source.partition("@")
    path = hf_hub_download(repo, "model.safetensors", revision=revision or None)
    out = {}
    with safe_open(path, framework="np") as f:
        for k in f.keys():
            out[k] = np.asarray(f.get_tensor(k))
    return out


def parameter_counts(state: dict[str, np.ndarray]) -> dict:
    counts = dict.fromkeys(("cell_encoder", "column_stage", "row_stage", "row_icl", "output"), 0)
    other = 0
    for name, value in state.items():
        top = name.split(".")[0]
        if top in STAGES:
            counts[STAGES[top]] += int(value.size)
        elif name != "borders":
            other += int(value.size)
    return {**counts, "total": int(sum(counts.values())), "not_a_stage": other}


# Groups whose per-head values are printed (the others print their per-layer mean and largest
# value only: a job's output is cut above a size limit)
PER_HEAD_GROUPS = ("column_blocks", "heads")


def head_scales(state: dict[str, np.ndarray]) -> dict:
    """Per group and per layer, the mean and the largest |a_h|; the per-head values of the first
    row ICL layer, the column summaries and the decoder; and `raw` (name -> values, popped by
    `main` before printing) for the comparison between sources."""
    layers, groups, raw = [], {}, {}
    for name, value in state.items():
        if not name.endswith(SUFFIX):
            continue
        group = name.split(".")[0]
        match = re.match(r"[a-z_]+\.(\d+)\.", name)
        index = int(match.group(1)) if match else 0
        a = np.asarray(value, dtype=np.float64).ravel()
        raw[name] = a
        row = {
            "name": name.removesuffix(SUFFIX),
            "group": group,
            "layer": index,
            "mean": round(float(a.mean()), 4),
            "max_abs": round(float(np.abs(a).max()), 4),
            "min": round(float(a.min()), 4),
        }
        if group in PER_HEAD_GROUPS or (group == "icl_layers" and index == 0):
            row["a"] = [round(float(x), 4) for x in a]
        layers.append(row)
        groups.setdefault(group, []).append(a)
    summary = {
        g: {
            "heads": int(sum(len(a) for a in v)),
            "mean": round(float(np.concatenate(v).mean()), 5),
            "max_abs": round(float(np.abs(np.concatenate(v)).max()), 5),
            "min": round(float(np.concatenate(v).min()), 5),
            "negative": int((np.concatenate(v) < 0).sum()),
        }
        for g, v in groups.items()
    }
    layers.sort(key=lambda r: (r["group"], r["layer"]))
    return {"groups": summary, "layers": layers, "raw": raw}


def scale_changes(reference: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict:
    """Per group, how far `other`'s a_h are from `reference`'s (the same heads): the largest and
    the mean absolute difference, and the mean ratio of the group means."""
    groups: dict[str, list] = {}
    for name, a in reference.items():
        if name in other and other[name].shape == a.shape:
            groups.setdefault(name.split(".")[0], []).append((a, other[name]))
    out = {}
    for group, pairs in groups.items():
        a = np.concatenate([p[0] for p in pairs])
        b = np.concatenate([p[1] for p in pairs])
        out[group] = {
            "max_abs_difference": round(float(np.abs(b - a).max()), 5),
            "mean_abs_difference": round(float(np.abs(b - a).mean()), 5),
            "mean_ratio": round(float(b.mean() / a.mean()), 5),
        }
    return out


def borders_facts(b: np.ndarray | None) -> dict | None:
    if b is None:
        return None
    b = np.asarray(b, dtype=np.float64).ravel()
    widths = np.diff(b)
    q = [0.0001, 0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999, 0.9999]
    return {
        "count": int(b.size),
        "buckets": int(b.size - 1),
        "first": float(b[0]),
        "second": float(b[1]),
        "second_last": float(b[-2]),
        "last": float(b[-1]),
        "width_first_bucket": float(widths[0]),
        "width_last_bucket": float(widths[-1]),
        "median_width": float(np.median(widths)),
        "borders_above_4": int((b > 4).sum()),
        "borders_below_minus_4": int((b < -4).sum()),
        "border_quantiles": {str(p): float(np.quantile(b, p)) for p in q},
    }


def target_encoder(state: dict[str, np.ndarray], prefix: str, norm: str) -> dict | None:
    w_key, b_key = f"{prefix}.regression.encode.weight", f"{prefix}.regression.encode.bias"
    if w_key not in state:
        return None
    w, b = (np.asarray(state[k], dtype=np.float64).ravel() for k in (w_key, b_key))
    wt, bt = w - w.mean(), b - b.mean()
    nw = float(np.linalg.norm(wt))
    w_hat = wt / nw
    along = float(bt @ w_hat)
    perp = float(np.linalg.norm(bt - along * w_hat))
    y0 = -along / nw
    r = perp / nw
    gamma, beta = state.get(f"{norm}.weight"), state.get(f"{norm}.bias")

    def angle(y: float) -> float:  # direction of w~ y + b~ in the plane, from the y -> -inf end
        return math.atan2(nw * y + along, perp)

    def chord(y1: float, y2: float) -> float:
        # distance between the LayerNorm outputs (before the affine) of y1 and y2, in units of
        # sqrt(width): the two points lie on a circle of radius 1 in the (w^, b_perp^) plane
        return 2 * abs(math.sin((angle(y1) - angle(y2)) / 2))

    return {
        "width": int(w.size),
        "norm_w_centered": nw,
        "norm_b_centered": float(np.linalg.norm(bt)),
        "y0": y0,
        "r": r,
        "chord": {
            f"{a}->{c}": round(chord(a, c), 5)
            for a, c in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (4, 40), (-4, 4))
        },
        "gamma_mean": None if gamma is None else float(gamma.mean()),
        "gamma_min": None if gamma is None else float(gamma.min()),
        "gamma_max": None if gamma is None else float(gamma.max()),
        "beta_norm": None if beta is None else float(np.linalg.norm(beta)),
    }


def quantile_head(state: dict[str, np.ndarray]) -> dict | None:
    w = state.get("heads.regression.weight")
    bias = state.get("heads.regression.bias")
    if bias is None:
        return None
    levels = np.arange(1, N_QUANTILES + 1) / (N_QUANTILES + 1)
    pick = {
        str(t): float(bias[int(round(t * 1000)) - 1])
        for t in (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
    }
    return {
        "bias_at": pick,
        "bias_sorted": bool(np.all(np.diff(bias) >= 0)),
        "weight_frobenius": None if w is None else float(np.linalg.norm(w.astype(np.float64))),
        "levels_checked": [float(levels[0]), float(levels[-1])],
    }


def facts(source: str) -> dict:
    state = load(source)
    freq = state.get("cell_encoder.frequencies")
    return {
        "source": source,
        "parameters": parameter_counts(state),
        "head_scale": head_scales(state),
        "borders": borders_facts(state.get("borders")),
        "frequencies": None
        if freq is None
        else {
            "count": int(freq.size),
            "min": float(freq.min()),
            "max": float(freq.max()),
            "sorted": [round(float(x), 4) for x in np.sort(freq.ravel())],
        },
        "target_encoders": {
            "cell": target_encoder(state, "cell_target", "cell_target_norm"),
            "icl": target_encoder(state, "icl_target", "icl_target_norm"),
        },
        "quantile_head": quantile_head(state),
    }


def main(argv: list[str]) -> None:
    results, reference = [], None
    for source in argv:
        try:
            result = facts(source)
        except Exception as error:  # noqa: BLE001 - report and go on with the other sources
            results.append({"source": source, "error": f"{type(error).__name__}: {error}"})
            continue
        raw = result["head_scale"].pop("raw")
        if reference is None:
            reference = raw  # the first source that loads
        else:
            result["head_scale"]["change_from_first_source"] = scale_changes(reference, raw)
        results.append(result)
    text = json.dumps(results)
    # between markers, so the JSON can be cut out of the job log
    print("WEIGHTS_FACTS_BEGIN")
    print(text)
    print("WEIGHTS_FACTS_END")


if __name__ == "__main__":
    main(sys.argv[1:])
