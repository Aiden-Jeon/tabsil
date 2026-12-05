"""Where the time and the memory of TabSil's inference go on large tables, one member at a time,
on synthetic tables with the shapes of BeyondArena's largest splits (`TABLES`; the shapes after
the 200,000-row context cap of the 2026-12-04 run) and the 1.5 weights.

Per table:

1. CPU preprocessing of one member per numeric kind (`standard`, `power`, `robust`, `quantile`):
   fit on the training rows, transform of the training and the test rows, and the test-row hashes.
2. One member on the GPU, both paths of `tabsil.inference.ensemble`:
   - `context`: fit runs the training rows once (`train_context`), predict runs the test rows
     (`forward_test`). Instrumented: wall time of the training-row stages (cell encoder, column and
     row stages, `_rows_interleaved_chunked` / `_offload`), the row ICL of the training rows, and
     the test-row prediction; inside the stages, the GPU time (CUDA events on the compute stream)
     of the cell encoder, the column summaries and the block pairs on training-row and test-row
     chunks. The rest of the stage wall time is waiting for the host copies and launch gaps.
   - `joint`: predict runs the training and test rows together (what the default does when the
     members' train contexts exceed `train_context_device_bytes`), timed as a whole.
   The 8-member default costs about 8 times one member (members with more than one row chunk run
   one at a time).
3. Host memory: the CPU cell state (bytes, whether it was registered as pinned), the process's
   peak RSS; GPU memory peak; GPU utilization sampled every 0.5 s (if pynvml is there).

    python training/scripts/large_tables/profile_large.py --device cuda --tables maps_router,porto

Writes `<out-dir>/profile_large.json` and `.md` (and logs them to the platform's MLflow run when
`MLFLOW_RUN_ID` is set).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tabsil.inference import ensemble as ens
from tabsil.inference.preprocessing import (
    MEMBER_KINDS,
    Member,
    MemberPreprocessor,
    balanced_feature_subsets,
    row_hashes,
    select_features,
    to_numeric,
)
from tabsil.models import column_row_transformer as crt
from tabsil.recipe import HUB_DEFAULT, INFERENCE

# name: (task, classes, train rows, test rows, numeric features, categorical features, categories
# per categorical feature). Training rows after the 200,000-row cap of the 2026-12-04 run; test
# rows and feature counts of the split (BeyondArena task metadata)
TABLES = {
    "maps_router": ("regression", 0, 200_000, 250_000, 986, 2, 5_000),
    "home_credit_stability": ("binary", 2, 200_000, 224_927, 685, 26, 1_000),
    "ieee_fraud": ("binary", 2, 200_000, 89_326, 415, 20, 1_000),
    "santander": ("binary", 2, 133_333, 66_667, 600, 0, 0),
    "porto": ("binary", 2, 200_000, 198_402, 36, 1, 100),
    "covertype": ("multiclass", 7, 200_000, 225_726, 14, 0, 0),
    # a grid for the time model: context rows x columns, 100,000 test rows
    "grid_c100_n25k": ("regression", 0, 25_000, 100_000, 100, 0, 0),
    "grid_c100_n100k": ("regression", 0, 100_000, 100_000, 100, 0, 0),
    "grid_c100_n200k": ("regression", 0, 200_000, 100_000, 100, 0, 0),
    "grid_c768_n25k": ("regression", 0, 25_000, 100_000, 768, 0, 0),
    "grid_c768_n100k": ("regression", 0, 100_000, 100_000, 768, 0, 0),
    # mid-width and capped shapes (state on the device or not, `--state-device-gb`)
    "delivery": ("regression", 0, 200_000, 250_000, 223, 2, 1_000),
    "maps_router_50k": ("regression", 0, 50_000, 250_000, 986, 2, 5_000),
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--weights", default=HUB_DEFAULT, help="Hub repo id or local folder")
    p.add_argument("--random-weights", action="store_true", help="a fresh full-size model")
    p.add_argument("--tables", default=",".join(TABLES))
    p.add_argument("--paths", default="context,joint")
    p.add_argument(
        "--variants",
        default="plain",
        help="comma-separated speed variants per table and path: plain; compile (the row blocks,"
        " the column spread and summary and the row ICL layers through torch.compile, dynamic"
        " shapes); chunk4 (4 times `inference_chunk_cells`). Each non-plain row records the"
        " largest prediction difference from plain",
    )
    p.add_argument("--kinds", default=",".join(MEMBER_KINDS), help="CPU preprocessing kinds")
    p.add_argument("--no-preprocessing", action="store_true", help="skip step 1")
    p.add_argument(
        "--copy-bench",
        action="store_true",
        help="first: host-device copy bandwidth of one cell-state chunk, pinned buffers from the"
        " caching allocator and from `cudaHostRegister`, one direction and both at once",
    )
    p.add_argument(
        "--state-device-gb",
        default=None,
        help="comma-separated values of the model's `interleaved_state_device_bytes` in GB; each"
        " table runs once per value (default: the model's, 16 GiB)",
    )
    p.add_argument("--out-dir", default="/tmp/tabsil_profile_large")
    return p.parse_args(argv)


def make_table(spec: tuple, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Synthetic table: standard normal numeric columns (10% missing), categorical columns with
    `categories` levels (Zipf-like frequencies), and a target from the first columns."""
    task, classes, n_train, n_test, n_num, n_cat, categories = spec
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    X = rng.standard_normal((n, n_num), dtype=np.float32).astype(np.float64)
    X[rng.random(X.shape, dtype=np.float32) < 0.1] = np.nan
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(n_num)])
    for i in range(n_cat):
        p = 1.0 / np.arange(1, categories + 1)
        codes = rng.choice(categories, n, p=p / p.sum())
        frame[f"c{i}"] = pd.Categorical(codes.astype(str))
    signal = np.nan_to_num(X[:, : min(3, n_num)]).sum(axis=1)
    noisy = signal + rng.standard_normal(n)
    if task == "regression":
        y = noisy
    else:
        y = np.digitize(noisy, np.quantile(noisy, np.linspace(0, 1, classes + 1)[1:-1]))
    cat = list(range(n_num, n_num + n_cat))
    return frame, y, cat


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Recorder:
    """Wall times (synchronized, `wall`) and GPU times of the compute stream (CUDA events,
    `gpu_call`), summed per label."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.wall_s: dict[str, float] = {}
        self.events: dict[str, list] = {}
        self.counts: dict[str, int] = {}

    @contextlib.contextmanager
    def wall(self, label: str):
        sync(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            sync(self.device)
            self.wall_s[label] = self.wall_s.get(label, 0.0) + time.perf_counter() - start

    def gpu_call(self, label: str, fn, *args, **kwargs):
        self.counts[label] = self.counts.get(label, 0) + 1
        if self.device.type != "cuda":
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            self.wall_s[f"gpu:{label}"] = (
                self.wall_s.get(f"gpu:{label}", 0.0) + time.perf_counter() - start
            )
            return out
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn(*args, **kwargs)
        b.record()
        self.events.setdefault(label, []).append((a, b))
        return out

    def gpu_s(self) -> dict[str, float]:
        sync(self.device)
        out = {
            f"gpu:{k}": sum(a.elapsed_time(b) for a, b in v) / 1000 for k, v in self.events.items()
        }
        out.update({k: v for k, v in self.wall_s.items() if k.startswith("gpu:")})
        return out


@contextlib.contextmanager
def instrumented(rec: Recorder):
    """Patch the model's inference functions to record their times (`Recorder`)."""
    cls = crt.ColumnRowTransformer
    saved = {
        name: getattr(cls, name)
        for name in ("_encode_cells", "_interleaved_pair", "_rows_interleaved_chunked",
                     "_rows", "train_context", "forward_test", "forward")
    }  # fmt: skip
    add, finish = crt._OnlineSummary.add, crt._OnlineSummary.finish
    host_state = crt._host_state
    state = {"n_train": None}

    def _encode_cells(self, *a):
        return rec.gpu_call("cell encoder", saved["_encode_cells"], self, *a)

    def _interleaved_pair(self, column, row, h, summary, cls_, r0, last):
        n_train = state["n_train"]
        label = "pair, training rows" if n_train is not None and r0 < n_train else "pair, test rows"
        return rec.gpu_call(label, saved["_interleaved_pair"], self, column, row, h, summary, cls_,
                            r0, last)  # fmt: skip

    def _summary_add(self, h_rows):
        return rec.gpu_call("column summaries", add, self, h_rows)

    def _summary_finish(self):
        return rec.gpu_call("column summaries", finish, self)

    def _rows_chunked(self, x, y_train, task, **kw):
        state["n_train"] = y_train.shape[1]
        with rec.wall("stages 0-2 (chunked)"):
            return saved["_rows_interleaved_chunked"](self, x, y_train, task, **kw)

    def _rows(self, x, y_train, task, **kw):
        state["n_train"] = y_train.shape[1]
        with rec.wall("stages 0-2 (one piece)"):
            return saved["_rows"](self, x, y_train, task, **kw)

    def train_context(self, x, y, task, **kw):
        with rec.wall("train context (all)"):
            return saved["train_context"](self, x, y, task, **kw)

    def forward_test(self, x, context):
        state["n_train"] = None  # every chunk of forward_test is test rows
        with rec.wall("forward_test (all)"):
            return saved["forward_test"](self, x, context)

    def forward(self, x, y, task, **kw):
        with rec.wall("forward (all)"):
            return saved["forward"](self, x, y, task, **kw)

    def _host_state_rec(shape, dtype, pin):
        out = host_state(shape, dtype, pin)
        rec.wall_s["host state GB"] = out[0].numel() * out[0].element_size() / 1e9
        rec.wall_s["host state pinned"] = float(out[1])
        return out

    patches = {
        "_encode_cells": _encode_cells,
        "_interleaved_pair": _interleaved_pair,
        "_rows_interleaved_chunked": _rows_chunked,
        "_rows": _rows,
        "train_context": train_context,
        "forward_test": forward_test,
        "forward": forward,
    }
    for name, fn in patches.items():
        setattr(cls, name, fn)
    crt._OnlineSummary.add, crt._OnlineSummary.finish = _summary_add, _summary_finish
    crt._host_state = _host_state_rec
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(cls, name, fn)
        crt._OnlineSummary.add, crt._OnlineSummary.finish = add, finish
        crt._host_state = host_state


class GpuSampler:
    """GPU utilization (%) every `period` s in a thread (pynvml through torch); empty without."""

    def __init__(self, device: torch.device, period: float = 0.5) -> None:
        self.device, self.period, self.values = device, period, []
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.device.type == "cuda":
            try:
                torch.cuda.utilization(self.device)
            except Exception:  # noqa: BLE001 - no pynvml
                return self
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            with contextlib.suppress(Exception):
                self.values.append(torch.cuda.utilization(self.device))
            self._stop.wait(self.period)

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def summary(self) -> dict:
        if not self.values:
            return {}
        v = np.asarray(self.values, dtype=float)
        return {"gpu_util_mean": float(v.mean()), "gpu_util_below_50_frac": float((v < 50).mean())}


def peak_rss_gb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return float("nan")


def preprocessing_times(X: pd.DataFrame, cat: list[int], n_train: int, kinds) -> dict:
    """CPU seconds of one member's preprocessing per numeric kind (module docstring, step 1)."""
    out = {}
    t = time.perf_counter()
    X_num, cat_ix, encoder = to_numeric(X.iloc[:n_train], cat)
    out["to_numeric (train)"] = time.perf_counter() - t
    t = time.perf_counter()
    from tabsil.inference.preprocessing import apply_encoder

    X_test = apply_encoder(X.iloc[n_train:], cat_ix, encoder)
    out["encode (test)"] = time.perf_counter() - t
    t = time.perf_counter()
    hashes = row_hashes(X_test)
    out["row hashes (test)"] = time.perf_counter() - t
    rng = np.random.default_rng(0)
    cols = balanced_feature_subsets(X_num.shape[1], INFERENCE["max_features_per_member"], 1, rng)[0]
    x_train, sub_cat = select_features(X_num, cat_ix, cols)
    x_test, _ = select_features(X_test, cat_ix, cols)
    for kind in kinds:
        member = Member(None, False, seed=1, kind=kind, categories=INFERENCE["categories"])
        t = time.perf_counter()
        prep = MemberPreprocessor(member, sub_cat, 100).fit(x_train)
        out[f"{kind}: fit"] = time.perf_counter() - t
        t = time.perf_counter()
        prep.transform(x_train, np.zeros((len(x_train), 1)))
        out[f"{kind}: transform train"] = time.perf_counter() - t
        t = time.perf_counter()
        prep.transform(x_test, np.zeros((len(x_test), 1)))
        out[f"{kind}: transform test"] = time.perf_counter() - t
    del hashes
    return out


def estimator(model, borders, task: str, cat: list[int], device, path: str):
    kw = {
        "n_estimators": 1,
        "categorical_features_indices": cat,
        "member_kinds": ("standard",),
        "max_features_per_member": INFERENCE["max_features_per_member"],
        "feature_subsampling": INFERENCE["feature_subsampling"],
        "categories": INFERENCE["categories"],
        "device": str(device),
        "train_context": path == "context",
    }
    if task == "regression":
        est = ens.EnsembleRegressor(model, borders, **kw)
    else:
        est = ens.EnsembleClassifier(model, softmax_temperature=1.0, **kw)
    # one member: a context that fits on the device is kept, whatever the 8-member budget says
    est.train_context_device_bytes = 1 << 40
    est._context_budget = lambda: 1 << 40
    return est


@contextlib.contextmanager
def speed_variant(model, variant: str):
    """The model with a speed variant of `--variants` applied, restored afterwards."""
    if variant == "plain":
        yield
        return
    if variant == "chunk4":
        model.inference_chunk_cells, before = (
            model.inference_chunk_cells * 4,
            model.inference_chunk_cells,
        )
        try:
            yield
        finally:
            model.inference_chunk_cells = before
        return
    if variant != "compile":
        raise ValueError(f"unknown variant {variant}")
    patched = []
    for block in [*model.row_blocks, *model.icl_layers]:
        for name in ("forward", "forward_context", "forward_queries"):
            patched.append((block, name))
    for block in model.column_blocks:
        for name in ("spread", "summary"):
            patched.append((block, name))
    for block, name in patched:
        setattr(block, name, torch.compile(getattr(block, name), dynamic=True))
    try:
        yield
    finally:
        for block, name in patched:
            delattr(block, name)


def profile_gpu(
    model, borders, spec, X, y, cat, path: str, device, keep_prediction: bool = False
) -> dict:
    task, _, n_train = spec[:3]
    X_train, X_test, y_train = X.iloc[:n_train], X.iloc[n_train:], y[:n_train]
    est = estimator(model, borders, task, cat, device, path)
    predict = est.predict if task == "regression" else est.predict_proba
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    rec = Recorder(device)
    with GpuSampler(device) as sampler, instrumented(rec):
        with rec.wall("fit"):
            est.fit(X_train, y_train)
        with rec.wall("predict"):
            prediction = np.asarray(predict(X_test))
    row = {"path": path, **rec.wall_s, **rec.gpu_s(), **sampler.summary()}
    if keep_prediction:
        row["_prediction"] = prediction
    row["calls"] = rec.counts
    row["context_kept"] = getattr(est, "contexts_", None) is not None
    if device.type == "cuda":
        row["gpu_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    row["peak_rss_gb"] = peak_rss_gb()
    del est
    return row


def copy_bench(device: torch.device, chunk_gb: float = 1.6, repeats: int = 5) -> dict:
    """GB/s of host-to-device and device-to-host copies of a `chunk_gb` chunk (the size of one
    row chunk of the cell state at 768 columns), with a pinned buffer from the caching allocator
    (`pin_memory=True`) and with a regular buffer registered in place (`cudaHostRegister`, what
    `_host_state` does), one direction at a time and both at once (two streams)."""
    n = int(chunk_gb * 1e9 / 4)
    dev = [torch.empty(n, device=device) for _ in range(2)]
    out = {}
    for label in ("pin_memory", "registered"):
        if label == "pin_memory":
            host = [torch.empty(n, pin_memory=True) for _ in range(2)]
            release = []
        else:
            host = [torch.empty(n) for _ in range(2)]
            release = []
            for h in host:
                h.fill_(1.0)  # touch the pages, as the offload's writes do
                err = int(torch.cuda.cudart().cudaHostRegister(h.data_ptr(), h.nbytes, 0))
                out[f"{label}_register_error"] = err
                release.append(h)
        s1, s2 = torch.cuda.Stream(device), torch.cuda.Stream(device)
        for direction in ("h2d", "d2h", "both"):
            sync(device)
            t = time.perf_counter()
            for _ in range(repeats):
                if direction in ("h2d", "both"):
                    with torch.cuda.stream(s1):
                        dev[0].copy_(host[0], non_blocking=True)
                if direction in ("d2h", "both"):
                    with torch.cuda.stream(s2):
                        host[1].copy_(dev[1], non_blocking=True)
            sync(device)
            seconds = time.perf_counter() - t
            gb = chunk_gb * repeats * (2 if direction == "both" else 1)
            out[f"{label}_{direction}_GBps"] = gb / seconds
        for h in release:
            torch.cuda.cudart().cudaHostUnregister(h.data_ptr())
        del host
    return out


def load(args, device):
    if args.random_weights:
        torch.manual_seed(0)
        model = crt.ColumnRowTransformer(crt.ColumnRowTransformerConfig()).eval()
        return model, torch.linspace(-5, 5, 1001)
    from tabsil.hub import from_pretrained

    model, borders = from_pretrained(args.weights)
    return model.eval(), borders


def markdown(rows: list[dict]) -> str:
    lines = ["| table | path | fit s | predict s | stages wall s | encoder GPU s | summaries GPU s"
             " | pairs train GPU s | pairs test GPU s | host state GB (pinned) | GPU util % |"
             " peak GPU GB | peak RSS GB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if "path" not in r:
            continue

        def g(k, r=r):
            v = r.get(k)
            return "-" if v is None else f"{v:.1f}"

        stages = (r.get("stages 0-2 (chunked)") or 0) + (r.get("stages 0-2 (one piece)") or 0)
        pinned = (
            ""
            if "host state pinned" not in r
            else f" ({'yes' if r['host state pinned'] else 'no'})"
        )
        lines.append(
            f"| {r['table']} ({r.get('state_device_gb', 0):.0f} GB, {r.get('variant', 'plain')})"
            f" | {r['path']} | {g('fit')} |"
            f" {g('predict')} | {stages:.1f} |"
            f" {g('gpu:cell encoder')} | {g('gpu:column summaries')} |"
            f" {g('gpu:pair, training rows')} | {g('gpu:pair, test rows')} |"
            f" {g('host state GB')}{pinned} | {g('gpu_util_mean')} | {g('gpu_peak_gb')} |"
            f" {g('peak_rss_gb')} |"
        )
    lines += ["", "CPU preprocessing of one member (s):", ""]
    for r in rows:
        if "preprocessing" in r:
            items = ", ".join(f"{k} {v:.1f}" for k, v in r["preprocessing"].items())
            lines.append(f"- {r['table']}: {items}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.copy_bench and device.type == "cuda":
        rows.append({"table": "copy_bench", **copy_bench(device)})
        print(json.dumps(rows[-1]), flush=True)
    if not args.tables:  # the copy benchmark only
        (out_dir / "profile_large.json").write_text(json.dumps(rows, indent=1, default=float))
        return
    model, borders = load(args, device)
    model.to(device)
    default_budget = model.interleaved_state_device_bytes
    given = args.state_device_gb
    budgets = [None] if given is None else [float(v) for v in given.split(",")]
    # warm-up outside the timings
    warm = ("regression", 0, 256, 64, 4, 0, 0)
    for path in args.paths.split(","):
        profile_gpu(model, borders, warm, *make_table(warm), path, device)
    for name in args.tables.split(","):
        spec = TABLES[name]
        X, y, cat = make_table(spec)
        print(f"{name}: {spec}", flush=True)
        if not args.no_preprocessing:
            pre = preprocessing_times(X, cat, spec[2], args.kinds.split(","))
            rows.append({"table": name, "preprocessing": pre})
            print(json.dumps(rows[-1]), flush=True)
        for budget in budgets:
            model.interleaved_state_device_bytes = (
                default_budget if budget is None else int(budget * 1e9)
            )
            for path in args.paths.split(","):
                plain = None
                for variant in args.variants.split(","):
                    with speed_variant(model, variant):
                        row = profile_gpu(
                            model, borders, spec, X, y, cat, path, device, keep_prediction=True
                        )
                    pred = row.pop("_prediction")
                    if variant == "plain":
                        plain = pred
                    elif plain is not None:
                        scale = 1.0 if spec[0] != "regression" else float(np.std(y)) or 1.0
                        row["max_diff_from_plain"] = float(np.abs(pred - plain).max() / scale)
                    row.update(
                        table=name,
                        task=spec[0],
                        train=spec[2],
                        test=spec[3],
                        features=spec[4] + spec[5],
                        variant=variant,
                        state_device_gb=model.interleaved_state_device_bytes / 1e9,
                    )
                    rows.append(row)
                    print(json.dumps(row, default=float), flush=True)
        model.interleaved_state_device_bytes = default_budget
        del X, y
        (out_dir / "profile_large.json").write_text(json.dumps(rows, indent=1, default=float))
        (out_dir / "profile_large.md").write_text(markdown(rows))
    print(markdown(rows), flush=True)
    if "MLFLOW_RUN_ID" in os.environ:
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            mlflow.log_artifact(str(out_dir / "profile_large.json"), "profile")
            mlflow.log_artifact(str(out_dir / "profile_large.md"), "profile")


if __name__ == "__main__":
    main()
