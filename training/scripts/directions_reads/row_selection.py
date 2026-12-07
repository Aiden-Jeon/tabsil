"""Read 2 of `training/docs/tabsil-1-5-directions.md` section 5.2 (candidate A9): context rows
chosen for each group of test rows by what they attend to, against random rows of the same number
(DiagScale's procedure, arXiv:2610.12005 App. D.2 and Algorithm 2, on TabSil's regression).

`SelectedRows` wraps the regression estimator that `training/scripts/eval.py` builds. At
prediction:

1. A pool of at most `pool_rows` training rows is drawn at random (seed `seed`).
2. Scoring: one member (the estimator's first) is fitted on the pool, with the temperatures of
   the row ICL and the column summaries reading at most `cap_keys` keys (so that a pool longer than
   the trained length is not scored at an untrained sharpness), and predicts the test rows. In the
   last row ICL layer, each test row's attention weights over the pool rows, averaged over the
   query heads, are computed again from the layer's own queries and keys (float32); the `keep`
   largest are kept per test row.
3. The test rows are clustered by the pool rows they keep (k-means on the 0/1 indicator of the kept
   rows, `min(m, max(4, min(30, m // 2000)))` clusters for m test rows, DiagScale's count).
4. Each cluster is predicted by the estimator as eval.py built it (all its members), fitted on the
   union of the rows its test rows keep; a union larger than `max_context` keeps the rows with the
   largest summed weight. Arm `random`: the same clusters and context sizes, the rows drawn
   uniformly from the pool instead (the matched-random control of DiagScale's App. D.3).

    python row_selection.py --suite beyondarena --regressor-path ... [eval.py's arguments]

runs eval.py with every regression estimator wrapped (`RS_ARM` selected or random, `RS_POOL_ROWS`,
`RS_KEEP`, `RS_MAX_CONTEXT`, `RS_CAP_KEYS` from the environment). Classification is unchanged.

The rule (directions section 5.2, read 2; written before the read): selected against random at
most 0.98 with its interval below 1, and selected against A0 at most 0.99 with its interval below
1: a candidate setting; selected better than random but not than A0: dropped as a setting; level
with random: A9 dropped.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ARMS = ("selected", "random")


def _take(X, rows):
    return X.iloc[rows] if hasattr(X, "iloc") else X[rows]


def n_clusters(m: int) -> int:
    return min(m, max(4, min(30, m // 2000)))


class TopKeys:
    """Within the block, records for every query row that reaches the attention `attention` (one
    model member per forward) the `keep` keys with the largest weight averaged over the heads, in
    the order the query rows arrive."""

    def __init__(self, attention, keep: int, chunk: int = 256) -> None:
        self.attention, self.keep, self.chunk = attention, int(keep), int(chunk)
        self.indices: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []

    def __enter__(self) -> TopKeys:
        a = self.attention
        self._saved = {name: a.__dict__.get(name) for name in ("forward", "forward_queries")}
        forward, forward_queries = a.forward, a.forward_queries

        def wrapped_forward(x, context=None, n_context=None):
            if n_context is not None and context is None and x.shape[1] > n_context:
                dim = x.shape[-1]
                k = a.k_norm(a._heads(F.linear(x[:, :n_context], a.qkv.weight[dim : 2 * dim])))
                self._record(x[:, n_context:], k[:, :1], n_context)
            return forward(x, context=context, n_context=n_context)

        def wrapped_queries(x, k, v, n_keys):
            self._record(x, k, n_keys)
            return forward_queries(x, k, v, n_keys)

        a.forward, a.forward_queries = wrapped_forward, wrapped_queries
        return self

    def __exit__(self, *exc) -> None:
        for name, value in self._saved.items():
            if value is None:
                self.attention.__dict__.pop(name, None)
            else:
                setattr(self.attention, name, value)

    @torch.no_grad()
    def _record(self, x, k, n_keys: int) -> None:
        a = self.attention
        if x.shape[0] != 1:
            raise ValueError(f"TopKeys expects one member per forward, got {x.shape[0]}")
        dim = x.shape[-1]
        q = a.q_norm(a._heads(F.linear(x, a.qkv.weight[:dim])))
        q = a.log_scale(q, n_keys) if a.log_scale is not None else q
        keys = k[0, 0].float()  # (n, d)
        heads, rows, d = q.shape[1:]
        keep = min(self.keep, keys.shape[0])
        for start in range(0, rows, self.chunk):
            stop = min(start + self.chunk, rows)
            w = torch.zeros(stop - start, keys.shape[0], device=keys.device)
            for h in range(heads):
                w += torch.softmax(q[0, h, start:stop].float() @ keys.T / math.sqrt(d), dim=-1)
            top = torch.topk(w / heads, keep, dim=-1)
            self.indices.append(top.indices.to(torch.int32).cpu().numpy())
            self.weights.append(top.values.to(torch.float16).cpu().numpy())

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate(self.indices), np.concatenate(self.weights)


@contextlib.contextmanager
def capped_temperatures(model, cap_keys: int | None):
    """Within the block, the row ICL and column-summary temperatures read min(n, cap_keys) keys."""
    if not cap_keys:
        yield
        return
    modules = [layer.attention.log_scale for layer in model.icl_layers]
    modules += [block.summarize.log_scale for block in model.column_blocks]
    modules = [m for m in modules if m is not None]
    saved = [m.__dict__.get("forward") for m in modules]
    for m in modules:
        original = m.forward

        def forward(self, q, n_keys, _original=original):
            return _original(q, min(max(n_keys, 1), cap_keys))

        m.forward = types.MethodType(forward, m)
    try:
        yield
    finally:
        for m, value in zip(modules, saved, strict=True):
            if value is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = value


class SelectedRows:
    """A regression estimator whose predictions come from per-cluster contexts (module docstring).
    `make_inner()` builds the wrapped estimator as eval.py does; `model` is its network."""

    def __init__(
        self,
        make_inner,
        model,
        arm: str = "selected",
        pool_rows: int = 200_000,
        keep: int = 500,
        max_context: int = 50_000,
        cap_keys: int | None = 50_000,
        seed: int = 0,
        log: Path | None = None,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm is one of {ARMS}: {arm}")
        self.make_inner, self.model, self.arm = make_inner, model, arm
        self.pool_rows, self.keep, self.max_context = int(pool_rows), int(keep), int(max_context)
        self.cap_keys, self.seed, self.log = cap_keys, int(seed), log

    def fit(self, X, y):
        self.X_, self.y_ = X, np.asarray(y, dtype=float)
        return self

    def _score(self, Xp, yp, X):
        scorer = self.make_inner()
        scorer.n_estimators, scorer.max_context_rows = 1, None
        with capped_temperatures(self.model, self.cap_keys), TopKeys(
            self.model.icl_layers[-1].attention, self.keep
        ) as top:
            scorer.fit(Xp, yp)
            scorer.predict(X)
        idx, w = top.result()
        if len(idx) != len(X):
            raise RuntimeError(f"scored {len(idx)} test rows of {len(X)}")
        return idx, w.astype(np.float64)

    def predict(self, X):
        from scipy.sparse import csr_matrix
        from sklearn.cluster import MiniBatchKMeans

        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        n, m = len(self.y_), len(X)
        pool = np.sort(rng.choice(n, size=min(n, self.pool_rows), replace=False))
        Xp, yp = _take(self.X_, pool), self.y_[pool]
        idx, w = self._score(Xp, yp, X)
        t_score = time.perf_counter() - t0
        g = n_clusters(m)
        if g > 1:
            k = idx.shape[1]
            indicator = csr_matrix(
                (np.ones(m * k, dtype=np.float32), idx.ravel(), np.arange(0, m * k + 1, k)),
                shape=(m, len(pool)),
            )
            labels = MiniBatchKMeans(g, random_state=self.seed, n_init=3, batch_size=4096).fit_predict(indicator)
        else:
            labels = np.zeros(m, dtype=int)
        pred = np.empty(m)
        clusters = []
        for c in range(g):
            rows = np.flatnonzero(labels == c)
            if len(rows) == 0:
                continue
            score = np.zeros(len(pool))
            np.add.at(score, idx[rows].ravel(), w[rows].ravel())
            union = np.flatnonzero(score > 0)
            if len(union) > self.max_context:
                union = np.argsort(-score, kind="stable")[: self.max_context]
            kept_mass = float(score[union].sum() / max(score.sum(), 1e-12))
            if self.arm == "random":
                union = rng.choice(len(pool), size=len(union), replace=False)
            inner = self.make_inner()
            inner.fit(_take(Xp, union), yp[union])
            pred[rows] = np.asarray(inner.predict(_take(X, rows)), dtype=float)
            clusters.append({"queries": int(len(rows)), "context": int(len(union)), "kept_mass": kept_mass})
        self.stats_ = {
            "arm": self.arm,
            "train_rows": int(n),
            "pool": int(len(pool)),
            "test_rows": int(m),
            "clusters": clusters,
            "score_seconds": t_score,
            "seconds": time.perf_counter() - t0,
        }
        summary = {k: v for k, v in self.stats_.items() if k != "clusters"}
        sizes = [c["context"] for c in clusters]
        summary.update(clusters=len(clusters), context_min=min(sizes), context_max=max(sizes))
        print("row_selection: " + json.dumps(summary), flush=True)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log, "a") as f:
                f.write(json.dumps(self.stats_) + "\n")
            _log_to_active_run(self.log)
        return pred


def _log_to_active_run(path: Path) -> None:
    """Copy the cluster record into the active MLflow run (eval.py's run on AI Runtime), if any."""
    try:
        import mlflow
    except ImportError:
        return
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(path), "directions_reads/row_selection")


def _load_eval():
    path = Path(__file__).resolve().parents[1] / "eval.py"
    spec = importlib.util.spec_from_file_location("tabsil_eval_script", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    ev = _load_eval()
    settings = {
        "arm": os.environ.get("RS_ARM", "selected"),
        "pool_rows": int(os.environ.get("RS_POOL_ROWS", 200_000)),
        "keep": int(os.environ.get("RS_KEEP", 500)),
        "max_context": int(os.environ.get("RS_MAX_CONTEXT", 50_000)),
        "cap_keys": int(os.environ.get("RS_CAP_KEYS", 50_000)) or None,
    }
    log = Path(os.environ.get("RS_LOG", "/tmp/row_selection/clusters.jsonl"))
    original = ev.make_estimator_factory

    def factory(suite, args):
        make = original(suite, args)
        if suite != "regression":
            return make

        def wrapped(task):
            return SelectedRows(lambda: make(task), make.model, seed=args.seed, log=log, **settings)

        for name, value in vars(make).items():
            setattr(wrapped, name, value)
        wrapped.inference = {**make.inference, "row_selection": settings}
        return wrapped

    ev.make_estimator_factory = factory
    print(f"row_selection: regression estimators wrapped, {json.dumps(settings)}", flush=True)
    ev.main(argv)
    if "MLFLOW_RUN_ID" in os.environ and log.exists():
        import mlflow

        with mlflow.start_run(run_id=os.environ["MLFLOW_RUN_ID"]):
            mlflow.log_artifact(str(log), "directions_reads/row_selection")
            mlflow.log_artifact(__file__, "code/directions_reads")


if __name__ == "__main__":
    main()
