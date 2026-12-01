"""Synthetic inference plumbing/timing only; no benchmark or performance claim.

CPU defaults to a tiny random network. Use --model hf://...@COMMIT for a real
checkpoint; model loading and wall time remain separate from forward timing.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tabsil.models import randomize_zero_weights
from tabsil.models.column_row_transformer import ColumnRowTransformer, ColumnRowTransformerConfig
from tabsil.recipe import default_inference

from .inference import ARMS, VERSION, estimator_classes


def main(argv=None, *, progress=None, on_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--features", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.rows < 20 or args.features < 1:
        parser.error("--rows >= 20 and --features >= 1 are required")
    torch.manual_seed(20261201)
    if args.model:
        from tabsil_train.hub import load_model

        model, borders = load_model(args.model, "classification", args.out.parent / "checkpoint")
    else:
        model = randomize_zero_weights(ColumnRowTransformer(ColumnRowTransformerConfig.tiny()))
        borders = torch.linspace(-4, 4, 33)
    from .run import identity

    model_identity = identity(model, borders, args.model) if args.model else None
    if on_model:
        on_model(model_identity)
    rng = np.random.default_rng(20261201)
    X = pd.DataFrame(rng.normal(size=(args.rows + 5, args.features)))
    y = {"classification": np.arange(args.rows) % 3, "regression": rng.normal(size=args.rows)}
    records = []
    for task in ("classification", "regression"):
        for arm in ARMS:
            classes = estimator_classes(arm)
            kw = {
                **default_inference(model, task),
                "n_estimators": 8,
                "device": args.device,
                "random_state": 0,
            }
            estimator = (
                classes[0](model, **kw)
                if task == "classification"
                else classes[1](model, borders, **kw)
            )

            def sync():
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize(args.device)

            sync()
            start = time.perf_counter()
            estimator.fit(X.iloc[: args.rows], y[task])
            sync()
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            pred = (
                estimator.predict_proba(X.iloc[args.rows :])
                if task == "classification"
                else estimator.predict(X.iloc[args.rows :])
            )
            sync()
            predict_seconds = time.perf_counter() - start
            if not np.isfinite(pred).all() or pred.shape != (
                (5, 3) if task == "classification" else (5,)
            ):
                raise ValueError(f"bad smoke predictions: {task}/{arm}")
            if task == "classification":
                np.testing.assert_allclose(pred.sum(axis=1), 1, atol=1e-5)
            records.append(
                {
                    "task": task,
                    "arm": arm,
                    "shape": list(pred.shape),
                    "fit_s": fit_seconds,
                    "predict_s": predict_seconds,
                    "fit_count": 1,
                    "finite_outputs": True,
                }
            )
            if progress:
                progress({**records[-1], "identity": model_identity})
            del estimator
    receipt = {
        "kind": "synthetic plumbing only",
        "model": args.model or "tiny random",
        "device": args.device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "rows": args.rows,
        "features": args.features,
        "experiment_version": VERSION,
        "records": records,
        "identity": model_identity,
        "fit_count": len(records),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    main()
