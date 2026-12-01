"""A checkpoint with the weights of one model and the regression borders of another: the cross
terms of H2's evaluation (`training/docs/rank1-training.md`). The borders are the inference grid
the quantile outputs are mapped onto (`tabsil.models.quantile_distribution`); the pinball loss never
uses them, so swapping them changes inference and nothing a run learned.

    uv run --frozen --package tabsil-train python training/scripts/rank1_training/swap_borders.py \
      --weights runs:/c58eaed229cc46c3a8f1e20aae75b0b8/model/final.pt \
      --borders runs:/<H2 run>/model/final.pt \
      --out /tmp/v1.2-weights-h2-borders.pt [--log-run-name tabsil-rank1-h2-cross-v12w]

Each source is a checkpoint file, a `runs:/` path (`tabsil_train.hub.download_artifact`) or a Hub
repo (`hf://owner/name@revision`). The output is a `save_checkpoint` file, which `eval.py` reads as
`--regressor-path`; with `--log-run-name` it is also logged to a new MLflow run as
`model/final.pt`, so that a remote eval job can read it as `runs:/<that run>/model/final.pt`. It
reads and writes about 0.9 GB per checkpoint, so run it where the evaluation runs, not on a laptop.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch


def _load_state(spec: str, dst: Path) -> dict:
    from tabsil_train.hub import RUNS_PREFIX, download_artifact

    if spec.startswith("hf://"):
        from tabsil.hub import from_pretrained
        from tabsil.models import config_dict

        # the Hub config's inference settings are not kept: evaluate with explicit flags
        model, borders = from_pretrained(spec.removeprefix("hf://"))
        return {
            "model_type": model.model_type,
            "config": config_dict(model.config),
            "state_dict": model.state_dict(),
            "borders": borders,
        }
    path = download_artifact(spec, dst) if spec.startswith(RUNS_PREFIX) else Path(spec)
    return torch.load(path, map_location="cpu", weights_only=True)


def swap(weights: dict, borders: dict) -> dict:
    """`weights` with the regression borders of `borders` (both checkpoint payloads)."""
    if borders.get("borders") is None:
        raise ValueError("the borders checkpoint has no regression borders")
    out = dict(weights)
    out["borders"] = borders["borders"].clone()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--borders", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-run-name")
    args = parser.parse_args(argv)
    from tabsil.models import load_checkpoint, save_checkpoint

    with tempfile.TemporaryDirectory() as tmp:
        state = swap(
            _load_state(args.weights, Path(tmp) / "w"), _load_state(args.borders, Path(tmp) / "b")
        )
        raw = Path(tmp) / "swapped.pt"
        torch.save(state, raw)
        model, borders = load_checkpoint(raw)  # also checks that the result loads
        save_checkpoint(args.out, model, borders)
    print(f"{args.out}: weights of {args.weights}, borders of {args.borders}")
    if args.log_run_name:
        import shutil

        import mlflow

        with tempfile.TemporaryDirectory() as tmp, mlflow.start_run(run_name=args.log_run_name):
            final = Path(tmp) / "final.pt"  # logged as model/final.pt, as a training run's
            shutil.copyfile(args.out, final)
            mlflow.log_params({"weights": args.weights, "borders": args.borders})
            mlflow.log_artifact(str(final), artifact_path="model")
            print("logged:", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    main()
