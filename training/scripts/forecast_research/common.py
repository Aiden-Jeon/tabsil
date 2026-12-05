"""Shared helpers of the forecast research scripts (`README.md` in this folder)."""

from __future__ import annotations

import functools
import os

import torch

DEVICE = os.environ.get("FR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
# Output folder of a job (the scripts log it to the MLflow run)
OUT = os.environ.get("FR_OUT", "/tmp/forecast_research")
# The weights the numbers are measured with; their config carries the inference settings. The
# default is the released 1.5 tag, which `TabSilForecaster()` loads without a model
MODEL = os.environ.get("FR_MODEL", "hf://aiden-jeon/tabsil-1-5@v1.5")


@functools.cache
def load_model(spec: str = "") -> tuple[torch.nn.Module, torch.Tensor]:
    """(model, regression borders) of `spec` (default `MODEL`), loaded once per process with the
    training package's loader (`tabsil_train.hub.load_model`: `hf://owner/name@revision`,
    `runs:/<run id>/<path>`, a local folder or `.pt` file). Downloads go to `OUT/checkpoints`."""
    from tabsil_train.hub import load_model as load_spec

    spec = spec or MODEL
    return load_spec(spec, "regression", os.path.join(OUT, "checkpoints", _folder(spec)))


def _folder(spec: str) -> str:
    """A folder name for one weights spec, so that two specs in one job do not share a download
    record (`tabsil_train.hub.download_artifact` reuses a folder's last download)."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in spec)[-120:]
