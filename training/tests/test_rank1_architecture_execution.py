"""Static checks of the unsubmitted job package; never launch timeout/torchrun."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml
from torch.distributed.run import get_args_parser
from train_helpers import load_script

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "training/scripts/rank1_architecture"


@pytest.mark.parametrize("name,ranks,soft,native", [("smoke", 1, 600, 12), ("timing", 8, 900, 17)])
@pytest.mark.parametrize("groups", [1, 4])
def test_job_lifecycle_and_training_config_are_consistent(
    name, ranks, soft, native, groups, monkeypatch
):
    path = JOBS / f"{name}.yaml"
    job = yaml.safe_load(path.read_text())
    assert job["max_retries"] == 0 and job["timeout_minutes"] == native
    assert native * 60 == soft + 120  # one minute secondary grace + nominal headroom
    assert job["compute"]["num_accelerators"] == ranks
    command = job["command"]
    # Parse only: this starts no model, process tree or kill/timeout stress test.
    subprocess.run(["sh", "-n"], input=command, text=True, check=True)
    tokens = shlex.split(command)
    assert tokens[tokens.index("--kill-after=60s") + 1] == f"{soft}s"
    assert "--signal=TERM" in tokens and "--max-restarts=0" in tokens
    assert f"--nproc-per-node={ranks}" in tokens and "--nnodes=1" in tokens
    launch = get_args_parser().parse_args(tokens[tokens.index("torchrun") + 1 :])
    assert launch.max_restarts == 0 and launch.nproc_per_node == str(ranks)
    assert 'test -f "$TABSIL_INIT_HUB/transfer.json"' in command
    snapshot = job["code_source"]["snapshot"]
    assert (path.parent / snapshot["root_path"]).resolve() == ROOT
    assert all((ROOT / p).exists() for p in snapshot["include_paths"])
    assert "training/scripts/train.py" in snapshot["include_paths"]
    assert "tabicl==2.2.0" in job["environment"]["dependencies"]
    assert "huggingface-hub==2.2.0" in job["environment"]["dependencies"]
    for key in os.environ:
        if key.startswith("TABSIL_"):
            monkeypatch.delenv(key)
    for key, value in job["env_variables"].items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setenv("TABSIL_QUERY_KV_HEADS", str(groups))
    script = load_script("scripts/train.py", f"rank1_{name}_{groups}_static")
    args = script.parse_args([])
    config = script.build_config(args)
    assert config.model_config().query_kv_heads == groups
    assert config.grad_accumulation(ranks) == (1 if name == "smoke" else 16)
    assert config.steps == (12 if name == "smoke" else 2000)
    assert config.stop_step == (None if name == "smoke" else 300)
