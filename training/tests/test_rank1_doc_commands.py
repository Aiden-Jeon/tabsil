"""The training jobs of `training/docs/rank1-training.md` §5 ("Commands"), for both arms, run
through `train.py`'s own argument and resume handling (`main`). Only the outside world is replaced:
MLflow, the Hub download, the checkpoint check and the training call. The environment of each job
is `train.yaml`'s `env_variables` with the job's `--override env_variables.*` on top, as AI
Runtime starts the script. Nothing is trained."""

from __future__ import annotations

import re
import shlex
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import yaml
from train_helpers import TRAINING_DIR, load_script

DOC = TRAINING_DIR / "docs" / "rank1-training.md"
TRAIN_YAML = TRAINING_DIR / "scripts" / "train.yaml"
# the MLflow run ids the doc's resumes name, in job order
RUN_IDS = ("smoke-run", "chunk1-run", "chunk2-run")
ARMS = {
    "H1": {"prior_type": "graph_scm_hicard_missing_nontrivial", "redraw_borders": False},
    "H2": {"prior_type": "graph_scm_hicard_missing_tails", "redraw_borders": True},
}


def _bash_block() -> str:
    section = DOC.read_text().split("### Commands", 1)[1]
    return section.split("```bash", 1)[1].split("```", 1)[0]


def _logical_lines(block: str) -> list[str]:
    """The block's lines with the backslash continuations joined."""
    lines, current = [], ""
    for raw in block.splitlines():
        part = raw.strip()
        current = f"{current} {part}".strip()
        if current.endswith("\\"):
            current = current[:-1].rstrip()
            continue
        if current:
            lines.append(current)
        current = ""
    return lines


def _expand(text: str, variables: dict[str, str]) -> str:
    for name in sorted(variables, key=len, reverse=True):
        text = text.replace(f"${name}", variables[name])
    return text


def train_jobs(arm: str) -> list[dict[str, str]]:
    """The environment of each `train.yaml` job of the doc, in order, for arm "H1" or "H2"."""
    defaults = yaml.safe_load(TRAIN_YAML.read_text())["env_variables"]
    variables = {"SMOKE_RUN": RUN_IDS[0], "CHUNK1_RUN": RUN_IDS[1]}
    jobs = []
    for line in _logical_lines(_bash_block()):
        if line.startswith("#"):
            continue
        assignment = re.match(r'^([A-Z0-9_]+)="(.*?)"(\s+#.*)?$', line)
        if assignment:
            variables[assignment.group(1)] = _expand(assignment.group(2), variables)
            continue
        if not line.startswith("databricks air run -f training/scripts/train.yaml"):
            continue
        tokens = shlex.split(_expand(line, {**variables, "ARM": variables[arm]}))
        env = {k: str(v) for k, v in defaults.items()}
        for flag, value in zip(tokens, tokens[1:], strict=False):
            if flag == "--override" and value.startswith("env_variables."):
                key, _, val = value.removeprefix("env_variables.").partition("=")
                env[key] = val
        jobs.append(env)
    return jobs


def _run_main(monkeypatch, tmp_path, env: dict[str, str], runs: dict) -> dict:
    """`train.py`'s `main` under `env`, with stand-ins for what it reaches outside; returns what
    it would train (the config, the checkpoint it resumes or starts from)."""
    import os

    for key in list(os.environ):
        if key.startswith("TABSIL_") or key == "MLFLOW_RUN_ID":
            monkeypatch.delenv(key)
    for key, value in {**env, "TABSIL_OUT_DIR": str(tmp_path / "out")}.items():
        monkeypatch.setenv(key, value)
    script = load_script("scripts/train.py", "train_script_rank1_doc")
    seen: dict = {}

    class Client:
        def get_run(self, run_id):
            return runs[run_id]

    def download(run_id, artifact_path, dst_path):
        seen["download"] = (run_id, artifact_path)
        return f"{dst_path}/{artifact_path}"

    fake_mlflow = SimpleNamespace(
        MlflowClient=Client,
        artifacts=SimpleNamespace(download_artifacts=download),
        start_run=lambda **kw: None,
        active_run=lambda: SimpleNamespace(info=SimpleNamespace(run_id="new")),
        log_figure=lambda *a, **kw: None,
        end_run=lambda: None,
    )
    monkeypatch.setattr(script, "mlflow", fake_mlflow)
    monkeypatch.setattr(script, "log_run_source", lambda *a, **kw: None)
    monkeypatch.setattr(script, "plot_history", lambda history: None)
    monkeypatch.setattr(script, "_check_source", lambda path, config, resume: 1e-4)

    def hub(spec, config, path):
        seen["init_hub"] = spec
        return str(path)

    def train(config, out_dir, *, resume_from, mlflow_log, init_from):
        seen.update(config=config, resume_from=resume_from, init_from=init_from)
        return {"history": {}, "final_path": str(out_dir / "final.pt")}

    monkeypatch.setattr(script, "hub_init_checkpoint", hub)
    monkeypatch.setattr(script, "train", train)
    script.main([])
    return seen


def _logged_run(config, env: dict[str, str]):
    """What the training loop and `log_run_source` leave in MLflow for a job: its config as
    params (strings) and the command and `TABSIL_*` variables as tags."""
    params = {k: str(v) for k, v in asdict(config).items()}
    tags = {"command": "train.py", **{f"env.{k}": v for k, v in env.items()}}
    return SimpleNamespace(data=SimpleNamespace(params=params, tags=tags))


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_the_documented_jobs_run_one_schedule_from_the_stage1_weights(arm, monkeypatch, tmp_path):
    jobs = train_jobs(arm)
    assert len(jobs) == 3
    runs: dict = {}
    seen = []
    for i, env in enumerate(jobs):
        seen.append(_run_main(monkeypatch, tmp_path, env, runs))
        runs[RUN_IDS[i]] = _logged_run(seen[-1]["config"], {**env, "TABSIL_OUT_DIR": "x"})
    expected = ARMS[arm]
    for job in seen:
        config = job["config"]
        # the same schedule and recipe in every job: item 2.1's stage 2 with the arm's prior
        assert (config.steps, config.warmup_steps, config.seed) == (10_000, 100, 0)
        assert (config.batch_size, config.micro_batch, config.lr) == (256, 1, 1e-4)
        assert config.prior_type == expected["prior_type"]
        assert config.redraw_borders is expected["redraw_borders"]
        assert (config.weight_average, config.weight_average_every) == (10, 100)
        assert config.compile and config.tf32 and config.muon_distributed == "all"
        assert config.num_workers == 16
        assert (config.min_rows, config.max_rows) == (400, 10_240)
    # job 1 takes the stage-1 weights, jobs 2 and 3 resume the job before them
    # the Hub commit of the branch v1.2-stage1-250k on 2026-12-01 (a branch name can move)
    assert seen[0]["init_hub"] == "aiden-jeon/tabsil@502504a4b5d612619e84e549da644c89ab10cc40"
    assert seen[0]["resume_from"] is None and seen[0]["init_from"] is not None
    assert seen[0]["config"].stop_step == 200 and seen[0]["config"].rank_timing
    for i, stop in ((1, 5_000), (2, None)):
        assert seen[i]["init_from"] is None and "init_hub" not in seen[i]
        assert seen[i]["download"] == (RUN_IDS[i - 1], "checkpoints/latest.pt")
        assert seen[i]["resume_from"].endswith("checkpoints/latest.pt")
        assert seen[i]["config"].stop_step == stop


def test_a_resume_that_also_takes_the_stage1_weights_is_refused(monkeypatch, tmp_path):
    # the form the doc had before (INIT_HUB in the shared settings of every job)
    env = {**train_jobs("H1")[1], "TABSIL_INIT_HUB": train_jobs("H1")[0]["TABSIL_INIT_HUB"]}
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, env, {})
