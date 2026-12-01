"""Export a small committed two-job package locally. Never upload or submit it."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

from .feasibility import canonical_sha, sha, write


def job_config(prepared, plan, phase):
    if phase not in ("smoke", "timing"):
        raise ValueError("only smoke/timing can be prepared")
    return {
        "experiment_name": plan["experiment_name"],
        "mlflow_experiment_directory": plan["mlflow_experiment_directory"],
        "mlflow_run_name": f"{prepared['package_id']}-{phase}",
        "idempotency_token": f"{prepared['package_id']}-{phase}",
        "environment": {
            "version": plan["environment_version"],
            "dependencies": plan["dependencies"],
        },
        "compute": {"accelerator_type": "GPU_1xH100", "num_accelerators": 1},
        "code_source": {
            "type": "snapshot",
            "snapshot": {
                "root_path": "source",
                "include_paths": [
                    "src",
                    "training/src",
                    "training/scripts/eval.py",
                    "training/scripts/rank1_eval",
                ],
            },
        },
        "env_variables": {
            "PYTHONHASHSEED": "0",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TABSIL_SMOKE_RUN_ID": "",  # timing must explicitly name the passed smoke
        },
        "max_retries": 0,
        "timeout_minutes": plan["timeout_minutes"][phase],
        "command": "export PYTHONPATH=$CODE_SOURCE_PATH/src:$CODE_SOURCE_PATH/training/src:"
        "$CODE_SOURCE_PATH/training/scripts"
        " && python -m rank1_eval.feasibility --phase "
        + phase
        + ' --preparation "$CODE_SOURCE_PATH/training/scripts/rank1_eval/preparation.json"'
        + f" --out-dir /tmp/{prepared['package_id']}-{phase}",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[3]

    def git(*parts):
        return subprocess.check_output(["git", "-C", str(root), *parts])

    commit = git("rev-parse", "HEAD").decode().strip()
    paths = (
        git(
            "ls-tree",
            "-r",
            "--name-only",
            commit,
            "--",
            "src",
            "training/src",
            "training/scripts/eval.py",
            "training/scripts/rank1_eval",
        )
        .decode()
        .splitlines()
    )
    # Explicit source/config suffixes; scores, evidence, weights, caches, uv.lock are never copied.
    paths = [
        p for p in paths if p.endswith((".py", ".yaml")) or p.endswith("/feasibility-plan.json")
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.out / "source"
    for relative in paths:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(git("show", f"{commit}:{relative}"))
    plan = json.loads((source / "training/scripts/rank1_eval/feasibility-plan.json").read_text())
    prepared = {
        "package_id": f"rank1-inf-{commit[:12]}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}",
        "source_commit": commit,
        "files": {p: sha(source / p) for p in paths},
        "plan_sha256": canonical_sha(plan),
        "prepared_utc": datetime.now(UTC).isoformat(),
        "authorization": "preparation only; GPU authorization remains 0 H100-h",
        "execution_blocker": plan["native_allocation_release_semantics"],
    }
    prepared["source_sha256"] = canonical_sha(prepared["files"])
    write(source / "training/scripts/rank1_eval/preparation.json", prepared)
    for phase in ("smoke", "timing"):
        config = job_config(prepared, plan, phase)
        config["code_source"]["snapshot"]["root_path"] = str(source.resolve())
        (args.out / (phase + ".yaml")).write_text(
            yaml.safe_dump(config, sort_keys=False)
        )
    write(
        args.out / "manifest.json",
        {
            **prepared,
            "package_files": {
                str(p.relative_to(args.out)): sha(p)
                for p in sorted(args.out.rglob("*"))
                if p.is_file()
            },
        },
    )
    print(
        json.dumps(
            {"source_commit": commit, "package_id": prepared["package_id"], "out": str(args.out)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
