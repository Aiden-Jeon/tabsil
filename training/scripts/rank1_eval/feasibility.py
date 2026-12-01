"""One prospective smoke OR train-only timing payload, with managed MLflow receipts.

No submission API, automatic continuation, checkpoint selection or benchmark phase.
Native job/allocation termination must be verified separately by the operator.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def preparation(path):
    prepared = json.loads(path.read_text())
    root = Path(__file__).resolve().parents[3]
    for relative, expected in prepared["files"].items():
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or sha(candidate) != expected:
            raise ValueError(f"frozen source mismatch: {relative}")
    if canonical_sha(prepared["files"]) != prepared["source_sha256"]:
        raise ValueError("source manifest hash mismatch")
    plan = json.loads(Path(__file__).with_name("feasibility-plan.json").read_text())
    if canonical_sha(plan) != prepared["plan_sha256"]:
        raise ValueError("plan changed")
    return prepared, plan


def runtime():
    modules = {}
    for package, name in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("torch", "torch"),
        ("openml", "openml"),
        ("safetensors", "safetensors"),
        ("huggingface-hub", "huggingface_hub"),
        ("mlflow-skinny", "mlflow"),
    ):
        module = importlib.import_module(name)
        modules[name] = {
            "imported_version": getattr(module, "__version__", None),
            "imported_file": getattr(module, "__file__", None),
            "distribution_metadata_version": importlib.metadata.version(package),
        }
    import torch

    return {
        "scope": "payload main process; phase Python code runs here; no per-worker import capture",
        "python": platform.python_version(),
        "executable": sys.executable,
        "sys_path": sys.path,
        "modules": modules,
        "cuda_version": torch.version.cuda,
        "visible_gpu_count": torch.cuda.device_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "distribution_inventory_metadata_only": [
            {"name": d.metadata["Name"], "version": d.version, "location": str(d.locate_file(""))}
            for d in importlib.metadata.distributions()
        ],
    }


def runtime_check(info, plan):
    names = {
        "scikit-learn": "sklearn",
        "huggingface-hub": "huggingface_hub",
        "mlflow-skinny": "mlflow",
    }
    for requirement in plan["dependencies"]:
        package, version = requirement.split("==")
        if info["modules"][names.get(package, package)]["imported_version"] != version:
            raise ValueError(f"runtime imported version differs from pin: {package}")
    if (
        info["visible_gpu_count"] != 1
        or "H100" not in (info["gpu_name"] or "")
        or not info["modules"]["torch"]["imported_version"].startswith(
            plan["expected_torch_prefix"]
        )
    ):
        raise ValueError("expected one H100 and the AI-v6 torch build")


class ManagedArtifacts:
    """Only MLflow's service-managed artifact API; no tokens or direct DBFS writes."""

    def __init__(self, prepared, plan, phase, folder):
        import mlflow

        mlflow.set_tracking_uri("databricks")
        self.client = mlflow.MlflowClient()
        self.run_id = os.environ["MLFLOW_RUN_ID"]
        info = self.client.get_run(self.run_id)
        if str(info.info.experiment_id) != plan["experiment_id"]:
            raise ValueError("AIR resolved another experiment; stop before loading weights")
        self.folder = folder
        self.prefix = f"rank1-inference-feasibility/{prepared['package_id']}/{phase}"
        self.receipt = {
            "mlflow_run_id": self.run_id,
            "artifact_uri": f"runs:/{self.run_id}/{self.prefix}",
            "resolved_artifact_uri": info.info.artifact_uri.rstrip("/") + "/" + self.prefix,
            "native_ids_from_mlflow_tags": {
                key: value
                for key, value in info.data.tags.items()
                if key
                in (
                    "mlflow.databricks.jobID",
                    "mlflow.databricks.jobRunID",
                    "mlflow.databricks.taskRunID",
                    "job_run_id",
                )
            },
        }

    def upload(self):
        for path in sorted(self.folder.iterdir()):
            if (
                path.name != "complete.json"
                and path.is_file()
                and path.suffix in (".json", ".csv", ".log")
            ):
                self.client.log_artifact(self.run_id, str(path), self.prefix)

    def publish_completion(self):
        self.client.log_artifact(self.run_id, str(self.folder / "complete.json"), self.prefix)

    def require_smoke(self, run_id, prepared):
        if not run_id or self.client.get_run(run_id).info.status != "FINISHED":
            raise ValueError("timing requires the explicitly supplied finished smoke run")
        destination = self.folder.parent / "smoke"
        destination.mkdir(parents=True, exist_ok=True)  # required by MLflow 2.22
        prefix = f"rank1-inference-feasibility/{prepared['package_id']}/smoke"
        local = self.client.download_artifacts(run_id, prefix + "/complete.json", str(destination))
        receipt = json.loads(Path(local).read_text())
        if not isinstance(receipt, dict) or (
            receipt.get("phase") != "smoke"
            or receipt.get("package_id") != prepared["package_id"]
            or receipt.get("source_sha256") != prepared["source_sha256"]
            or receipt.get("plan_sha256") != prepared["plan_sha256"]
            or receipt.get("fit_count") != 6
            or receipt.get("finite_outputs") is not True
            or receipt.get("payload_complete") is not True
        ):
            raise ValueError("smoke receipt does not pass this frozen package")
        expected_hash = receipt.get("model_sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError("smoke model witness hash is missing; legacy receipts are rejected")
        try:
            local_model = Path(
                self.client.download_artifacts(run_id, prefix + "/model.json", str(destination))
            )
        except Exception as error:
            raise ValueError("cannot download the required smoke model witness") from error
        try:
            if sha(local_model) != expected_hash:
                raise ValueError("smoke model witness artifact hash mismatch")
            identity = model_witness(json.loads(local_model.read_text()))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("cannot read the required smoke model witness") from error
        return {"smoke_mlflow_run_id": run_id, "model_sha256": expected_hash, "identity": identity}


def model_witness(identity):
    """Comparable model state only; runtime/import paths are separate process evidence."""
    from tabsil.models import canonical_model_type, config_dict, config_from_dict

    fields = (
        "model",
        "weights_digest",
        "model_type",
        "model_config",
        "inference",
        "member_seed",
        "split_seed",
        "source_sha256",
    )
    if not isinstance(identity, dict) or any(key not in identity for key in fields):
        raise ValueError("incomplete smoke/timing model witness")
    digest = identity["weights_digest"]
    if (
        not isinstance(digest, str)
        or len(digest) != 40
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("invalid tensor/borders digest in model witness")
    if (
        not isinstance(identity["source_sha256"], dict)
        or not identity["source_sha256"]
        or not isinstance(identity["model_config"], dict)
        or not isinstance(identity["inference"], dict)
        or set(identity["inference"]) != {"classification", "regression"}
    ):
        raise ValueError("incomplete model witness source/inference")
    result = {key: identity[key] for key in fields}
    result["model_type"] = canonical_model_type(identity["model_type"])
    config = config_from_dict(result["model_type"], identity["model_config"])
    result["model_config"] = config_dict(config)
    return json.loads(json.dumps(result, sort_keys=True, allow_nan=False))


class Tee:
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, text):
        self.stream.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)  # encoding/isatty/fileno for runtime libraries


def model_check(identity, plan, folder, sink, *, smoke_witness=None):
    from tabsil.models import config_dict, config_from_dict

    observed = model_witness(identity)
    expected = plan["hub_config"]
    config = config_dict(config_from_dict(expected["model_type"], expected["model"]))
    if observed["model"] != plan["model"] or observed["model_type"] != expected["model_type"]:
        raise ValueError("immutable model identity changed")
    if observed["model_config"] != config:
        raise ValueError("model config differs from pinned Hub config")
    if (
        observed["member_seed"] != plan["member_seed"]
        or observed["split_seed"] != plan["split_seed"]
    ):
        raise ValueError("seed differs from the frozen plan")
    if any(v != expected["inference"] for v in observed["inference"].values()):
        raise ValueError("effective inference differs from the frozen eight-member recipe")
    if smoke_witness is not None:
        witness = model_witness(smoke_witness)
        differences = [key for key in observed if observed[key] != witness[key]]
        if differences:
            raise ValueError("timing model differs from smoke witness: " + ", ".join(differences))
    write(
        folder / "model.json",
        {
            **identity,
            **observed,
            "model_config_sha256": canonical_sha(observed["model_config"]),
            "weight_hash_scope": "weights_digest is SHA1 over all tensor names/dtypes/shapes/bytes"
            " + borders; not Hub-file SHA",
        },
    )
    sink.upload()


def execute(phase, output, prepared, plan, sink, *, smoke_run_id=None):
    from . import run, smoke

    folder = output / "payload"
    smoke_receipt = None
    if phase == "timing":
        smoke_receipt = sink.require_smoke(smoke_run_id, prepared)
        if not isinstance(smoke_receipt, dict) or not isinstance(
            smoke_receipt.get("identity"), dict
        ):
            raise ValueError("timing requires a verified smoke model witness")
        write(folder / "smoke-model-witness.json", smoke_receipt)
        sink.upload()
    records = []

    def progress(row):
        row = dict(row)
        if "identity" in row:
            row.pop("identity")
        records.append(row)
        write(
            folder / "progress.json",
            {
                "phase": phase,
                "payload_complete": False,
                "records": records,
                "fit_count": sum(r["fit_count"] for r in records),
            },
        )
        sink.upload()  # completed fits survive a later failure/forced timeout

    if phase == "smoke":
        result = smoke.main(
            [
                "--model",
                plan["model"],
                "--device",
                plan["device"],
                "--rows",
                "128",
                "--features",
                "12",
                "--out",
                str(folder / "smoke.json"),
            ],
            progress=progress,
            on_model=lambda identity: model_check(identity, plan, folder, sink),
        )
        if result["fit_count"] != 6 or not all(r["finite_outputs"] for r in result["records"]):
            raise ValueError("incomplete/nonfinite smoke")
    elif phase == "timing":
        model, borders = run.load_checkpoint(plan["model"], output / "timing")
        model_check(
            run.identity(model, borders, plan["model"]),
            plan,
            folder,
            sink,
            smoke_witness=smoke_receipt["identity"],
        )
        result = run.run_inner(
            model,
            borders,
            plan["model"],
            plan["dev_tasks"],
            output / "timing",
            phase="timing_train_only",
            device=plan["device"],
            progress=progress,
        )
        for name in ("scores.csv", "receipt.json", "started.json"):
            (folder / ("timing-" + name)).write_bytes((output / "timing" / name).read_bytes())
        if result["phase"] != "timing_train_only" or result["fit_count"] != 5:
            raise ValueError("wrong timing phase/fit count")
    else:
        raise ValueError("only smoke and timing are in this package")
    fits = sum(r["fit_count"] for r in records)
    if fits != plan["fits"][phase] or len(records) != 6:
        raise ValueError("incomplete fit/task-arm coverage")
    return fits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "timing"), required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    prepared, plan = preparation(args.preparation)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    folder = args.out_dir / "payload"
    folder.mkdir()
    start = time.perf_counter()
    base = {
        "phase": args.phase,
        "package_id": prepared["package_id"],
        "source_sha256": prepared["source_sha256"],
        "plan_sha256": prepared["plan_sha256"],
        "source_commit": prepared["source_commit"],
        "argv": sys.argv if argv is None else argv,
        "started_utc": datetime.now(UTC).isoformat(),
        "payload_complete": False,
        "native_lifecycle": "collect native receipt/setup/execution/termination/allocation release"
        " externally; payload exit is not billing termination",
    }
    base["command_sha256"] = canonical_sha(base["argv"])
    base["requested_environment_sha256"] = canonical_sha(
        {
            "version": plan["environment_version"],
            "dependencies": plan["dependencies"],
        }
    )
    write(folder / "started.json", base)
    write(folder / "source.json", prepared)
    write(folder / "plan.json", plan)
    sink = ManagedArtifacts(prepared, plan, args.phase, folder)
    write(folder / "artifacts.json", sink.receipt)
    sink.upload()  # fail before model IO if persistent storage is unavailable
    with (folder / "payload.log").open("w") as log:
        with (
            contextlib.redirect_stdout(Tee(sys.stdout, log)),
            contextlib.redirect_stderr(Tee(sys.stderr, log)),
        ):
            try:
                info = runtime()
                write(folder / "runtime-main.json", info)
                sink.upload()
                runtime_check(info, plan)
                fits = execute(
                    args.phase,
                    args.out_dir,
                    prepared,
                    plan,
                    sink,
                    smoke_run_id=os.environ.get("TABSIL_SMOKE_RUN_ID"),
                )
                write(
                    folder / "complete.json",
                    {
                        **base,
                        "payload_complete": True,
                        "finite_outputs": True,
                        "fit_count": fits,
                        "finished_utc": datetime.now(UTC).isoformat(),
                        "payload_wall_seconds": time.perf_counter() - start,
                        "runtime_main_sha256": sha(folder / "runtime-main.json"),
                        "model_sha256": sha(folder / "model.json"),
                    },
                )
                sink.upload()
                sink.publish_completion()  # last; also requires native success, checked externally
            except BaseException as error:
                (folder / "complete.json").unlink(missing_ok=True)
                traceback.print_exc()
                write(
                    folder / "failed.json",
                    {
                        **base,
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "payload_wall_seconds": time.perf_counter() - start,
                    },
                )
                try:
                    sink.upload()
                except Exception:
                    traceback.print_exc()  # native AIR logs are the fallback; never claim success
                raise


if __name__ == "__main__":
    main()
