"""Mock/static checks only: no real estimator, model, download or service call."""

import copy
import importlib
import io
import json
import shlex
from pathlib import Path
from string import Template
from types import SimpleNamespace

import numpy as np
import pytest
from test_rank1_eval_protocol import fake_estimators, fake_task


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return SimpleNamespace(
        **{
            name: importlib.import_module("rank1_eval." + name)
            for name in ("feasibility", "prepare_feasibility", "run", "validate")
        }
    )


@pytest.fixture
def prepared(modules, monkeypatch, tmp_path):
    f = modules.feasibility
    plan = json.loads(Path(f.__file__).with_name("feasibility-plan.json").read_text())
    plan["device"] = "cpu"  # only fake estimators run here
    manifest = {
        "package_id": "fixture",
        "source_sha256": "source",
        "plan_sha256": "plan",
        "source_commit": "commit",
    }
    events = []

    class Sink:
        receipt = {"artifact_uri": "runs:/fixture/persistent"}

        def __init__(self, prepared, plan, phase, folder):
            self.folder = folder

        def upload(self):
            events.append(("upload", sorted(p.name for p in self.folder.iterdir())))

        def publish_completion(self):
            events.append(("complete", json.loads((self.folder / "complete.json").read_text())))

        def require_smoke(self, run_id, prepared):
            events.append(("require_smoke", run_id))
            if run_id != "passed-smoke":
                raise ValueError("no passed smoke")
            return {"identity": {"mock": True}}

    monkeypatch.setattr(f, "preparation", lambda path: (manifest, plan))
    monkeypatch.setattr(f, "ManagedArtifacts", Sink)
    monkeypatch.setattr(f, "runtime", lambda: {"mock": True})
    monkeypatch.setattr(f, "runtime_check", lambda info, plan: None)
    return SimpleNamespace(plan=plan, manifest=manifest, events=events, output=tmp_path / "output")


def test_prepared_timing_arguments_reach_only_train_rows_and_five_fits(
    modules, prepared, monkeypatch
):
    from tabsil_train.benchmarks.tabular import amlb

    trace = []
    fake_estimators(monkeypatch, modules, trace, train_only=True)
    monkeypatch.setattr(
        amlb, "load_openml_task", lambda i: fake_task(i, poisoned=True, regression=i == 167210)
    )
    monkeypatch.setattr(modules.run, "load_checkpoint", lambda *a: (SimpleNamespace(), None))
    monkeypatch.setattr(modules.run, "identity", lambda *a: {"mock": True})
    monkeypatch.setattr(
        modules.feasibility,
        "model_check",
        lambda identity, plan, folder, sink, **kw: modules.feasibility.write(
            folder / "model.json", identity
        ),
    )
    monkeypatch.setenv("TABSIL_SMOKE_RUN_ID", "passed-smoke")
    cfg = modules.prepare_feasibility.job_config(prepared.manifest, prepared.plan, "timing")
    tokens = shlex.split(
        Template(cfg["command"].split("&&")[1]).substitute(CODE_SOURCE_PATH="/fixture")
    )
    assert tokens[:3] == ["python", "-m", "rank1_eval.feasibility"]
    tokens[-1] = str(prepared.output)
    modules.feasibility.main(tokens[3:])
    complete = prepared.events[-1][1]
    assert prepared.events[-1][0] == "complete" and complete["fit_count"] == 5
    assert prepared.events[0][0] == "upload"  # durable start before any runtime/model work
    assert ("require_smoke", "passed-smoke") in prepared.events
    assert sum(action == "fit" for action, _, _ in trace) == 5
    assert all(max(rows) < 80 for _, _, rows in trace)
    scores = json.loads((prepared.output / "payload/progress.json").read_text())
    assert len(scores["records"]) == 6 and scores["fit_count"] == 5


def test_failure_is_persisted_and_never_gets_a_complete_marker(modules, prepared, monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError("mock payload failed")

    monkeypatch.setattr(modules.feasibility, "execute", fail)
    with pytest.raises(RuntimeError, match="mock payload"):
        modules.feasibility.main(
            ["--phase", "smoke", "--preparation", "unused", "--out-dir", str(prepared.output)]
        )
    assert not (prepared.output / "payload/complete.json").exists()
    assert "failed.json" in prepared.events[-1][1]
    assert "mock payload failed" in (prepared.output / "payload/payload.log").read_text()


def test_smoke_reaches_six_fake_fits_at_the_fixed_shape(modules, prepared, monkeypatch):
    from tabsil_train import hub

    smoke = importlib.import_module("rank1_eval.smoke")
    fits = []

    class FakeEstimator:
        def __init__(self, *a, **kw):
            assert kw["n_estimators"] == 8 and kw["random_state"] == 0

        def fit(self, X, y):
            assert X.shape == (128, 12) and len(y) == 128
            fits.append(1)
            return self

        def predict_proba(self, X):
            assert X.shape == (5, 12)
            return np.full((5, 3), 1 / 3)

        def predict(self, X):
            assert X.shape == (5, 12)
            return np.zeros(5)

    monkeypatch.setattr(hub, "load_model", lambda *a: (SimpleNamespace(), None))
    monkeypatch.setattr(modules.run, "identity", lambda *a: {"mock": True})
    monkeypatch.setattr(
        modules.feasibility,
        "model_check",
        lambda identity, plan, folder, sink, **kw: modules.feasibility.write(
            folder / "model.json", identity
        ),
    )
    monkeypatch.setattr(smoke, "estimator_classes", lambda arm: (FakeEstimator, FakeEstimator))
    modules.feasibility.main(
        ["--phase", "smoke", "--preparation", "unused", "--out-dir", str(prepared.output)]
    )
    assert len(fits) == 6
    assert prepared.events[-1][0] == "complete" and prepared.events[-1][1]["fit_count"] == 6


def test_only_two_phases_and_no_implicit_followup(modules, prepared, monkeypatch):
    calls = []

    def execute(phase, output, *a, **kw):
        calls.append(phase)
        modules.feasibility.write(output / "payload/model.json", {"mock": True})
        return 6

    monkeypatch.setattr(modules.feasibility, "execute", execute)
    modules.feasibility.main(
        ["--phase", "smoke", "--preparation", "unused", "--out-dir", str(prepared.output)]
    )
    assert calls == ["smoke"]
    for phase in ("inner", "confirm", "final", "train"):
        with pytest.raises(SystemExit):
            modules.feasibility.main(
                ["--phase", phase, "--preparation", "unused", "--out-dir", "unused"]
            )
    for phase, minutes in (("smoke", 10), ("timing", 30)):
        cfg = modules.prepare_feasibility.job_config(prepared.manifest, prepared.plan, phase)
        assert cfg["max_retries"] == 0 and cfg["timeout_minutes"] == minutes
        assert cfg["compute"] == {"accelerator_type": "GPU_1xH100", "num_accelerators": 1}
        assert cfg["env_variables"]["TABSIL_SMOKE_RUN_ID"] == ""


def test_managed_artifacts_uploads_only_receipts_and_completion_last(modules, tmp_path):
    f = modules.feasibility
    sink = object.__new__(f.ManagedArtifacts)
    sink.folder, sink.run_id, sink.prefix = tmp_path, "run", "prefix"
    uploaded = []
    sink.client = SimpleNamespace(
        log_artifact=lambda run, path, prefix: uploaded.append(Path(path).name)
    )
    for name in ("started.json", "payload.log", "weights.pt", "complete.json"):
        (tmp_path / name).write_text("fixture")
    sink.upload()
    assert "weights.pt" not in uploaded and "complete.json" not in uploaded
    sink.publish_completion()
    assert uploaded[-1] == "complete.json"


def test_timing_requires_matching_finished_smoke_receipt(modules, tmp_path):
    f = modules.feasibility
    sink = object.__new__(f.ManagedArtifacts)
    sink.folder = tmp_path
    receipt = {
        "phase": "smoke",
        "package_id": "pkg",
        "source_sha256": "source",
        "plan_sha256": "plan",
        "fit_count": 6,
        "finite_outputs": True,
        "payload_complete": True,
    }
    path = tmp_path / "smoke.json"
    path.write_text(json.dumps(receipt))
    sink.client = SimpleNamespace(
        get_run=lambda run: SimpleNamespace(info=SimpleNamespace(status="FINISHED")),
        download_artifacts=lambda *a: str(path),
    )
    manifest = {k: receipt[k] for k in ("package_id", "source_sha256", "plan_sha256")}
    with pytest.raises(ValueError, match="legacy receipts"):
        sink.require_smoke("run", manifest)
    receipt["fit_count"] = 5
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="smoke receipt"):
        sink.require_smoke("run", manifest)
    with pytest.raises(ValueError, match="finished smoke"):
        sink.require_smoke(None, manifest)


def test_source_change_is_rejected_before_execution(modules, tmp_path, monkeypatch):
    f = modules.feasibility
    root = tmp_path / "source"
    script = root / "training/scripts/rank1_eval/feasibility.py"
    script.parent.mkdir(parents=True)
    script.write_text("source fixture")
    plan = script.with_name("feasibility-plan.json")
    f.write(plan, {"fixture": True})
    files = {str(p.relative_to(root)): f.sha(p) for p in (script, plan)}
    manifest = {
        "files": files,
        "source_sha256": f.canonical_sha(files),
        "plan_sha256": f.canonical_sha({"fixture": True}),
    }
    path = root / "preparation.json"
    f.write(path, manifest)
    monkeypatch.setattr(f, "__file__", str(script))
    assert f.preparation(path)[0] == manifest
    script.write_text("changed")
    with pytest.raises(ValueError, match="source mismatch"):
        f.preparation(path)


def test_imported_versions_not_distribution_inventory_control_runtime_guard(modules):
    f = modules.feasibility
    plan = json.loads(Path(f.__file__).with_name("feasibility-plan.json").read_text())
    names = {
        "scikit-learn": "sklearn",
        "huggingface-hub": "huggingface_hub",
        "mlflow-skinny": "mlflow",
    }
    info = {
        "visible_gpu_count": 1,
        "gpu_name": "NVIDIA H100",
        "modules": {
            names.get(p, p): {"imported_version": v}
            for p, v in (r.split("==") for r in plan["dependencies"])
        },
    }
    info["modules"]["torch"] = {"imported_version": "2.11.0+cu130"}
    f.runtime_check(info, plan)
    info["modules"]["sklearn"] = {
        "imported_version": "wrong",
        "distribution_metadata_version": "1.9.1",
    }
    with pytest.raises(ValueError, match="imported version"):
        f.runtime_check(info, plan)


def test_pinned_model_config_inference_and_seed_guard_without_constructing_model(modules, tmp_path):
    f = modules.feasibility
    plan = json.loads(Path(f.__file__).with_name("feasibility-plan.json").read_text())
    identity = {
        "model": plan["model"],
        "model_type": plan["hub_config"]["model_type"],
        "model_config": copy.deepcopy(plan["hub_config"]["model"]),
        "inference": {
            task: copy.deepcopy(plan["hub_config"]["inference"])
            for task in ("classification", "regression")
        },
        "member_seed": 0,
        "split_seed": 20261201,
        "weights_digest": "0" * 40,
        "source_sha256": {"fixture.py": "0" * 64},
    }
    sink = SimpleNamespace(upload=lambda: None)
    f.model_check(identity, plan, tmp_path, sink)
    saved = json.loads((tmp_path / "model.json").read_text())
    assert saved["model_config_sha256"] == f.canonical_sha(identity["model_config"])
    identity["member_seed"] = 1
    with pytest.raises(ValueError, match="seed"):
        f.model_check(identity, plan, tmp_path, sink)
    identity["member_seed"] = 0
    identity["model_config"]["rope_base"] = 1000
    with pytest.raises(ValueError, match="model config"):
        f.model_check(identity, plan, tmp_path, sink)


def test_log_tee_preserves_runtime_stream_interface(modules):
    stream, log = io.StringIO(), io.StringIO()
    tee = modules.feasibility.Tee(stream, log)
    assert tee.isatty() == stream.isatty()
    tee.write("fixture")
    tee.flush()
    assert stream.getvalue() == log.getvalue() == "fixture"
