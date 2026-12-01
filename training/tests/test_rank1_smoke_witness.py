"""Tiny stdlib/mocked receipt guards: no model, prior, tree, weights or service IO."""

import copy
import importlib
import json
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def witness_case(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    f = importlib.import_module("rank1_eval.feasibility")
    plan = json.loads(Path(f.__file__).with_name("feasibility-plan.json").read_text())
    prepared = {"package_id": "fixture", "source_sha256": "source", "plan_sha256": "plan"}
    identity = {
        "model": plan["model"],
        "model_type": plan["hub_config"]["model_type"],
        "model_config": copy.deepcopy(plan["hub_config"]["model"]),
        "inference": {
            t: copy.deepcopy(plan["hub_config"]["inference"])
            for t in ("classification", "regression")
        },
        "member_seed": 0,
        "split_seed": 20261201,
        "weights_digest": "0" * 40,
        "source_sha256": {"src/tabsil/fixture.py": "a" * 64},
    }
    # Registry normalization only; never import/construct a neural backbone.
    tabsil = types.ModuleType("tabsil")
    tabsil.__path__ = []
    models = types.ModuleType("tabsil.models")
    models.canonical_model_type = lambda name: {"alias": identity["model_type"]}.get(name, name)
    models.config_dict = lambda config: config
    models.config_from_dict = lambda kind, config: {**plan["hub_config"]["model"], **config}
    monkeypatch.setitem(sys.modules, "tabsil", tabsil)
    monkeypatch.setitem(sys.modules, "tabsil.models", models)

    remote = tmp_path / "remote-artifacts"
    remote.mkdir()
    f.write(remote / "model.json", identity)
    completion = {
        **prepared,
        "phase": "smoke",
        "fit_count": 6,
        "finite_outputs": True,
        "payload_complete": True,
        "model_sha256": f.sha(remote / "model.json"),
    }
    f.write(remote / "complete.json", completion)
    output = tmp_path / "timing"
    (output / "payload").mkdir(parents=True)
    sink = object.__new__(f.ManagedArtifacts)
    sink.folder = output / "payload"
    sink.upload = lambda: None
    downloads, loaded, fitted = [], [], []

    def download(run_id, path, destination):
        # MLflow2.22's concrete precondition, intentionally enforced by this fake client.
        assert Path(destination).is_dir(), "MLflow destination must exist before download"
        downloads.append((run_id, path))
        local = Path(destination) / Path(path).name
        shutil.copyfile(remote / local.name, local)
        return str(local)

    sink.client = SimpleNamespace(
        get_run=lambda run: SimpleNamespace(info=SimpleNamespace(status="FINISHED")),
        download_artifacts=download,
    )

    def load(*args):
        loaded.append(1)
        return object(), None

    def fit(*args, **kwargs):
        fitted.append(1)
        raise AssertionError("a rejected witness must not reach estimator fits")

    run = SimpleNamespace(load_checkpoint=load, identity=lambda *a: identity, run_inner=fit)
    package = importlib.import_module("rank1_eval")
    for name, module in (("run", run), ("smoke", SimpleNamespace())):
        monkeypatch.setattr(package, name, module, raising=False)
        monkeypatch.setitem(sys.modules, "rank1_eval." + name, module)
    return SimpleNamespace(
        f=f,
        plan=plan,
        prepared=prepared,
        identity=identity,
        completion=completion,
        remote=remote,
        output=output,
        sink=sink,
        downloads=downloads,
        loaded=loaded,
        fitted=fitted,
    )


def test_matching_witness_downloads_into_existing_directory_and_ignores_process_paths(witness_case):
    c = witness_case
    witness = c.sink.require_smoke("smoke-run", c.prepared)
    assert [Path(path).name for _, path in c.downloads] == ["complete.json", "model.json"]
    assert witness["model_sha256"] == c.f.sha(c.remote / "model.json")
    assert witness["identity"]["weights_digest"] == "0" * 40
    # Representation/order and process-local import locations are not equality requirements.
    timing = copy.deepcopy(c.identity)
    timing["model_type"] = "alias"
    timing["model_config"].pop("rope_base")  # a registry default is restored
    timing["runtime_main_process_file"] = "/different/environment/module.py"
    c.f.model_check(timing, c.plan, c.output / "payload", c.sink, smoke_witness=witness["identity"])


@pytest.mark.parametrize(
    "change,error,loads",
    [
        ("tensors", "weights_digest", 1),
        ("source", "source_sha256", 1),
        ("artifact_hash", "artifact hash mismatch", 0),
        ("legacy", "legacy receipts", 0),
        ("missing_model", "required smoke model witness", 0),
        ("incomplete_identity", "incomplete.*model witness", 0),
    ],
)
def test_mismatching_or_missing_witness_blocks_fits(witness_case, change, error, loads):
    c = witness_case
    if change == "tensors":
        c.identity["weights_digest"] = "1" * 40  # same URI/config/inference/seeds
    elif change == "source":
        c.identity["source_sha256"] = {"src/tabsil/fixture.py": "b" * 64}
    elif change == "artifact_hash":
        c.completion["model_sha256"] = "f" * 64
    elif change == "legacy":
        del c.completion["model_sha256"]
    elif change == "missing_model":
        (c.remote / "model.json").unlink()
    else:
        bad = copy.deepcopy(c.identity)
        del bad["weights_digest"]
        c.f.write(c.remote / "model.json", bad)
        c.completion["model_sha256"] = c.f.sha(c.remote / "model.json")
    c.f.write(c.remote / "complete.json", c.completion)
    with pytest.raises(ValueError, match=error):
        c.f.execute("timing", c.output, c.prepared, c.plan, c.sink, smoke_run_id="smoke-run")
    assert len(c.loaded) == loads
    assert not c.fitted  # the real phase runner never reaches run_inner/estimator fitting


def test_completion_binds_actual_model_artifact(witness_case, monkeypatch, tmp_path):
    c = witness_case
    prepared = {**c.prepared, "source_commit": "commit"}
    monkeypatch.setattr(c.f, "preparation", lambda path: (prepared, c.plan))
    monkeypatch.setattr(c.f, "runtime", lambda: {"scope": "mock main process"})
    monkeypatch.setattr(c.f, "runtime_check", lambda *a: None)
    completed = []

    class Sink:
        receipt = {"artifact_uri": "runs:/mock/persistent"}

        def __init__(self, prepared, plan, phase, folder):
            self.folder = folder

        def upload(self):
            pass

        def publish_completion(self):
            completed.append(json.loads((self.folder / "complete.json").read_text()))

    def execute(phase, output, *args, **kwargs):
        c.f.write(output / "payload/model.json", c.identity)
        return 6

    monkeypatch.setattr(c.f, "ManagedArtifacts", Sink)
    monkeypatch.setattr(c.f, "execute", execute)
    output = tmp_path / "smoke-output"
    c.f.main(["--phase", "smoke", "--preparation", "unused", "--out-dir", str(output)])
    assert completed[0]["model_sha256"] == c.f.sha(output / "payload/model.json")


def test_absent_verified_witness_blocks_model_load(witness_case, monkeypatch):
    c = witness_case
    monkeypatch.setattr(c.sink, "require_smoke", lambda *a: None)
    with pytest.raises(ValueError, match="verified smoke model witness"):
        c.f.execute("timing", c.output, c.prepared, c.plan, c.sink, smoke_run_id="smoke-run")
    assert not c.loaded and not c.fitted
