"""Small cache-routing regression tests; no benchmark download or estimator fit."""

import json
from pathlib import Path

import pytest
import torch
from train_helpers import load_script, tiny_model

from tabsil.models import save_checkpoint
from tabsil.models.column_row_transformer import ColumnRowTransformerConfig
from tabsil.models.grouped_kv_column_row_transformer import GroupedKVColumnRowTransformer
from tabsil_train.benchmarks.tabular import arena


def test_same_checkpoint_path_and_tensors_with_new_g_do_not_reuse_split_cache(tmp_path):
    script = load_script("scripts/eval.py", "rank1_cache_eval")
    source = tiny_model(nhead=4)
    path = tmp_path / "candidate.pt"
    borders = torch.linspace(-4, 4, 33)
    args = script.parse_args(
        ["--suite", "tabarena-lite", "--classifier-path", str(path), "--out-dir", str(tmp_path)]
    )
    paths = {"classification": str(path)}
    fingerprints, digests, jobs = [], [], []
    for groups in (1, 1, 4):
        model = GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=groups)
        save_checkpoint(path, model, borders)
        factory = script.make_estimator_factory("classification", args)
        fingerprint = script.arena_fingerprint(args, paths, {"classification": factory})
        fingerprints.append(fingerprint)
        digests.append(script.weights_digest(factory.model, factory.borders))
        # This is the real shard cache route used for finished split discovery.
        job = script.shard_jobs(
            [("fixture", 1)], tmp_path, args.suite, arena._run_id(fingerprint, "tabsil")
        )[0]
        jobs.append(job)
        if len(jobs) == 1:
            cached = Path(job["cache"]) / "data/tabsil/fixture/0_0/results.pkl"
            cached.parent.mkdir(parents=True)
            cached.write_bytes(b"completed fixture split")
    assert len(set(digests)) == 1  # tensor/borders identity intentionally unchanged
    assert fingerprints[0] == fingerprints[1] != fingerprints[2]
    assert [script._splits_cached(job) for job in jobs] == [1, 1, 0]
    assert json.loads(fingerprints[2])["models"]["classification"]["config"]["query_kv_heads"] == 4


def test_registered_identity_normalizes_defaults_aliases_and_nested_key_order(monkeypatch):
    script = load_script("scripts/eval.py", "rank1_identity_eval")
    source = tiny_model(nhead=4)
    original = source.config.to_dict()
    expected = script.arena_model_identity(source)
    monkeypatch.setattr(source.config, "to_dict", lambda: dict(reversed(list(original.items()))))
    assert script.arena_model_identity(source) == expected
    # Registry parsing fills omitted defaults; the full config still identifies the model.
    sparse = {
        key: value
        for key, value in original.items()
        if value != getattr(ColumnRowTransformerConfig(), key)
    }
    monkeypatch.setattr(source.config, "to_dict", lambda: sparse)
    assert script.arena_model_identity(source) == expected
    from tabsil import models

    monkeypatch.setitem(models.MODEL_TYPE_ALIASES, "rank1-test-alias", source.model_type)
    monkeypatch.setattr(source, "model_type", "rank1-test-alias")
    assert script.arena_model_identity(source) == expected


def test_model_identity_is_task_specific_and_preserves_other_cache_inputs(tmp_path, monkeypatch):
    script = load_script("scripts/eval.py", "rank1_tasks_eval")
    source = tiny_model(nhead=4)
    variant = GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=1)
    models = {"classification": source, "regression": variant}
    borders = torch.linspace(-4, 4, 33)
    monkeypatch.setattr(script, "load_model", lambda path, task, out: (models[task], borders))
    args = script.parse_args(
        [
            "--classifier-path",
            "same",
            "--regressor-path",
            "same",
            "--seed",
            "7",
            "--max-features-per-member",
            "6",
            "--out-dir",
            str(tmp_path),
        ]
    )
    paths = {task: "same" for task in models}
    factories = {task: script.make_estimator_factory(task, args) for task in models}
    fingerprint = script.arena_fingerprint(args, paths, factories)
    value = json.loads(fingerprint)
    assert value["models"]["classification"]["model_type"] == "column_row_transformer"
    assert value["models"]["regression"]["model_type"] == variant.model_type
    assert value["paths"] == paths and value["seed"] == 7
    assert value["max_features_per_member"] == 6
    assert value["weights"] == {
        task: script.weights_digest(model, borders) for task, model in models.items()
    }
    # Key order cannot change either the serialized fingerprint or its run ID.
    for model in models.values():
        config = model.config.to_dict()
        monkeypatch.setattr(
            model.config, "to_dict", lambda c=config: dict(reversed(list(c.items())))
        )
    assert (
        script.arena_fingerprint(
            args, dict(reversed(list(paths.items()))), dict(reversed(list(factories.items())))
        )
        == fingerprint
    )
    source.config.rope_base = float("nan")
    # Restore an actual dataclass serialization to exercise the nonfinite guard.
    monkeypatch.delattr(source.config, "to_dict")
    with pytest.raises(ValueError, match="JSON"):
        script.arena_fingerprint(args, paths, factories)
