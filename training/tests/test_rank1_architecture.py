"""Real CPU training/init/resume checks for the opt-in architecture."""

import json
from dataclasses import asdict, replace

import pytest
import torch
from train_helpers import load_script, tabsil_smoke, tiny_model

from tabsil import hub, models
from tabsil.models.grouped_kv_column_row_transformer import GroupedKVColumnRowTransformer
from tabsil_train.training.loop import check_checkpoint, train

MODEL_TYPE = "grouped_kv_column_row_transformer"


def test_cli_selects_model_and_rejects_ignored_or_mismatched_options():
    script = load_script("scripts/train.py", "rank1_train_script")
    assert script.build_config(script.parse_args([])).model_type == "column_row_transformer"
    args = script.parse_args(["--model-type", MODEL_TYPE, "--query-kv-heads", "2"])
    config = script.build_config(args)
    assert config.model_config().query_kv_heads == 2
    with pytest.raises(SystemExit, match="requires --model-type"):
        script.build_config(script.parse_args(["--query-kv-heads", "2"]))
    with pytest.raises(SystemExit, match="query_kv_heads"):
        script.build_config(script.parse_args(["--model-type", MODEL_TYPE]))  # smoke H=2, G=4
    source = script.run_architecture({key: str(value) for key, value in asdict(config).items()})
    assert script.build_config(args, source).model_config() == config.model_config()
    source["query_kv_heads"] = 1
    with pytest.raises(SystemExit, match="query_kv_heads"):
        script.build_config(args, source)


def test_local_transfer_receipt_and_strict_checkpoint_guards(tmp_path):
    script = load_script("scripts/rank1_architecture_transfer.py", "rank1_transfer_script")
    source = tiny_model()
    borders = torch.linspace(-4, 4, 33)
    path = tmp_path / "source.pt"
    models.save_checkpoint(path, source, borders)
    out = tmp_path / "converted"
    receipt = script.transfer(path, out, 2)
    assert receipt == json.loads((out / "transfer.json").read_text())
    assert receipt["source_sha256"][path.name] == script.sha256(path)
    assert receipt["function_equivalent"] is False
    assert receipt["optimizer_transferred"] is False
    converted, _ = hub.from_pretrained(out)
    assert isinstance(converted, GroupedKVColumnRowTransformer)
    with pytest.raises(ValueError, match="already exists"):
        script.transfer(path, out, 2)
    with pytest.raises(FileNotFoundError):
        script.transfer(tmp_path / "no-network-fallback", tmp_path / "new", 2)
    local = hub.save_pretrained(source, borders, tmp_path / "source_hub")
    assert script.transfer(local, tmp_path / "converted1", 1)["function_equivalent"] is True


def test_real_training_save_resume_and_behavior_mismatch(tmp_path):
    config = tabsil_smoke(
        model_type=MODEL_TYPE,
        query_kv_heads=2,
        steps=4,
        warmup_steps=1,
        filter_unpredictable=False,
        border_datasets=4,
        batch_size=2,
        micro_batch=2,
        min_rows=16,
        max_rows=16,
        max_features=3,
        max_cells=48,
        val_every=2,
        checkpoint_every=2,
        log_every=2,
        collapse_threshold=None,
    )
    # Ordinary init cannot silently relabel v1 weights, even with identical shapes.
    baseline = replace(config, model_type="column_row_transformer")
    source_path = tmp_path / "baseline.pt"
    source = baseline.build_model()
    borders = torch.linspace(-4, 4, 33)
    models.save_checkpoint(source_path, source, borders)
    state = torch.load(source_path, weights_only=True)
    with pytest.raises(ValueError, match="column_row_transformer model"):
        check_checkpoint(state, config, "init_from")
    legacy = {k: v for k, v in state.items() if k not in ("model_type", "config")}
    with pytest.raises(ValueError, match="column_row_transformer model"):
        check_checkpoint(legacy, config, "init_from")
    legacy["model_type"] = MODEL_TYPE
    with pytest.raises(ValueError, match="explicit weight transfer"):
        check_checkpoint(legacy, config, "init_from")
    converted = GroupedKVColumnRowTransformer.from_shared(source, query_kv_heads=2)
    models.save_checkpoint(tmp_path / "init.pt", converted, borders)
    result = train(config, tmp_path / "run", init_from=tmp_path / "init.pt", mlflow_log=False)
    assert result["history"]["step"][-1] == 4
    loaded, _ = models.load_checkpoint(result["final_path"])
    assert loaded.config == config.model_config()
    latest = tmp_path / "run" / "latest.pt"
    state = torch.load(latest, weights_only=True)
    with pytest.raises(ValueError, match="query_kv_heads"):
        check_checkpoint(state, replace(config, query_kv_heads=1), "resume_from")
    result = train(
        replace(config, steps=6), tmp_path / "resumed", resume_from=latest, mlflow_log=False
    )
    assert result["history"]["step"][-1] == 6
