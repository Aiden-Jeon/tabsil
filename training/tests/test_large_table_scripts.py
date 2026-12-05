"""The large-table diagnostics (`training/scripts/large_tables/`): the gap breakdown on a small
made-up run and reference pool, and the profile's instrumentation on a tiny model (CPU)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from train_helpers import load_script, tiny_model


def _gap():
    return load_script("scripts/large_tables/gap_breakdown.py", "large_gap_breakdown")


def _profile():
    return load_script("scripts/large_tables/profile_large.py", "large_profile")


def _made_up_run(tmp_path):
    """A run folder (tasks.csv, results_per_split.csv) and artifacts with one reference."""
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for d, n, split_type in (("a", 150_000, "random"), ("b", 900_000, "temporal"),
                             ("c", 5_000, "random")):  # fmt: skip
        for s in range(2):
            rows.append({"dataset": d, "fold": s, "repeat": 0, "split": s, "max_train_rows": n,
                         "n_features": 12, "n_classes": 2, "problem_type": "binary",
                         "task_type": split_type, "num_cols_after_preprocessing": 12,
                         "num_text_cols": 0, "num_high_cardinality_cats": int(d == "b"),
                         "has_categorical": True, "has_datetime": d == "b",
                         "target_imbalance_ratio": 1.0, "skip_reason": None})  # fmt: skip
    pd.DataFrame(rows).to_csv(run / "tasks.csv", index=False)
    ours = {("a", 0): 0.11, ("a", 1): 0.11, ("b", 0): 0.2, ("b", 1): 0.2, ("c", 0): 0.1,
            ("c", 1): 0.1}  # fmt: skip
    pd.DataFrame(
        [
            {
                "dataset": d,
                "fold": f,
                "method": "tabsil",
                "metric_error": e,
                "time_train_s": 1.0,
                "time_infer_s": 2.0,
                "imputed": False,
            }
            for (d, f), e in ours.items()
        ]  # fmt: skip
    ).to_csv(run / "results_per_split.csv", index=False)
    art = tmp_path / "artifacts" / "beyondarena-x" / "methods" / "TA-TabPFN-3.5" / "results"
    art.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "dataset": d,
                "fold": f,
                "method": "TA-TABPFN-3.5 (default)",
                "metric_error": 0.1,
                "time_train_s": 1.0,
                "time_infer_s": 1.0,
            }
            for (d, f) in ours
        ]  # fmt: skip
    ).to_parquet(art / "hpo_results.parquet")
    return run, tmp_path / "artifacts"


def test_gap_breakdown_ratios_and_groups(tmp_path):
    pytest.importorskip("pyarrow")
    script = _gap()
    run, artifacts = _made_up_run(tmp_path)
    out = tmp_path / "out"
    script.main(["--run-dir", str(run), "--artifacts", str(artifacts), "--out-dir", str(out),
                 "--bootstrap", "200"])  # fmt: skip
    per_dataset = pd.read_csv(out / "per_dataset.csv", index_col=0)
    np.testing.assert_allclose(np.exp(per_dataset.loc["a", "log_TabPFN-3.5"]), 1.1)
    np.testing.assert_allclose(np.exp(per_dataset.loc["b", "log_TabPFN-3.5"]), 2.0)
    groups = pd.read_csv(out / "groups.csv")
    top = groups[(groups["group"] == "all >= min rows") & (groups["reference"] == "TabPFN-3.5")]
    # the two datasets with at least 100,000 training rows; c (5,000) is left out
    assert int(top["datasets"].iloc[0]) == 2
    np.testing.assert_allclose(top["G"].iloc[0], np.sqrt(1.1 * 2.0))
    assert (out / "gap_breakdown.md").read_text().startswith("# Gap breakdown")


@pytest.mark.parametrize("path", ["context", "joint"])
def test_profile_instruments_the_chunked_forward(path, monkeypatch):
    script = _profile()
    model = tiny_model()
    # chunks of 8 rows: the chunked stages (and the training/test split of the block pairs) run
    monkeypatch.setattr(type(model), "inference_chunk_cells", 8 * 8)
    spec = ("regression", 0, 40, 24, 5, 1, 4)
    X, y, cat = script.make_table(spec)
    borders = torch.linspace(-4, 4, 33)
    row = script.profile_gpu(model, borders, spec, X, y, cat, path, torch.device("cpu"))
    assert row["fit"] > 0 and row["predict"] > 0
    assert row["stages 0-2 (chunked)"] > 0
    assert row["calls"]["pair, training rows"] > 0 and row["calls"]["pair, test rows"] > 0
    assert row["context_kept"] == (path == "context")
    # the patches are undone
    assert type(model)._interleaved_pair.__name__ == "_interleaved_pair"


def test_profile_preprocessing_times_every_kind():
    script = _profile()
    spec = ("binary", 2, 50, 20, 4, 1, 30)
    X, y, cat = script.make_table(spec)
    times = script.preprocessing_times(X, cat, 50, ["standard", "power", "robust", "quantile"])
    for kind in ("standard", "power", "robust", "quantile"):
        assert times[f"{kind}: fit"] >= 0 and times[f"{kind}: transform test"] >= 0


def test_profile_speed_variants_are_undone():
    script = _profile()
    model = tiny_model()
    before = model.inference_chunk_cells
    with script.speed_variant(model, "chunk4"):
        assert model.inference_chunk_cells == 4 * before
    assert model.inference_chunk_cells == before
    with script.speed_variant(model, "plain"):
        pass
    with pytest.raises(ValueError), script.speed_variant(model, "fastest"):
        pass


def _split_rows(rows):
    return pd.DataFrame(
        [
            {
                "dataset": d,
                "fold": f,
                "metric_error": e,
                "time_train_s": 1.0,
                "time_infer_s": 1.0,
                "imputed": imp,
                "problem_type": "binary",
            }
            for d, f, e, imp in rows
        ]  # fmt: skip
    )


def test_paired_large_joins_a_rerun_and_compares(tmp_path):
    pytest.importorskip("scipy")
    script = load_script("scripts/large_tables/paired_large.py", "large_paired")
    run, _ = _made_up_run(tmp_path)
    control = _split_rows([("a", 0, 0.1, False), ("a", 1, 0.1, False), ("b", 0, 0.2, False),
                           ("b", 1, 0.2, False)])  # fmt: skip
    first = _split_rows([("a", 0, 0.09, False), ("a", 1, 0.09, False), ("b", 0, 0.5, True),
                         ("b", 1, 0.5, True)])  # fmt: skip
    rerun = _split_rows([("b", 0, 0.22, False), ("b", 1, 0.22, False)])
    for name, frame in (("control", control), ("first", first), ("rerun", rerun)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    joined = script.read_run(f"{tmp_path / 'first.csv'}+{tmp_path / 'rerun.csv'}")
    assert len(joined) == 4 and not joined["imputed"].any()
    with pytest.raises(ValueError):
        script.read_run(f"{tmp_path / 'first.csv'}+{tmp_path / 'first.csv'}")
    out = tmp_path / "out"
    script.main(["--tasks", str(run / "tasks.csv"), "--control", str(tmp_path / "control.csv"),
                 "--arm", f"x={tmp_path / 'first.csv'}+{tmp_path / 'rerun.csv'}",
                 "--arm", f"y={tmp_path / 'first.csv'}", "--out-dir", str(out)])  # fmt: skip
    per = pd.read_csv(out / "x_per_dataset.csv").set_index("dataset")
    np.testing.assert_allclose(per.loc["a", "ratio"], 0.9)
    np.testing.assert_allclose(per.loc["b", "ratio"], 1.1)
    wide = pd.read_csv(out / "paired_large_wide.csv").set_index("dataset")
    assert pd.isna(wide.loc["b", "y"])  # b failed in y's only run: left out of y
