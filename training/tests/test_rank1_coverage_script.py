"""`scripts/rank1_training/prior_coverage.py` on tiny tables: the rows its diagnostic probe sees,
its actual-filter protocol (the training probe's own decision), and the provenance it writes."""

from dataclasses import replace

import numpy as np
import pytest
from train_helpers import load_script, tabsil_smoke

TINY = dict(
    min_rows=200,
    max_rows=200,
    min_train_fraction=0.8,
    max_train_fraction=0.8,
    max_features=6,
    max_cells=200 * 6,
)


@pytest.fixture
def coverage(monkeypatch):
    script = load_script("scripts/rank1_training/prior_coverage.py", "prior_coverage_script")
    monkeypatch.setattr(
        script,
        "stage_config",
        lambda stage, prior_type: replace(tabsil_smoke(), prior_type=prior_type, **TINY),
    )
    return script


def test_the_probe_rows_of_the_recorded_runs_and_the_train_only_option(coverage):
    # the recorded runs: a seed-0 permutation of every row, cut at 3,000
    assert np.array_equal(
        coverage.probe_index(5_000, 4_000), np.random.default_rng(0).permutation(5_000)[:3_000]
    )
    train = coverage.probe_index(5_000, 4_000, "train", 3_000)
    assert len(train) == 3_000 and train.max() < 4_000
    assert len(coverage.probe_index(800, 640, "all", 0)) == 800  # no cap
    assert sorted(coverage.probe_index(800, 640, "train", 0)) == list(range(640))
    with pytest.raises(ValueError):
        coverage.probe_index(10, 5, "eval")


def test_the_actual_filter_repeats_the_training_decision(coverage):
    # The nontrivial prior's generator already drew its tables again until this probe, on these
    # rows in this order, kept them: the protocol decides the same and rejects none of them
    for task in ("classification", "regression"):
        rows = coverage.actual_filter_tables(
            ("graph_scm_hicard_missing_nontrivial", task, 2, 11, 4)
        )
        assert len(rows) == 4 and all(r["rows"] == 200 for r in rows)
        assert [r["trivial_rejected"] for r in rows] == [False] * 4
    # on the control prior it returns one decision per delivered table
    rows = coverage.actual_filter_tables(("graph_scm_hicard_missing", "classification", 2, 11, 4))
    assert all(isinstance(r["trivial_rejected"], bool) for r in rows)
    assert all(r["n_classes"] >= 2 for r in rows)


def test_the_diagnostic_rows_follow_the_options(coverage):
    rows = coverage.prior_tables(("graph_scm_hicard_missing", "regression", 2, 3, 2, "train", 0))
    assert len(rows) == 2 and all(0.0 <= r["probe_ratio"] for r in rows)
    assert all(r["train_rows"] == 160 for r in rows)


def test_provenance_names_the_scopes(coverage):
    args = coverage.argparse.Namespace(probe_rows="all", probe_cap=3_000)
    proxy = coverage.provenance(args, "diagnostic_proxy")
    assert proxy["prior_probe_rows"] == "train and eval rows" and proxy["probe_cap"] == 3_000
    assert "generation order" in proxy["not_the_training_filter"]
    assert proxy["versions"]["tabicl"] and proxy["versions"]["scikit-learn"]
    actual = coverage.provenance(args, "actual_filter")
    assert "no cap" in actual["decision"]
