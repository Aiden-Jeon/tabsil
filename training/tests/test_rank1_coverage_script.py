"""`scripts/rank1_training/prior_coverage.py`: the rows its diagnostic probe sees, the contract
of its post-hoc trivial-predicate share on generator deliveries, and the provenance it writes.

The delivery tests use hand-made four-row tables passed through the real `generator.filtered`,
with a stand-in probe: no SCM, no tree fit."""

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from train_helpers import load_script, tabsil_smoke

from tabsil_train.priors.graph_scm.generator import filtered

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


def test_the_diagnostic_rows_follow_the_options(coverage):
    rows = coverage.prior_tables(("graph_scm_hicard_missing", "regression", 2, 3, 2, "train", 0))
    assert len(rows) == 2 and all(0.0 <= r["probe_ratio"] for r in rows)
    assert all(r["train_rows"] == 160 for r in rows)


# --- the post-hoc trivial-predicate share on deliveries ------------------------------------


@dataclass
class _Probe:
    remove_trivial_datasets: bool = False
    filter_unpredictable_datasets: bool = True


class _Stream:
    """A generator stand-in for `filtered`: tables by tag; the stand-in probe calls a "trivial"
    table trivial and an "unpredictable" one unpredictable. `trivial_check` turns the trivial
    check on in the generator's own filter, as `reject_trivial_prob` 1 (H1) does."""

    filter_unpredictable = True
    filters = True

    def __init__(self, tags, *, trivial_check=False, attempts=4):
        self.tags, self.trivial_check, self.attempts = iter(tags), trivial_check, attempts
        self._config = _Probe()
        self.made, self.rejected = [], []

    def probe_config(self):
        return _Probe(remove_trivial_datasets=self.trivial_check)

    def _make(self):
        tag = next(self.tags)
        self.made.append(tag)
        code = {"ordinary": 0.0, "trivial": 1.0, "unpredictable": 2.0, "invalid": 3.0}[tag]
        y = torch.full((4,), -100.0) if tag == "invalid" else torch.tensor([0.0, 1.0, 0.0, 1.0])
        return torch.full((4, 1), code), y

    def _should_filter(self, x, y, config, *, is_classif):
        tag = int(x[0, 0])
        trivial = config.remove_trivial_datasets and tag == 1
        unpredictable = config.filter_unpredictable_datasets and tag == 2
        if config.filter_unpredictable_datasets and (trivial or unpredictable):
            self.rejected.append("trivial" if trivial else "unpredictable")  # inside `filtered`
        return trivial or unpredictable

    def _dataset(self, n_rows, n_features, hp):
        return filtered(self._make, self, regression=False, attempts=self.attempts)


def _deliveries(coverage, monkeypatch, stream, n, classes=2):
    prior = SimpleNamespace(
        pipeline=SimpleNamespace(
            generator=stream, hyperparameters=lambda rng, n_train, n_f: {"num_classes": classes}
        ),
        rng=None,
        sample_shape=lambda: (2, 1, 2),
    )
    config = SimpleNamespace(make_prior=lambda *a: prior)
    monkeypatch.setattr(coverage, "stage_config", lambda stage, prior_type: config)
    rows = coverage.delivered_trivial_predicate_tables(("fixture", "classification", 2, 0, n))
    return rows, coverage.summarize_delivered(pd.DataFrame(rows))


def test_the_bounded_fallback_can_deliver_a_trivial_table(coverage, monkeypatch):
    # H1's filter rejects the first two trivial tables, then accepts the next one unprobed: on
    # H1's deliveries the predicate is not false by construction
    stream = _Stream(["trivial"] * 3, trivial_check=True, attempts=2)
    rows, summary = _deliveries(coverage, monkeypatch, stream, 1)
    assert stream.made == ["trivial"] * 3 and stream.rejected == ["trivial", "trivial"]
    assert rows[0]["trivial_predicate"] is True
    assert summary["trivial_predicate_share"] == 1.0 and summary["predicate_evaluable"] == 1


def test_the_share_counts_deliveries_not_the_generators_attempts(coverage, monkeypatch):
    # the control prior: one unpredictable table is drawn again inside `filtered`, unseen here
    stream = _Stream(["unpredictable", "trivial", "ordinary"])
    rows, summary = _deliveries(coverage, monkeypatch, stream, 2)
    assert len(stream.made) == 3 and len(rows) == 2
    assert summary["deliveries"] == 2 and summary["trivial_predicate_true"] == 1
    assert summary["trivial_predicate_share"] == 0.5
    assert not any("attempt" in key for key in summary)
    # The same stream under H1's filter spends its attempts differently: two rejections, one of
    # them trivial, in three attempts. The delivered share above is not that rate
    h1 = _Stream(["unpredictable", "trivial", "ordinary"], trivial_check=True)
    h1._dataset(4, 1, {})
    assert h1.rejected == ["unpredictable", "trivial"] and len(h1.made) == 3
    assert h1.rejected.count("trivial") / len(h1.made) != summary["trivial_predicate_share"]


def test_invalid_deliveries_take_a_slot_and_leave_the_denominator(coverage, monkeypatch):
    rows, summary = _deliveries(coverage, monkeypatch, _Stream(["invalid", "trivial"]), 2)
    assert [r["invalid_delivery"] for r in rows] == [True, False]
    assert rows[0]["trivial_predicate"] is None
    assert (summary["deliveries"], summary["invalid_deliveries"]) == (2, 1)
    assert summary["predicate_evaluable"] == 1 and summary["trivial_predicate_share"] == 1.0
    assert summary["requested_binary"]["predicate_evaluable"] == 1


def test_no_evaluable_delivery_gives_a_null_share(coverage, monkeypatch):
    rows, summary = _deliveries(coverage, monkeypatch, _Stream(["invalid"]), 1)
    assert summary["predicate_evaluable"] == 0 and summary["trivial_predicate_share"] is None
    assert '"trivial_predicate_share": null' in json.dumps(summary, allow_nan=False)


def test_requested_classes_name_the_request(coverage, monkeypatch):
    rows, summary = _deliveries(coverage, monkeypatch, _Stream(["ordinary"]), 1, classes=5)
    assert rows[0]["requested_classes"] == 5  # what was asked of the generator
    assert summary["requested_multiclass"]["predicate_evaluable"] == 1
    assert summary["requested_binary"] == {
        "predicate_evaluable": 0,
        "trivial_predicate_true": 0,
        "trivial_predicate_share": None,
    }


def test_provenance_names_the_scopes(coverage):
    args = coverage.argparse.Namespace(probe_rows="all", probe_cap=3_000)
    proxy = coverage.provenance(args, "diagnostic_proxy")
    assert proxy["prior_probe_rows"] == "train and eval rows" and proxy["probe_cap"] == 3_000
    assert "generation order" in proxy["not_the_training_filter"]
    # what is installed and what this process imported, apart
    metadata = proxy["distribution_metadata"]
    assert metadata["tabicl"] and metadata["scikit-learn"]
    assert proxy["imported_modules_main_process"]["sklearn"]["__file__"]
    delivered = coverage.provenance(args, "delivered_trivial_predicate")
    assert "post-hoc" in delivered["quantity"] and "no cap" in delivered["predicate"]
    assert "Not a removal" in delivered["not_observed"]
