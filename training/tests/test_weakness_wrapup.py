"""The wrap-up's report (`training/scripts/weakness_wrapup/wrapup_report.py`): which run each
dataset of an arm comes from, and the checks on the composed splits, on made-up runs."""

from __future__ import annotations

import pandas as pd
import pytest
from train_helpers import load_script


def _report():
    return load_script("scripts/weakness_wrapup/wrapup_report.py", "wrapup_report")


# (name, training rows, problem type, text columns)
DATASETS = [
    ("reg_small_text", 30_000, "regression", 3),
    ("reg_mid", 62_000, "regression", 0),
    ("reg_big_text", 1_000_000, "regression", 4),
    ("cls_mid_text", 166_000, "binary", 5),
    ("cls_big", 400_000, "binary", 0),
    ("cls_big_text", 800_000, "multiclass", 2),
    ("cls_small", 5_000, "binary", 0),
]


def _tasks() -> pd.DataFrame:
    rows = []
    for name, n, problem, text in DATASETS:
        for s in range(2):
            rows.append(
                {"dataset": name, "fold": s, "max_train_rows": n, "problem_type": problem,
                 "num_text_cols": text or None, "task_type": "random",
                 "has_datetime": name == "cls_big", "num_high_cardinality_cats": None}
            )  # fmt: skip
    return pd.DataFrame(rows)


def _run(names, error=1.0, folds=(0, 1)) -> pd.DataFrame:
    problem = {n: p for n, _, p, _ in DATASETS}
    return pd.DataFrame(
        [
            {"dataset": d, "fold": f, "metric_error": error, "problem_type": problem[d],
             "time_train_s": 1.0, "time_infer_s": 2.0, "imputed": False}
            for d in names
            for f in folds
        ]
    )  # fmt: skip


def test_each_arm_takes_each_dataset_from_the_run_of_its_setting():
    m = _report()
    table = m.datasets_table(_tasks())
    assert table.loc["reg_mid", "capped"] and not table.loc["reg_small_text", "capped"]
    assert table.loc["cls_big", "capped"] and not table.loc["cls_mid_text", "capped"]
    want = {
        # dataset: (per_member, tfidf, combined)
        "reg_small_text": ("control", "tfidf", "tfidf"),
        "reg_mid": ("member_50k", "control", "member_50k"),
        "reg_big_text": ("member_50k", "tfidf", "combined"),
        "cls_mid_text": ("control", "tfidf", "tfidf"),
        "cls_big": ("member_200k", "control", "member_200k"),
        "cls_big_text": ("member_200k", "tfidf", "combined"),
        "cls_small": ("control", "control", "control"),
    }
    for d, sources in want.items():
        got = tuple(m.arm_source(arm, table.loc[d]) for arm in ("per_member", "tfidf", "combined"))
        assert got == sources, d
    assert m.arm_source("large_stage3", table.loc["reg_mid"]) == "control"  # under 100,000 rows
    assert m.arm_source("large_stage3", table.loc["cls_big"]) == "stage3"


def test_compose_takes_the_sources_rows_and_stops_on_a_missing_split():
    m = _report()
    table = m.datasets_table(_tasks())
    names = [d for d, *_ in DATASETS]
    control = _run(names, error=1.0)
    sources = {
        "control": control,
        "member_50k": _run(["reg_mid", "reg_big_text"], error=0.9),
        "member_200k": _run(["cls_big", "cls_big_text"], error=0.95),
        "tfidf": _run(["reg_small_text", "reg_big_text", "cls_mid_text", "cls_big_text"], 0.8),
        "combined": _run(["reg_big_text", "cls_big_text"], error=0.7),
    }
    frame = m.compose("combined", control, sources, table)
    errors = frame.groupby("dataset")["metric_error"].first()
    assert errors.to_dict() == {
        "reg_small_text": 0.8, "reg_mid": 0.9, "reg_big_text": 0.7, "cls_mid_text": 0.8,
        "cls_big": 0.95, "cls_big_text": 0.7, "cls_small": 1.0,
    }  # fmt: skip
    assert len(frame) == len(control)
    # a source without every control split of a dataset it is picked for stops the report
    sources["combined"] = _run(["reg_big_text", "cls_big_text"], error=0.7, folds=(0,))
    with pytest.raises(ValueError, match="splits"):
        m.compose("combined", control, sources, table)


def test_column_kind_groups_leave_out_text_tables():
    m = _report()
    table = m.datasets_table(_tasks())
    groups = m.size_groups(table, set(table.index))
    assert groups["neither, under 100K"] == ["cls_small", "reg_mid"]
    assert "cls_big" not in groups["neither, 100K+"]  # it has a datetime column
    assert all(not table.loc[d, "text"] for ds in groups.values() for d in ds)
