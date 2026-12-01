"""Offline audit: exact Causilo split pairs, rounded public means, explicit coverage.

No all-splits Elo/rank is inferred from dataset means. Lite insertion uses interval
win counts (not Elo): in a complete, balanced Bradley-Terry tournament total points
and fitted strength have the same ordering. Every incumbent receives the points
from its new match against the candidate. Display-rounding ambiguity is retained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .acquire import digest

GROUPS = {
    "all": ("binary", "multiclass", "regression"),
    "classification": ("binary", "multiclass"),
    "binary": ("binary",),
    "multiclass": ("multiclass",),
    "regression": ("regression",),
}
METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}
FLOOR = 1e-6


def booleans(values):
    mapping = {"true": True, "false": False}
    out = values.astype(str).str.lower().map(mapping)
    if out.isna().any():
        raise ValueError("imputed must be explicit True/False; blanks are not observations")
    return out.astype(bool)


def validate_scores(frame, datasets):
    frame = frame.copy()
    required = {"dataset", "fold", "problem_type", "metric", "metric_error", "imputed"}
    if required - set(frame):
        raise ValueError(f"missing score fields: {sorted(required - set(frame))}")
    if datasets.dataset.duplicated().any() or not (datasets.splits > 0).all():
        raise ValueError("invalid dataset metadata")
    if not (frame.fold == np.floor(frame.fold)).all():
        raise ValueError("split identifiers must be integers")
    frame["imputed"] = booleans(frame.imputed)
    if frame.duplicated(["dataset", "fold"]).any():
        raise ValueError("duplicate dataset/split")
    expected = {(r.dataset, f) for r in datasets.itertuples() for f in range(int(r.splits))}
    actual = set(zip(frame.dataset, frame.fold, strict=True))
    if actual != expected:
        raise ValueError(
            f"split grid mismatch: missing={len(expected - actual)}, extra={len(actual - expected)}"
        )
    if not np.isfinite(frame.metric_error).all() or (frame.metric_error < 0).any():
        raise ValueError("scores must be finite, nonnegative errors")
    metadata = datasets.set_index("dataset")
    for r in frame.itertuples():
        if r.problem_type != metadata.loc[r.dataset, "problem_type"]:
            raise ValueError("problem type mismatch")
        if r.metric != METRICS.get(r.problem_type) or r.metric != metadata.loc[r.dataset, "metric"]:
            raise ValueError("metric mismatch")
    return frame.sort_values(["dataset", "fold"]).reset_index(drop=True)


def paired_summary(candidate, reference):
    keys = ["dataset", "fold", "problem_type", "metric"]
    pairs = candidate.merge(
        reference, on=keys, suffixes=("_candidate", "_reference"), validate="one_to_one"
    )
    if len(pairs) != len(candidate) or len(pairs) != len(reference):
        raise ValueError("paired grids differ")
    per = pairs.groupby(["dataset", "problem_type"], as_index=False).agg(
        candidate=("metric_error_candidate", "mean"),
        reference=("metric_error_reference", "mean"),
        splits=("fold", "size"),
        candidate_imputed=("imputed_candidate", "sum"),
        reference_imputed=("imputed_reference", "sum"),
    )
    per["ratio"] = per.candidate.clip(lower=FLOOR) / per.reference.clip(lower=FLOOR)
    per["floored"] = (per.candidate < FLOOR) | (per.reference < FLOOR)
    result = {}
    for name, kinds in GROUPS.items():
        rows = per[per.problem_type.isin(kinds)]
        splits = pairs[pairs.problem_type.isin(kinds)]
        observed = splits[~(splits.imputed_candidate | splits.imputed_reference)]
        observed_means = observed.groupby("dataset")[
            [
                "metric_error_candidate",
                "metric_error_reference",
            ]
        ].mean()
        observed_ratios = observed_means.metric_error_candidate.clip(
            lower=FLOOR
        ) / observed_means.metric_error_reference.clip(lower=FLOOR)
        delta = splits.metric_error_candidate - splits.metric_error_reference
        log_r = np.log(rows.ratio.to_numpy())
        ci = [None, None]
        if len(log_r):
            rng = np.random.default_rng(20261201)
            boot = np.exp(log_r[rng.integers(len(log_r), size=(10000, len(log_r)))].mean(axis=1))
            ci = np.quantile(boot, [0.025, 0.975]).tolist()
        result[name] = {
            "datasets": len(rows),
            "splits": len(splits),
            "split_wins": int((delta < 0).sum()),
            "split_ties": int((delta == 0).sum()),
            "split_losses": int((delta > 0).sum()),
            "dataset_mean_wins": int((rows.candidate < rows.reference).sum()),
            "dataset_mean_losses": int((rows.candidate > rows.reference).sum()),
            "G_candidate_over_reference": float(np.exp(log_r.mean())) if len(log_r) else None,
            "dataset_bootstrap_95": ci,
            "floored_datasets": rows.loc[rows.floored, "dataset"].tolist(),
            "candidate_imputed": int(splits.imputed_candidate.sum()),
            "reference_imputed": int(splits.imputed_reference.sum()),
            "observed_only_splits": len(observed),
            "observed_only_datasets": len(observed_means),
            "observed_only_G": (
                float(np.exp(np.log(observed_ratios).mean())) if len(observed_ratios) else None
            ),
            "observed_only_wins": int(
                (observed.metric_error_candidate < observed.metric_error_reference).sum()
            ),
        }
    return result, per


def rounding_interval(values):
    """Conservative bounds for the explorer's six-significant-digit error display."""
    values = np.asarray(values, dtype=float)
    half_unit = np.zeros_like(values)
    positive = np.isfinite(values) & (values > 0)
    half_unit[positive] = 0.5 * 10.0 ** (np.floor(np.log10(values[positive])) - 5)
    return np.maximum(0, values - half_unit), values + half_unit


def win_bounds(lower, upper):
    # Rows are methods, columns datasets. Entries are point totals over datasets.
    wins = (upper[:, None, :] < lower[None, :, :]).astype(float)
    possible = (lower[:, None, :] <= upper[None, :, :]).astype(float)
    exact_tie = (
        (lower[:, None, :] == upper[:, None, :])
        & (lower[None, :, :] == upper[None, :, :])
        & (lower[:, None, :] == lower[None, :, :])
    )
    wins[exact_tie] = possible[exact_tie] = 0.5
    low, high = wins.sum(axis=(1, 2)), possible.sum(axis=(1, 2))
    # A method does not play itself, even if its own interval has width.
    diagonal = np.arange(len(lower))
    low -= wins[diagonal, diagonal].sum(axis=1)
    high -= possible[diagonal, diagonal].sum(axis=1)
    return low, high


def insertion_rank(lower, upper, candidate):
    low = np.vstack([lower, candidate])
    high = np.vstack([upper, candidate])
    minimum, maximum = win_bounds(low, high)
    return {
        "rank_min": 1 + int((minimum[:-1] > maximum[-1]).sum()),
        "rank_max_including_ties": 1 + int((maximum[:-1] >= minimum[-1]).sum()),
        "points_min": float(minimum[-1]),
        "points_max": float(maximum[-1]),
        "methods_including_candidate": len(low),
    }


def public_comparison(candidate, public, datasets, board):
    means = candidate.groupby("dataset").metric_error.mean().reindex(datasets.dataset)
    errors = public.pivot(index="method", columns="dataset", values="metric_error").reindex(
        index=board.method,
        columns=datasets.dataset,
    )
    lower, upper = rounding_interval(errors)
    rows = []
    for i, method in enumerate(errors.index):
        for group, kinds in GROUPS.items():
            selected = datasets.problem_type.isin(kinds).to_numpy()
            observed = selected & np.isfinite(lower[i])
            own = means.to_numpy()
            rows.append(
                {
                    "method": method,
                    "group": group,
                    "datasets": int(selected.sum()),
                    "public_observed_means": int(observed.sum()),
                    "public_missing_means": int((selected & ~observed).sum()),
                    "published_imputed_pct": float(board.iloc[i]["Imputed (%) [⬇️]"]),
                    "floored_means": int(
                        (observed & ((own < FLOOR) | (errors.iloc[i].to_numpy() < FLOOR))).sum()
                    ),
                    "candidate_wins_certain": int((observed & (own < lower[i])).sum()),
                    "candidate_losses_certain": int((observed & (own > upper[i])).sum()),
                    "rounding_overlap_or_tie": int(
                        (observed & (own >= lower[i]) & (own <= upper[i])).sum()
                    ),
                    "G_on_observed_means": float(
                        np.exp(
                            np.log(
                                np.maximum(own[observed], FLOOR)
                                / np.maximum(errors.iloc[i].to_numpy()[observed], FLOOR),
                            ).mean()
                        )
                    )
                    if observed.any()
                    else None,
                }
            )
    return pd.DataFrame(rows), errors, lower, upper, means.to_numpy()


def audit(evidence, output):
    manifest = json.loads((evidence / "manifest.json").read_text())
    for file, sha in manifest["files"].items():
        if digest(evidence / file) != sha:
            raise ValueError(f"evidence hash mismatch: {file}")
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_revision": manifest["space_revision"],
        "suites": {},
        "all_splits_public_insertion_rank": None,
        "limitation": "No full public per-split pool: mean-error comparisons are descriptive; "
        "they cannot reconstruct all-splits Elo or rank. No official v1.2 submission.",
    }
    for split in ("all", "lite"):
        datasets = pd.read_csv(evidence / f"datasets_{split}.csv")
        if len(datasets) != 51 or datasets.splits.sum() != (816 if split == "all" else 51):
            raise ValueError("unexpected benchmark scope")
        candidate = validate_scores(
            pd.read_csv(evidence / f"v12_{split}.csv", float_precision="round_trip"),
            datasets,
        )
        tasks = pd.read_csv(evidence / f"tasks_{split}.csv")
        if set(zip(tasks.dataset, tasks.split, strict=True)) != set(
            zip(candidate.dataset, candidate.fold, strict=True)
        ):
            raise ValueError("task status grid differs from scores")
        if tasks.duplicated(["dataset", "split"]).any():
            raise ValueError("duplicate task status")
        status = candidate.merge(tasks, left_on=["dataset", "fold"], right_on=["dataset", "split"])
        if (status.skip_reason.notna() & ~status.imputed).any():
            raise ValueError("skipped/failed task reported as observed")
        reference = pd.read_csv(evidence / "causilo15.csv", float_precision="round_trip")
        if split == "lite":
            reference = reference[reference.fold == 0]
        reference = validate_scores(reference, datasets)
        exact, per = paired_summary(candidate, reference)
        per.to_csv(output / f"paired_{split}.csv", index=False)
        public = pd.read_csv(evidence / f"public_{split}.csv", float_precision="round_trip")
        board = pd.read_csv(evidence / f"leaderboard_{split}.csv", float_precision="round_trip")
        pool, errors, lower, upper, own = public_comparison(candidate, public, datasets, board)
        pool.to_csv(output / f"pool_{split}.csv", index=False)
        # Check that the hosted raw Causilo entry corresponds to these displayed means.
        cmean = (
            reference.groupby("dataset").metric_error.mean().reindex(datasets.dataset).to_numpy()
        )
        ci = errors.index.get_loc("Causilo 1.5 (default)")
        if not ((cmean >= lower[ci]) & (cmean <= upper[ci])).all():
            raise ValueError("raw Causilo scores do not reproduce the pinned public display")
        result = {
            "v12_vs_causilo15_exact": exact,
            "public_methods": len(board),
            "public_display_missing_cells": int(errors.isna().sum().sum()),
            "public_partial_coverage_caveat": "An explorer mean is not proof that all of a "
            "method's splits ran; inspect published imputed %. "
            "No missing all-splits mean is silently RF-filled.",
            "candidate_failed": int((tasks.skip_reason == "failed").sum()),
            "candidate_other_skip_reasons": tasks.skip_reason.dropna().value_counts().to_dict(),
            "public_comparison_unit": "dataset mean" if split == "all" else "split 0",
        }
        if split == "lite":
            # Missing explorer cells are RF stand-ins only on Lite's one split.
            rf = errors.index.get_loc("RandomForest (default)")
            if not np.isfinite(lower[rf]).all():
                raise ValueError("RF stand-in missing")
            absent = ~np.isfinite(lower)
            result["lite_rf_stand_in_cells"] = int(absent.sum())
            lower = np.where(absent, lower[rf], lower)
            upper = np.where(absent, upper[rf], upper)
            lower[ci] = upper[ci] = cmean  # use the exact raw reference where available
            baseline_low, baseline_high = win_bounds(lower, upper)
            for i in range(len(board)):
                others = np.arange(len(board)) != i
                rank_low = 1 + int((baseline_low[others] > baseline_high[i]).sum())
                rank_high = 1 + int((baseline_high[others] >= baseline_low[i]).sum())
                if not rank_low <= int(board.iloc[i]["#"]) + 1 <= rank_high:
                    raise ValueError("public Lite ranks disagree with reconstructed point bounds")
            result["published_ranks_within_reconstructed_bounds"] = len(board)
            # Same 113 opponents, excluding Causilo itself. Candidate/reference
            # point bounds are useful for judging how broad a change must be.
            same = np.arange(len(errors)) != ci
            own_wins = ((own < lower[same]).sum(), (own <= upper[same]).sum())
            ref_wins = ((cmean < lower[same]).sum(), (cmean <= upper[same]).sum())
            result["same_opponent_point_bounds"] = {
                "opponents": int(same.sum()),
                "v12": [int(x) for x in own_wins],
                "causilo15": [int(x) for x in ref_wins],
                "caveat": "Conservative bounds: overlaps/ties count as 0..1 here.",
            }
            result["insertion_rank_with_display_bounds"] = insertion_rank(lower, upper, own)
            oracle = own.copy()
            oracle[
                datasets.problem_type.to_numpy() == "regression"
            ] = -1  # wins every regression match
            result["regression_only_oracle_insertion"] = insertion_rank(lower, upper, oracle)
            result["oracle_caveat"] = (
                "Structural ceiling on Lite only, not a predicted gain or selection rule."
            )
        summary["suites"][split] = result
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence, args.out_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
