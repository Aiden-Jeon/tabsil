"""Two independent experiments on the existing eight preprocessing members.

mirror8 reflects only numerical feature outputs, after the existing preprocessing;
codes, one-hots, category counts and row identifiers keep their original values.
For each original column its participating members have balanced signs. The masks
depend only on member seeds, feature subsets and column indices, never labels or
query rows. The cached and joint paths apply the same masks.

trim8 changes only regression point aggregation: drop the two smallest and two
largest of eight member means, separately for each query. It does not claim to
produce a predictive distribution. Neither experiment trains model parameters.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from tabsil.inference.ensemble import EnsembleClassifier, EnsembleRegressor

VERSION = "rank1-inference-v1"
ARMS = ("control", "mirror8", "trim8")


class _Mirror:
    def _fit_members(self, X, members):
        if len(members) != 8:
            raise ValueError("mirror8 requires exactly eight members")
        super()._fit_members(X, members)
        self.feature_signs_ = [np.ones(x.shape[1]) for x in self.X_trains_]
        # Locate each numerical column after subset selection, one-hot expansion
        # and the member's column permutation. Extra columns remain +1.
        locations = {}
        for i, (prep, cols) in enumerate(
            zip(self.preprocessors_, self.feature_subsets_, strict=True)
        ):
            original = np.arange(np.shape(X)[1]) if cols is None else cols
            kept = [j for j in range(len(original)) if j not in prep.one_hot_sizes]
            for position, local in enumerate(kept):
                if local not in prep.cat_ix:
                    output = int(np.flatnonzero(prep.order == position)[0])
                    locations.setdefault(int(original[local]), []).append((i, output))
        # A separate RNG avoids changing the default members, column subsets,
        # identifier values or class permutations.
        rng = np.random.default_rng([m.seed for m in members] + [20261201])
        for column in sorted(locations):
            places = locations[column]
            for k in rng.permutation(len(places))[: len(places) // 2]:
                i, output = places[k]
                self.feature_signs_[i][output] = -1
        for x, signs in zip(self.X_trains_, self.feature_signs_, strict=True):
            x *= signs

    def _test_inputs(self, X):
        inputs = super()._test_inputs(X)

        def reflected(i):
            x = inputs(i)
            x *= self.feature_signs_[i]
            return x

        return reflected


class MirrorClassifier(_Mirror, EnsembleClassifier):
    """Balanced numerical feature signs, otherwise the control classifier."""


class MirrorRegressor(_Mirror, EnsembleRegressor):
    """Balanced numerical feature signs, otherwise the control regressor."""


def trimmed_mean(means: torch.Tensor) -> torch.Tensor:
    """Middle four of exactly eight member point predictions (members, queries)."""
    if means.ndim != 2 or means.shape[0] != 8 or not torch.isfinite(means).all():
        raise ValueError("trim8 needs eight finite member predictions per query")
    return means.sort(dim=0).values[2:-2].mean(dim=0)


class TrimmedRegressor(EnsembleRegressor):
    """Point-only trimmed member mean in original target units."""

    def fit(self, X, y):
        if self.n_estimators != 8:
            raise ValueError("trim8 requires exactly eight members")
        return super().fit(X, y)

    def predict(self, X):
        with contextlib.closing(self._member_probs(X)) as members:
            means = torch.stack([self._member_mean(i, p) for i, p in members])
        return trimmed_mean(means).cpu().numpy() * self.y_std_ + self.y_mean_

    def predict_distribution(self, X):
        raise NotImplementedError("trim8 defines point predictions only")

    def predict_full(self, X):
        raise NotImplementedError("trim8 defines point predictions only")


def estimator_classes(arm: str):
    if arm == "control":
        return EnsembleClassifier, EnsembleRegressor
    if arm == "mirror8":
        return MirrorClassifier, MirrorRegressor
    if arm == "trim8":
        return EnsembleClassifier, TrimmedRegressor
    raise ValueError(f"unknown rank1 inference arm: {arm}")
