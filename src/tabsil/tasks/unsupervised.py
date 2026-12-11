"""Unsupervised TabSil: outlier scores, per-column conditional distributions, row log densities and
imputation.

The default outlier score (`TabSilUnsupervised.outlier_score`, since tabsil 0.2.5) is a kNN
distance in TabSil's own row representation, after ZEN (Bershtman and Cohen, "Adapting prior-data
fitted networks for tabular anomaly detection", arXiv 2610.06693, §2.2 and App. D.1), which does it
with a frozen TabPFN (`embedding_scores`):

- one `TabSilClassifier` member is fitted on the fit rows with fixed arbitrary labels (a random 0/1
  vector); a row's representation is its output after each of the last four row-ICL layers, read
  in the query role (`ColumnRowTransformer.test_representations`). The fit rows are embedded
  leave-one-fold-out (2 folds, each fold against the other), the scored rows against all fit rows
- in one layer a row scores its mean Euclidean distance to its `neighbours` (50) nearest fit rows,
  standardized by the fit rows' own leave-one-out scores; a view scores the mean over the layers
- six views: five of random halves of the columns and one of every column (a member reads at
  most `max_features_per_member` columns, 768 by the recipe, so on wider tables this view reads a
  random 768 of them, the same in its three fits). Every context also holds min(n, 500)
  synthetic rows, uniform in the fit rows' per-column range widened by 10% (ZEN draws them on
  [-1, 1] after its scaling), never scored and never neighbours. Each fit row's
  distances are divided by its weight exp(-`cleaning` a_i), a_i its own leave-one-out distance
  standardized over the fit rows and averaged over the 24 (view, layer) pairs: a fit row far from
  its own neighbours, as a hidden anomaly is, makes a scored row near it look less normal. The
  score is the mean over the five halves plus the full view's. `form="plain"` is one view of every
  column, without synthetic rows or weights
- a view's arbitrary labels, folds and synthetic rows come from one random stream seeded by
  `random_state` and the view's column count, so the five halves share them (as measured); on a
  table of 2 columns the six views are the same view

Measured with the 1.5 weights (tabsil-research, `studies/v1-5/2026-12-outlier-embedding`, runs
`2026-12-outlier-embedding-r12-8x` and `-r3-holdout`): on the 12 ADBench tables of
`tabsil_train.benchmarks.unsupervised.adbench`, contaminated contexts, mean AUROC 0.769 against
0.665 for the chain-rule density below and 0.722 for IsolationForest. On 6 ADBench tables outside
the 12 it is 0.815 against 0.759 (IsolationForest 0.783): lower on letter only, by 0.048. Those 6
alone do not resolve the difference (+0.056, 95% interval -0.026 to +0.138), and three of them
share a source with three of the 12; paired over the 18 tables the gain over the density is
+0.088 (+0.020 to +0.157). It takes
55 s of GPU time for the 12 tables x 3 splits, against 2,531 s for the density: 18 fits of one
member per table, whatever its width. On CAFE's anomaly task (874 series of 12 to 948 columns, clean
contexts) it is not above a kNN on the same window features (62.07 against 63.32 for CAFE's own
head; 109 s on 8 H100 for all 874 series). `outlier_score(method="density")` is the earlier
default below.

Limits of the embedding score: it reads every column as a number, with one member, so
`categorical_features` and `n_estimators` do not apply to it, and a category value never seen in
the fit rows counts only by its distance as a number (on a table of 60 fit rows it can rank in
the middle where the density ranks it first; with the v1.2 weights). Every call fits its 18
members again (nothing is kept between calls), so score many rows in one call. It holds one
view's representation of the fit rows (4 layers x `icl_dim` float32 per row) and the k nearest
fit rows per (view, layer), and computes distances in blocks; it was measured on ADBench, with at
most 7,000 fit rows. Above 200,000 fit rows the classifier's default for large tables gives the
scored rows' context a 50,000-row subset while the folds below 400,000 read every row (not
measured; `max_context_rows=None` turns the default off).

The part everything else stands on is the conditional distribution of one column given other
columns (`TabSilUnsupervised.conditional`), computed by the regular TabSil inference classes with
the column as the target and the other columns as features:

- numeric column: `TabSilRegressor.predict_distribution` (bucket probabilities on the shared
  borders, in the column's original units); the density at a value is the probability of its
  bucket divided by the bucket width (`NumericConditional`)
- categorical column: `TabSilClassifier.predict_proba` (`CategoricalConditional`)

A row's log density is the chain rule over a column order, log p(x) = Σ_i log p(x_{π_i} | x_{π_<i}),
averaged over several random orders as the log of the arithmetic mean of the densities
(log-sum-exp). `outlier_score(method="density")` is the negative log density (higher = more
anomalous); it was the default score until tabsil 0.2.4.

    from tabsil import TabSilUnsupervised

    model = TabSilUnsupervised().fit(x_train)  # the default Hub weights (`tabsil.recipe`)
    scores = model.outlier_score(x_test)       # (n,), higher = more anomalous (kNN, above)
    log_p = model.log_density(x_test)          # (n,), the chain-rule density
    dens = model.outlier_score(x_test, method="density")  # = -log_p
    filled = model.impute(x_test)              # NaN filled (see "Imputation" below)

Synthetic data can later be built on the same part (`conditional`, sampled column by column along
an order); it is not implemented here.

The method follows the official TabPFN extension (`TabPFNUnsupervisedModel.outliers` of
PriorLabs/tabpfn-extensions a049fd7, `src/tabpfn_extensions/unsupervised/unsupervised.py`,
Apache-2.0): random column orders (10 by default), the chain rule per order, a standard normal noise
column as the only feature of the first column in an order, the log-sum-exp mean over orders, and
the categorical rule of `infer_categorical_features` (at most 40 distinct values and more than 10
rows per value on average). Where this module differs:

- category values: the official casts a categorical column to `int` to get class indices, which
  merges the values of a min-max scaled column into 0 and 1; here the distinct context values are
  the classes (exact match). A value not in the context, a class index the official sends to a
  fixed probability of 0.1, gets `PROBABILITY_FLOOR` here
- density lookup: the official takes the bar distribution NLL of its regressor; here the bucket of
  a value is found on the borders of `predict_distribution` (a value outside the borders gets
  `PROBABILITY_FLOOR` over the outermost bucket width)
- one evaluation per (column, conditioning set): a conditional density does not depend on the
  order of the conditioning columns, so orders sharing a prefix set reuse it, and the
  conditioning columns enter in index order. The first and the last position of all orders have
  only one pair per column (the marginal, and the column given all others), so with d columns at
  most 2d of those evaluations are left instead of 2 x `n_permutations` (on the 12 ADBench tables
  x 3 seeds: 4,765 evaluations instead of 5,070)
- the column orders come from `random_state` (numpy) rather than Python's global `random`, and are
  all orders when there are no more than `n_permutations` of them
- categorical conditioning columns are passed to the inference classes as categorical
  (`categorical_features_indices`, one-hot encoded by TabSil's preprocessing); TabPFN infers them
- missing values: a missing target value is integrated out (contributes 0 to the log density) and
  context rows missing the target are left out of that column's context; missing conditioning
  values go to the model as NaN. (The official drops context rows missing the target too.)

Imputation (`impute`, `missing_conditionals`): each column with a missing value is one
`conditional` of that column for the rows missing it, given all other columns; the row's other
missing cells go to the model as missing (NaN; TabSil's prior trains with MCAR missing features),
so a cell is predicted from the observed cells of its row, and the context is the fit rows that
observe the column. A numeric cell gets the predictive mean (`TabSilRegressor.predict`, the
default) or median, a categorical cell its most probable class; `n_samples` draws from the same
distributions instead (multiple imputation). Fit on the table to impute (transductive) or on
other rows. This is the way of the official `simple_impute` (`unsupervised/simple_impute.py` at the
same commit, default `use_imputed=False`). Where it differs from the official
`TabPFNUnsupervisedModel.impute`:

- conditioning: for a column, the official first fills the other missing columns of the rows
  missing it, column by column along `n_permutations` (10) random orders (each given all other
  columns, earlier fills used as observed), then predicts the column from the filled rows and
  averages the distributions over the orders: about `n_permutations` x columns x missing columns
  fits. Here one evaluation per column with a missing value, nothing filled is fed back, and the
  result does not depend on a column order
- numeric value: the official draws at temperature t = 1e-9 from the averaged bar distribution,
  i.e. a uniform value within the most probable bucket; here the mean or the median, clipped to
  the column's range in the fit rows
- categorical value: the official draws a class from the averaged probabilities (t does not
  apply) and writes the class index, which is the value only for classes coded 0..C-1; here the
  most probable class, written as the class value. A categorical column predicted by the
  regressor (more classes than the classifier takes) gets the class with the most probability
  when each bucket's probability goes to the class nearest its midpoint
  (`NumericConditional.class_mode`)
- multiple imputation: the official gives one draw per call (t > 0); here `n_samples` draws per
  cell from one evaluation per column, independent across the missing cells of a row (their
  joint dependence is not modeled)
- a column without an observed value in the fit rows raises a ValueError here; the official fits
  on its fabricated zero labels in that case

Cost: every (column, conditioning set) is one fit and one prediction of the test rows with the
whole context, so up to `n_permutations` x columns predictions of `n_estimators` members each
(about 0.75 s per evaluation with 8 members for 6,400 rows on an H100). `n_estimators` (fewer
members) is the main lever; the inference package is used as is.

Small contexts (`outlier_score(X, method="density", context_rows=...)`, an option of the density
score): the score is the negative mean, over `n_contexts` (32) random subsets of `context_rows`
fit rows, of the row's log density with that subset as the context, one random column order and
`context_estimators` (2) members per subset (`context_log_densities`). The fit rows of an
unsupervised table hold its anomalies; in a small subset a group of similar anomalies is rarely
dense enough to look normal, so it scores as anomalous, where the whole context gives it a high
density. The sizes were chosen on the 12 ADBench tables that are also its evaluation
(`tabsil_train.benchmarks.unsupervised.adbench`), with the v1.1 weights: mean AUROC 0.756 with 64
rows (16: 0.742, 32: 0.754, 256: 0.737) against 0.663 for the density score. With the 1.5 weights
(the same tables and metrics, three runs with different seeds):
0.758 against 0.665 (IsolationForest 0.722), in 0.76 of the density score's time. On 6 ADBench
tables outside the 12 (`-holdout`) it is no better on average: 0.757 against 0.759 (better on 5
tables, worse on letter by 0.19; IsolationForest 0.783).

Known limit: the regression head is 999 quantiles, and `quantiles_to_bucket_probs` gives no mass
beyond the lowest and the highest quantile except inside the buckets holding them. A value beyond
them gets `PROBABILITY_FLOOR`, so all such values of a column score alike (no tail resolution).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from tabsil.models.quantile_distribution import bucket_quantiles

# Probability given to an outcome the model gives no mass: a category not in the context, a numeric
# value outside the borders. Same as the clamp of `EnsembleRegressor.predict_distribution`
PROBABILITY_FLOOR = 1e-12
# The categorical rule of tabpfn-extensions `infer_categorical_features`
MAX_CATEGORIES = 40
MIN_ROWS_PER_CATEGORY = 10
N_PERMUTATIONS = 10
# The small-context outlier score (`TabSilUnsupervised.outlier_score`, module docstring): rows per
# subset (the value chosen on ADBench), subsets, members per subset
CONTEXT_ROWS = 64
N_CONTEXTS = 32
CONTEXT_ESTIMATORS = 2
# The default outlier score (`TabSilUnsupervised.embedding_scores`, module docstring): ZEN's
# neighbour count, soft-cleaning strength (contaminated contexts; 0 for clean ones), random halves,
# leave-one-fold-out folds, synthetic rows, the row-ICL layers read (the last four), the members
EMBEDDING_NEIGHBOURS = 50
EMBEDDING_CLEANING = 0.5
EMBEDDING_HALVES = 5
EMBEDDING_FOLDS = 2
EMBEDDING_SYNTHETIC = 500
EMBEDDING_LAYERS = 4
EMBEDDING_PAD = 0.1  # the synthetic rows' range: the fit rows' per-column range widened by this
EMBEDDING_WEIGHT_CLIP = (1e-3, 1e3)
# fewest fit rows: with two, both leave-one-out distances are the same distance, so they have no
# spread to standardize by
EMBEDDING_MIN_ROWS = 3
# the spread of a (view, layer)'s leave-one-out scores used for standardizing is at least this
# fraction of their mean (near-identical fit rows); a warning says when it applies
EMBEDDING_MIN_SPREAD = 1e-4
# memory bounds, above the sizes measured (7,000 fit rows, 3,000 scored rows on ADBench): kNN
# distances in blocks of at most this many (row, fit row) pairs, the scored rows' representations
# this many rows at a time
EMBEDDING_DISTANCE_CELLS = 1 << 27
EMBEDDING_QUERY_ROWS = 1 << 16
OUTLIER_METHODS = ("embedding", "density")
# point values of a numeric missing cell (`TabSilUnsupervised.impute`)
IMPUTE_STRATEGIES = ("mean", "median")


def infer_categorical(
    X: np.ndarray,
    max_categories: int = MAX_CATEGORIES,
    min_rows_per_category: int = MIN_ROWS_PER_CATEGORY,
) -> list[int]:
    """Columns treated as categorical: at most `max_categories` distinct values (missing values
    not counted) and more than `min_rows_per_category` rows per value on average (the rule of
    tabpfn-extensions `infer_categorical_features`)."""
    out = []
    for j in range(X.shape[1]):
        col = X[:, j]
        n_unique = len(np.unique(col[~np.isnan(col)]))
        if 0 < n_unique <= max_categories and X.shape[0] / n_unique > min_rows_per_category:
            out.append(j)
    return out


def column_orders(n_columns: int, n_permutations: int, random_state: int) -> list[tuple[int, ...]]:
    """`n_permutations` distinct random column orders, or all orders when there are not more than
    that."""
    if math.factorial(n_columns) <= n_permutations:
        return list(permutations(range(n_columns)))
    rng = np.random.default_rng(random_state)
    out: list[tuple[int, ...]] = []
    while len(out) < n_permutations:
        order = tuple(int(i) for i in rng.permutation(n_columns))
        if order not in out:
            out.append(order)
    return out


def nearest_class(values: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Each value replaced by the nearest of the sorted `classes` (ties: the smaller). The rule of
    `TabSilUnsupervised.impute` for a categorical column predicted by the regressor, and of the
    imputation benchmark's scoring (`tabsil_train.benchmarks.unsupervised.impute`)."""
    values = np.asarray(values, dtype=np.float64)
    idx = np.searchsorted(classes, values).clip(1, max(len(classes) - 1, 1))
    lower, upper = classes[idx - 1], classes[idx.clip(0, len(classes) - 1)]
    return np.where(np.abs(values - lower) <= np.abs(upper - values), lower, upper)


@dataclass
class NumericConditional:
    """The predictive distribution of a numeric column for each row: bucket log probabilities
    `log_probs` (n, K) on `borders` (K + 1,), in the column's original units (float64), and its
    mean `mean` (n,) as `TabSilRegressor.predict` computes it (from the same forward pass; the
    two tail buckets valued at the ends of the context's range, so it differs from the mean of
    `log_probs`). `mean` is None for a distribution built without it."""

    log_probs: np.ndarray
    borders: np.ndarray
    mean: np.ndarray | None = None

    def quantile(self, q: float) -> np.ndarray:
        """The `q` quantile (n,) of each row's distribution (uniform within each bucket,
        `bucket_quantiles`)."""
        return bucket_quantiles(self.log_probs, self.borders, [float(q)])[:, 0]

    def class_mode(self, classes: np.ndarray) -> np.ndarray:
        """The most probable of the sorted `classes` for each row (n,), when each bucket's
        probability goes to the class nearest its midpoint (a categorical column predicted by the
        regressor). A tie goes to the smaller class."""
        mids = (self.borders[:-1] + self.borders[1:]) / 2
        owner = np.searchsorted(classes, nearest_class(mids, classes))
        mass = np.zeros((len(self.log_probs), len(classes)))
        np.add.at(mass.T, owner, np.exp(self.log_probs).T)
        return classes[mass.argmax(1)]

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """`n_samples` draws per row (n, n_samples): a bucket by its probability, then a uniform
        value within it (inverse CDF at uniform levels)."""
        u = rng.random((len(self.log_probs), n_samples))
        return bucket_quantiles(self.log_probs, self.borders, u)

    def log_prob(self, values: np.ndarray) -> np.ndarray:
        """Log density at `values` (n,): the log probability of the bucket holding the value
        minus the log of its width. Buckets are [b_k, b_{k+1}) (the last one closed), so a value
        on a border of zero-width buckets falls in the next bucket of positive width. A value
        outside the borders gets `PROBABILITY_FLOOR` over the width of the nearest outer bucket.
        A missing value gives 0 (integrated out)."""
        values = np.asarray(values, dtype=np.float64)
        b = self.borders
        n_buckets = len(b) - 1
        idx = np.searchsorted(b, values, side="right") - 1
        idx = np.where(values == b[-1], n_buckets - 1, idx)  # the last bucket includes its end
        inside = (idx >= 0) & (idx < n_buckets)
        idx = idx.clip(0, n_buckets - 1)
        width = np.maximum(b[idx + 1] - b[idx], np.finfo(np.float64).tiny)
        log_p = self.log_probs[np.arange(len(values)), idx]
        out = np.where(inside, log_p, math.log(PROBABILITY_FLOOR)) - np.log(width)
        return np.where(np.isnan(values), 0.0, out)


@dataclass
class CategoricalConditional:
    """The predictive distribution of a categorical column for each row: probabilities `proba`
    (n, C) of the context's distinct values `classes` (C,)."""

    proba: np.ndarray
    classes: np.ndarray

    def log_prob(self, values: np.ndarray) -> np.ndarray:
        """Log probability of `values` (n,). A value not among `classes` gets
        `PROBABILITY_FLOOR`; a missing value gives 0 (integrated out)."""
        values = np.asarray(values, dtype=np.float64)
        idx = np.searchsorted(self.classes, values).clip(0, len(self.classes) - 1)
        known = self.classes[idx] == values
        p = np.where(known, self.proba[np.arange(len(values)), idx], 0.0)
        out = np.log(np.maximum(p, PROBABILITY_FLOOR))
        return np.where(np.isnan(values), 0.0, out)

    def mode(self) -> np.ndarray:
        """The most probable class of each row (n,); a tie goes to the smaller class value."""
        return self.classes[self.proba.argmax(1)]

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        """`n_samples` classes per row (n, n_samples), drawn with the probabilities `proba`."""
        cdf = np.cumsum(self.proba / self.proba.sum(1, keepdims=True), 1)
        u = rng.random((len(self.proba), n_samples))
        idx = (cdf[:, None, :] < u[:, :, None]).sum(-1).clip(0, len(self.classes) - 1)
        return self.classes[idx]


Conditional = NumericConditional | CategoricalConditional


def _numeric_array(X: Any) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        if bad:
            raise ValueError(f"numeric columns only (encode categories as numbers): {bad}")
        X = X.to_numpy()
    if torch.is_tensor(X):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional (rows, columns): shape {X.shape}")
    return X


class TabSilUnsupervised:
    """Outlier scores of a table's rows with TabSil (by default the kNN distance in its row
    representation), and column-wise conditional distributions with the row log density and
    imputation built on them (module docstring).

    `model` is a Hub repo id or local folder serving both tasks (None: the default Hub weights,
    `tabsil.recipe.HUB_DEFAULT`) or a model together with its regression `borders`.
    `categorical_features` lists the categorical columns (None: `infer_categorical` on the fit
    rows), and `n_estimators` the members, of the density, the conditionals and imputation; the
    default outlier score (`embedding_scores`) uses one member and no categorical columns. The
    other keyword arguments go to every `TabSilClassifier` and `TabSilRegressor` (`device`,
    `max_features_per_member`, `train_context`, ...). Their default for large tables
    applies (`tabsil.recipe.CONTEXT`: above 50,000 fit rows a numeric column's members read
    50,000 rows each, above 200,000 a categorical column's 50,000); `max_context_rows=None`
    turns it off. It was measured on classification and regression tables, not on densities.

    Fitting only stores the rows (the context); every density call fits and predicts with them.
    """

    def __init__(
        self,
        model: nn.Module | str | Path | None = None,
        borders: torch.Tensor | None = None,
        *,
        n_permutations: int = N_PERMUTATIONS,
        categorical_features: list[int] | None = None,
        n_estimators: int | None = None,
        random_state: int = 0,
        **estimator_kwargs: Any,
    ) -> None:
        from tabsil.hub import model_or_pretrained
        from tabsil.recipe import HUB_DEFAULT
        from tabsil.tasks.regression import check_borders

        check_borders(model, borders)
        if not isinstance(model, nn.Module):
            model, borders = model_or_pretrained(model, HUB_DEFAULT, "regression")
            if "classification" not in model.tasks:
                raise ValueError("the model must serve classification as well as regression")
        if n_permutations < 1:
            raise ValueError(f"n_permutations must be >= 1: {n_permutations}")
        self.model = model
        self.borders = borders
        self.n_permutations = n_permutations
        self.categorical_features = categorical_features
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.estimator_kwargs = estimator_kwargs

    # --- fit -------------------------------------------------------------------------------

    def fit(self, X: Any, y: Any = None) -> TabSilUnsupervised:
        """Store the context rows `X` (numeric, NaN for missing) and find the categorical
        columns and their values. `y` is ignored."""
        X = _numeric_array(X)
        self.X_ = X
        self.n_features_in_ = X.shape[1]
        if self.categorical_features is None:
            self.categorical_ = infer_categorical(X)
        else:
            self.categorical_ = sorted(int(j) for j in self.categorical_features)
            if any(j < 0 or j >= X.shape[1] for j in self.categorical_):
                raise ValueError(f"categorical_features out of range: {self.categorical_features}")
        self.classes_ = {j: np.unique(X[~np.isnan(X[:, j]), j]) for j in self.categorical_}
        return self

    def _check_fitted(self, X: Any) -> np.ndarray:
        if not hasattr(self, "X_"):
            raise RuntimeError("call fit first")
        X = _numeric_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"{X.shape[1]} columns, fitted with {self.n_features_in_}")
        return X

    def _uses_classifier(self, column: int) -> bool:
        # as the official: categorical, and no more classes than the classifier takes
        from tabsil.inference.ensemble import max_classes_of

        return column in self.classes_ and len(self.classes_[column]) <= max_classes_of(self.model)

    def _estimator(self, classifier: bool, categorical: list[int]):
        from tabsil.tasks.classification import TabSilClassifier
        from tabsil.tasks.regression import TabSilRegressor

        kwargs = {
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
            "categorical_features_indices": categorical or None,
            **self.estimator_kwargs,
        }
        if classifier:
            return TabSilClassifier(self.model, **kwargs)
        return TabSilRegressor(self.model, self.borders, **kwargs)

    # --- the conditional distribution ------------------------------------------------------

    def conditional(self, X: Any, target: int, given: list[int] | tuple[int, ...]) -> Conditional:
        """The distribution of column `target` for each row of `X` given its columns `given`,
        learned in context from the fit rows (that observe `target`). With no `given` columns
        the only feature is a standard normal noise column (as the official), so this is the
        column's marginal."""
        X = self._check_fitted(X)
        given = sorted(int(j) for j in given)
        if target in given:
            raise ValueError(f"target {target} is among the given columns {given}")
        context = self.X_[~np.isnan(self.X_[:, target])]
        if len(context) == 0:
            raise ValueError(f"column {target} has no observed value in the fit rows")
        y = context[:, target]
        classifier = self._uses_classifier(target)
        if classifier and len(self.classes_[target]) == 1:  # a constant column: nothing to fit
            return CategoricalConditional(np.ones((len(X), 1)), self.classes_[target])
        if given:
            x_fit, x_pred = context[:, given], X[:, given]
            categorical = [k for k, j in enumerate(given) if j in self.classes_]
        else:
            rng = np.random.default_rng([self.random_state, target])
            x_fit = rng.standard_normal((len(context), 1))
            x_pred = np.random.default_rng([self.random_state, target, 1]).standard_normal(
                (len(X), 1)
            )
            categorical = []
        est = self._estimator(classifier, categorical)
        if classifier:
            codes = np.searchsorted(self.classes_[target], y)
            est.fit(x_fit, codes)
            proba = np.zeros((len(X), len(self.classes_[target])))
            proba[:, est.classes_.astype(int)] = est.predict_proba(x_pred)
            return CategoricalConditional(proba, self.classes_[target])
        est.fit(x_fit, y)
        # predict_full: predict_distribution's log probabilities and borders, and the mean
        mean, log_probs, borders = est.predict_full(x_pred)
        return NumericConditional(
            log_probs.double().numpy(), borders.double().numpy(), np.asarray(mean, np.float64)
        )

    # --- densities -------------------------------------------------------------------------

    def column_orders(self) -> list[tuple[int, ...]]:
        """The column orders the chain rule is averaged over (`column_orders`)."""
        return column_orders(self.n_features_in_, self.n_permutations, self.random_state)

    def log_density_per_order(self, X: Any) -> tuple[np.ndarray, list[tuple[int, ...]]]:
        """(chain-rule log densities (orders, n), the orders). Each (column, conditioning set) is
        evaluated once and shared by the orders that contain it."""
        X = self._check_fitted(X)
        orders = self.column_orders()
        cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
        out = np.zeros((len(orders), len(X)))
        for k, order in enumerate(orders):
            for i, target in enumerate(order):
                key = (target, tuple(sorted(order[:i])))
                if key not in cache:
                    cache[key] = self.conditional(X, target, key[1]).log_prob(X[:, target])
                out[k] += cache[key]
        return out, orders

    def log_density(self, X: Any) -> np.ndarray:
        """Log density of each row of `X` (n,): the log of the mean over the column orders of the
        chain-rule densities. Numeric columns contribute densities in their original units,
        categorical columns probabilities."""
        per_order, orders = self.log_density_per_order(X)
        m = per_order.max(0)
        return m + np.log(np.exp(per_order - m).mean(0))

    def context_log_densities(
        self,
        X: Any,
        context_rows: int,
        n_contexts: int = N_CONTEXTS,
        context_estimators: int = CONTEXT_ESTIMATORS,
    ) -> np.ndarray:
        """Log densities (n_contexts, n) of the rows of `X`, each under its own context:
        `context_rows` fit rows drawn without replacement (all of them for every context when
        there are not more), one random column order and `context_estimators` members, with the
        seeds `random_state + 1000 * (b + 1)` for context b. The categorical columns and the other
        settings are those of this model; a categorical value missing from a context gets
        `PROBABILITY_FLOOR` there. A column without an observed value in a context raises a
        ValueError (`conditional`)."""
        X = self._check_fitted(X)
        if context_rows < 1 or n_contexts < 1 or context_estimators < 1:
            raise ValueError(
                "context_rows, n_contexts and context_estimators must be >= 1: "
                f"{context_rows}, {n_contexts}, {context_estimators}"
            )
        rng = np.random.default_rng([self.random_state, context_rows])
        subset = context_rows < len(self.X_)
        out = np.empty((n_contexts, len(X)))
        for b in range(n_contexts):
            rows = slice(None)
            if subset:
                rows = np.sort(rng.choice(len(self.X_), context_rows, replace=False))
            context = TabSilUnsupervised(
                self.model,
                self.borders,
                n_permutations=1,
                categorical_features=self.categorical_,
                n_estimators=context_estimators,
                random_state=self.random_state + 1000 * (b + 1),
                **self.estimator_kwargs,
            )
            out[b] = context.fit(self.X_[rows]).log_density(X)
        return out

    def outlier_score(
        self,
        X: Any,
        *,
        method: str | None = None,
        context_rows: int | None = None,
        n_contexts: int | None = None,
        context_estimators: int | None = None,
    ) -> np.ndarray:
        """Outlier score of each row of `X` (n,), higher = more anomalous.

        `method="embedding"` (the default): the kNN distance in TabSil's row representation,
        ZEN's form, for contaminated contexts (`embedding_scores`, which also takes the strength
        of the soft cleaning, 0 for clean contexts, and the neighbour count; module docstring).
        It reads the columns as numbers with one member: `categorical_features` and
        `n_estimators` apply to the density, the conditionals and imputation, not to it.
        `method="density"`: the negative chain-rule log density (`log_density`, the default until
        tabsil 0.2.4), or with `context_rows` (e.g. `CONTEXT_ROWS`) the negative mean of the log
        densities under `n_contexts` (`N_CONTEXTS`) small random contexts of
        `context_estimators` (`CONTEXT_ESTIMATORS`) members each (`context_log_densities`,
        module docstring "Small contexts"). `context_rows` without a method means the density;
        `n_contexts` and `context_estimators` need `context_rows`."""
        if method is None:
            method = "density" if context_rows is not None else "embedding"
        if method not in OUTLIER_METHODS:
            raise ValueError(f"method is one of {OUTLIER_METHODS}: {method}")
        if context_rows is None and (n_contexts is not None or context_estimators is not None):
            raise ValueError("n_contexts and context_estimators are options of context_rows")
        if method == "embedding":
            if context_rows is not None:
                raise ValueError("context_rows is an option of method='density'")
            return self.embedding_scores(X)
        if context_rows is None:
            return -self.log_density(X)
        n_contexts = N_CONTEXTS if n_contexts is None else n_contexts
        context_estimators = (
            CONTEXT_ESTIMATORS if context_estimators is None else context_estimators
        )
        return -self.context_log_densities(X, context_rows, n_contexts, context_estimators).mean(0)

    def embedding_scores(
        self,
        X: Any,
        *,
        form: str = "zen",
        neighbours: int = EMBEDDING_NEIGHBOURS,
        cleaning: float = EMBEDDING_CLEANING,
    ) -> np.ndarray:
        """The default outlier score (module docstring): kNN distances of the rows of `X` to the
        fit rows in TabSil's representation, in ZEN's `form` ("zen": five random halves of the
        columns and all of them, synthetic rows, soft cleaning of strength `cleaning`, 0 for a
        clean context; "plain": one view of every column, no synthetic rows, no cleaning), with
        `neighbours` nearest fit rows (at most the fit rows less one). Higher = more anomalous.

        One member, whatever `n_estimators`, and no column declared categorical: a category value
        not in the fit rows counts by its distance as a number only (on small tables it can rank
        low where the density ranks it first). A member reads at most `max_features_per_member`
        columns (768 by the recipe), so on wider tables the view of every column reads a random
        768 of them. Every call fits 3 members per view (18 for "zen"); nothing is kept between
        calls, so score many rows in one call. Needs `EMBEDDING_MIN_ROWS` fit rows and finite
        values (NaN for missing; a column must have an observed value in the fit rows)."""
        X = self._check_fitted(X)
        if form not in ("zen", "plain"):
            raise ValueError(f"form is zen or plain: {form}")
        if neighbours < 1 or cleaning < 0:
            raise ValueError(f"neighbours >= 1 and cleaning >= 0: {neighbours}, {cleaning}")
        n = len(self.X_)
        if n < EMBEDDING_MIN_ROWS:
            raise ValueError(
                f"the embedding score needs at least {EMBEDDING_MIN_ROWS} fit rows: {n}"
                " (method='density' takes fewer)"
            )
        for name, rows in (("fit", self.X_), ("scored", X)):
            if np.isinf(rows).any():
                column = int(np.flatnonzero(np.isinf(rows).any(0))[0])
                raise ValueError(f"column {column} of the {name} rows has an infinite value")
        if (empty := np.isnan(self.X_).all(0)).any():
            column = int(np.flatnonzero(empty)[0])
            raise ValueError(f"column {column} has no observed value in the fit rows")
        seed, d = self.random_state, X.shape[1]
        if form == "plain":
            views = [np.arange(d)]
        else:
            rng = np.random.default_rng([seed, 11])
            half = max(2, round(d / 2)) if d >= 2 else 1
            views = [np.sort(rng.choice(d, half, replace=False)) for _ in range(EMBEDDING_HALVES)]
            views.append(np.arange(d))
        k = max(1, min(neighbours, n - 1))
        # per view and layer, the k nearest fit rows (distances, indices) of the fit rows (leave
        # one out) and of the scored rows; one view's representations at a time
        near = [self._view_neighbours(X, cols, form == "zen", k) for cols in views]
        floored = {"weights": 0, "scores": 0}  # (view, layer) pairs at the spread floor
        with torch.no_grad():
            w = None
            if form == "zen" and cleaning > 0:
                parts = []
                for ref, _ in near:
                    s_ref = torch.stack([_knn(dist, idx, None) for dist, idx in ref])
                    z, hit = _standardized_rows(s_ref, s_ref)
                    parts.append(z)
                    floored["weights"] += hit
                a = torch.cat(parts).mean(0)
                w = torch.exp(-cleaning * a).clamp(*EMBEDDING_WEIGHT_CLIP)
            per_view = []
            for ref, test in near:
                s_ref = torch.stack([_knn(dist, idx, w) for dist, idx in ref])
                s_test = torch.stack([_knn(dist, idx, w) for dist, idx in test])
                z, hit = _standardized_rows(s_test, s_ref)
                per_view.append(z.mean(0))
                floored["scores"] += hit
            out = (
                per_view[0]
                if form == "plain"
                else torch.stack(per_view[:-1]).mean(0) + per_view[-1]
            )
        if any(floored.values()):
            pairs = sum(len(ref) for ref, _ in near)
            warnings.warn(
                f"the fit rows' own kNN scores have almost no spread (near-identical fit rows) in"
                f" {floored['scores']} of {pairs} (view, layer) pairs of the scores and"
                f" {floored['weights']} of the cleaning weights; their spread was taken as"
                f" {EMBEDDING_MIN_SPREAD:g} of their mean",
                stacklevel=2,
            )
        out = out.double().cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("non-finite outlier scores")
        return out

    def _view_neighbours(self, X: np.ndarray, cols: np.ndarray, synthetic: bool, k: int):
        """For the columns `cols` (`embedding_scores`): per row-ICL layer read, the `k` nearest fit
        rows (distances, indices) of each fit row, embedded leave-one-fold-out and not its own
        neighbour, and of each row of X, embedded against all fit rows. Only this view's fit-row
        representation (layers, rows, icl_dim) is held, and the scored rows'
        `EMBEDDING_QUERY_ROWS` at a time."""
        from tabsil.tasks.classification import TabSilClassifier

        rng = np.random.default_rng([self.random_state, 7, len(cols)])
        Xc, Xt = self.X_[:, cols], X[:, cols]
        n = len(Xc)
        S = _synthetic_rows(Xc, min(n, EMBEDDING_SYNTHETIC), rng) if synthetic else Xc[:0]
        labels = _arbitrary_labels(n + len(S), rng)
        lab_c, lab_s = labels[:n], labels[n:]
        layers = list(
            range(max(0, len(self.model.icl_layers) - EMBEDDING_LAYERS), len(self.model.icl_layers))
        )

        def fitted(rows_fit, labels_fit):
            clf = TabSilClassifier(
                self.model, n_estimators=1, random_state=self.random_state, **self.estimator_kwargs
            )
            return clf.fit(rows_fit, labels_fit)

        def embed(clf, rows_query):
            return clf.test_representations(rows_query, layers)[0]

        whole = fitted(np.vstack([Xc, S]), np.r_[lab_c, lab_s])  # the scored rows' context
        fold = rng.permutation(n) % EMBEDDING_FOLDS
        E_ref = None
        for f in range(EMBEDDING_FOLDS):
            q, ctx = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
            e = embed(fitted(np.vstack([Xc[ctx], S]), np.r_[lab_c[ctx], lab_s]), Xc[q])
            if E_ref is None:
                E_ref = torch.empty((e.shape[0], n, e.shape[2]), dtype=e.dtype, device=e.device)
            E_ref[:, q] = e
            del e
        with torch.no_grad():
            ref = [_nearest(E_ref[j], E_ref[j], k, own=True) for j in range(len(E_ref))]
            parts = []
            for r0 in range(0, max(1, len(Xt)), EMBEDDING_QUERY_ROWS):
                E_test = embed(whole, Xt[r0 : r0 + EMBEDDING_QUERY_ROWS])
                parts.append([_nearest(E_test[j], E_ref[j], k) for j in range(len(E_ref))])
                del E_test
        del whole, E_ref
        test = [
            tuple(torch.cat([p[j][i] for p in parts]) if len(parts) > 1 else parts[0][j][i]
                  for i in range(2))
            for j in range(len(parts[0]))
        ]  # fmt: skip
        return ref, test

    # --- imputation ------------------------------------------------------------------------

    def missing_conditionals(self, X: Any) -> dict[int, tuple[np.ndarray, Conditional]]:
        """For each column of `X` with a missing value: (the rows missing it, the column's
        distribution for those rows given all other columns). The row's other missing cells go to
        the model as missing (NaN), so a value is predicted from the observed cells of its row in
        one evaluation per column (module docstring, "Imputation")."""
        X = self._check_fitted(X)
        out: dict[int, tuple[np.ndarray, Conditional]] = {}
        for j in range(X.shape[1]):
            rows = np.flatnonzero(np.isnan(X[:, j]))
            if len(rows):
                given = [k for k in range(X.shape[1]) if k != j]
                out[j] = (rows, self.conditional(X[rows], j, given))
        return out

    def impute(self, X: Any, strategy: str = "mean", n_samples: int | None = None) -> np.ndarray:
        """`X` (n, d) with its missing values (NaN) filled, float64; observed cells are returned
        unchanged. A numeric cell gets the mean (`strategy="mean"`, the default: the value with
        the least expected squared error) or the median (`"median"`) of its predictive
        distribution, a categorical cell its most probable class.

        With `n_samples`, multiple imputation: (n_samples, n, d) with every missing cell drawn
        from the same distributions (numeric: a bucket by its probability and a uniform value in
        it; categorical: a class by its probability), independently across cells and draws
        (`random_state`). Numeric values are clipped to the column's range in the fit rows. A
        categorical column predicted by the regressor (more classes than the classifier takes)
        gets the class with the most probability when each bucket's probability goes to the class
        nearest its midpoint (a draw: the class nearest the drawn value). A column missing in `X`
        that has no observed value in the fit rows raises a ValueError.

        Each column's distributions are filled in and dropped before the next column is
        evaluated, so memory holds one column's (missing rows x buckets) at a time
        (`missing_conditionals` + `impute_from` keep them all, to fill them several ways)."""
        X = self._check_fitted(X)
        _check_impute_options(strategy, n_samples)
        out = np.repeat(X[None], 1 if n_samples is None else n_samples, axis=0)
        for j in range(X.shape[1]):
            rows = np.flatnonzero(np.isnan(X[:, j]))
            if len(rows):
                given = [k for k in range(X.shape[1]) if k != j]
                cond = self.conditional(X[rows], j, given)
                out[:, rows, j] = self._fill(j, cond, strategy, n_samples)
        return out[0] if n_samples is None else out

    def impute_from(
        self,
        X: Any,
        conditionals: dict[int, tuple[np.ndarray, Conditional]],
        strategy: str = "mean",
        n_samples: int | None = None,
    ) -> np.ndarray:
        """`impute` with the distributions of `missing_conditionals(X)` already computed (to fill
        the same distributions several ways)."""
        _check_impute_options(strategy, n_samples)
        X = self._check_fitted(X)
        missing = {j for j in range(X.shape[1]) if np.isnan(X[:, j]).any()}
        if missing != set(conditionals):
            raise ValueError("conditionals are not those of X's missing columns")
        out = np.repeat(X[None], 1 if n_samples is None else n_samples, axis=0)
        for j, (rows, cond) in conditionals.items():
            out[:, rows, j] = self._fill(j, cond, strategy, n_samples)
        return out[0] if n_samples is None else out

    def _fill(
        self, column: int, cond: Conditional, strategy: str, n_samples: int | None
    ) -> np.ndarray:
        """The values (1 or n_samples, rows) of `column` from its distribution `cond`."""
        if n_samples is not None:
            rng = np.random.default_rng([self.random_state, column])
            return self._valid(column, cond.sample(rng, n_samples).T)
        if isinstance(cond, CategoricalConditional):
            return cond.mode()[None]
        if column in self.classes_:  # a categorical column predicted by the regressor
            return cond.class_mode(self.classes_[column])[None]
        if strategy == "mean":
            if cond.mean is None:
                raise ValueError(f"column {column}: the distribution has no mean (strategy='mean')")
            return self._valid(column, cond.mean[None])
        return self._valid(column, cond.quantile(0.5)[None])

    def _valid(self, column: int, values: np.ndarray) -> np.ndarray:
        # numeric: clip to the fit rows' range; categorical: the nearest class value (a no-op for
        # the classifier's classes)
        if column in self.classes_:
            return nearest_class(values, self.classes_[column])
        col = self.X_[:, column]
        return np.clip(values, np.nanmin(col), np.nanmax(col))


def _arbitrary_labels(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random 0/1 vector with both classes present (ZEN's fixed arbitrary labels)."""
    y = rng.integers(0, 2, n)
    if n >= 2 and len(np.unique(y)) < 2:
        y[0], y[1] = 0, 1
    return y


def _synthetic_rows(X: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    lo, hi = np.nanmin(X, 0), np.nanmax(X, 0)
    span = hi - lo
    return rng.uniform(lo - EMBEDDING_PAD * span, hi + EMBEDDING_PAD * span, size=(m, X.shape[1]))


def _nearest(
    Q: torch.Tensor, R: torch.Tensor, k: int, own: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `k` smallest Euclidean distances of each row of Q to the rows of R, ascending, with
    their indices (rows of Q, k); with `own`, Q is R and a row is not its own neighbour. Computed
    in blocks of rows of Q of at most `EMBEDDING_DISTANCE_CELLS` distances (one block below that:
    blocks can change a distance by float rounding)."""
    step = max(1, EMBEDDING_DISTANCE_CELLS // max(1, len(R)))
    dists, idxs = [], []
    for a in range(0, len(Q), step):
        D = torch.cdist(Q[a : a + step], R)
        if own:
            rows = torch.arange(len(D), device=D.device)
            D[rows, rows + a] = float("inf")
        dist, idx = torch.topk(D, k, dim=1, largest=False)
        del D
        dists.append(dist)
        idxs.append(idx)
    if len(dists) == 1:
        return dists[0], idxs[0]
    if not dists:
        return Q.new_zeros(0, k), torch.zeros(0, k, dtype=torch.long, device=Q.device)
    return torch.cat(dists), torch.cat(idxs)


def _knn(dist: torch.Tensor, idx: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Mean over the k nearest (by plain distance, `_nearest`) of the distance over the
    neighbour's weight `w` (None: 1)."""
    if w is not None:
        dist = dist / w[idx]
    return dist.mean(1)


def _layer_scores(E_ref: torch.Tensor, E_test: torch.Tensor, k: int, w: torch.Tensor | None = None):
    """Per layer: the scored rows' kNN score (layers, t) and the fit rows' leave-one-out score
    (layers, n), with the neighbours' weights `w` (None: 1)."""
    k = max(1, min(k, E_ref.shape[1] - 1))
    s_test, s_ref = [], []
    for layer in range(E_ref.shape[0]):
        R, T = E_ref[layer], E_test[layer]
        s_ref.append(_knn(*_nearest(R, R, k, own=True), w))
        s_test.append(_knn(*_nearest(T, R, k), w))
    return torch.stack(s_test), torch.stack(s_ref)


def _standardized_rows(s: torch.Tensor, s_ref: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Per layer (rows of s and s_ref), s standardized by the fit rows' own scores s_ref, with
    their spread at least `EMBEDDING_MIN_SPREAD` of their mean, and how many layers that floor
    applied to."""
    mu, sd = s_ref.mean(1, keepdim=True), s_ref.std(1, keepdim=True)
    floor = EMBEDDING_MIN_SPREAD * mu.abs()
    hit = int((sd < floor).sum())
    return (s - mu) / torch.maximum(sd, floor).clamp_min(1e-12), hit


def _standardized(s_test: torch.Tensor, s_ref: torch.Tensor) -> torch.Tensor:
    """The mean over layers of the scored rows' scores standardized by the fit rows' own."""
    return _standardized_rows(s_test, s_ref)[0].mean(0)


def _check_impute_options(strategy: str, n_samples: int | None) -> None:
    if strategy not in IMPUTE_STRATEGIES:
        raise ValueError(f"strategy must be one of {IMPUTE_STRATEGIES}: {strategy!r}")
    if n_samples is not None and n_samples < 1:
        raise ValueError(f"n_samples must be >= 1: {n_samples}")
