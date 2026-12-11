"""Preprocessing member ensemble: sklearn-style `EnsembleClassifier` and `EnsembleRegressor` for a
model with `forward(x, y_train, task)` (the `tabsil.models` model).

    clf = EnsembleClassifier(model, n_estimators=8).fit(x_train, y_train)
    proba = clf.predict_proba(x_test)

`TabSilClassifier` and `TabSilRegressor` (importable from `tabsil`) set TabSil's defaults
(`tabsil.recipe.INFERENCE`: 8 members cycling through the numeric transforms `standard`, `power`,
`robust` and `quantile`, at most 768 columns per member chosen `balanced`; `tabsil.recipe.CONTEXT`:
on large tables each member has its own context, `max_context_rows` below).

`fit` trains no weights. Each member fits its preprocessing to the training rows
(`tabsil.inference.preprocessing`). With a model that has a train context
(`supports_train_context`, `tabsil.models.column_row_transformer`), `fit` also runs each member's
training rows through the model once and keeps what the test rows read from them
(`train_context`), so a prediction runs only the test rows (`forward_test`); members with the same
column count go through the model together, as one batch. The values are those of running the
training and test rows together (within float rounding). Other models, and tables whose train
contexts would take more than `train_context_device_bytes` of device memory, run the training and
test rows through the model together at every prediction, one member at a time.

Setting `device` (a `torch.device`) after fit moves the estimator: the network and the train
contexts go to that device at the next prediction, with the contexts' attention keys and values in
the dtype the forward computes them in there (bfloat16 on CUDA, float32 on the CPU). A context fit
on CUDA predicts on the CPU like a CPU fit within bfloat16 rounding, and moved back it predicts as
before the move.

- per member: shuffled feature order, (classification) shuffled class indices, and a sample
  identifier column of standard normal noise
- numeric values more than 12 standard deviations from the column mean are clipped to that bound
- categorical columns are one-hot encoded; columns with more than `MAX_ONE_HOT_CATEGORIES`
  categories stay codes. If the column count after expansion exceeds `max_one_hot_width`
  (default: `max_features` of the model config, the feature count seen in training, or
  `MAX_FEATURES` if the config has none), columns revert to codes starting from the one with the
  most categories. Two categories become one 0/1 column. Missing values and categories unseen in
  training (which become missing when encoded) are NaN
- (with `max_features_per_member`) on tables with more features than that, each member picks that
  many original columns: `feature_subsampling="random"` draws independently per member
  (`tabsil.inference.preprocessing.feature_subset`), `"balanced"` spreads the columns evenly
- (with `text_features`, off by default) text columns are replaced by numeric columns fitted on
  the training rows before the members' preprocessing (`tabsil.inference.text`): TF-IDF and SVD
  (`"tfidf"`), a caller's string embedding (a callable), or nothing (`"drop"`). Without it a text
  column is a categorical column of codes. The text feature columns do not count toward
  `max_one_hot_width`, so the one-hot choices are those of the table without its text columns
- (with `max_context_rows`, off by default here; `TabSilClassifier` and `TabSilRegressor` set
  50,000 rows, `"per_member"`, and for classification `context_threshold` 200,000) on tables with
  more training rows than `context_threshold` (None: than `max_context_rows`), each member's
  context (the training rows it fits its preprocessing on and reads at prediction) is
  that many rows: `context_sampling="shared"` draws one random subset for every member,
  `"per_member"` gives each member its own, from one shuffled row order taken in consecutive
  slices with wrap-around, so every training row is in about the same number of members (the rule
  of NVIDIA's Kumo-Tabular adapter; `context_rows`). Classification keeps at least one row of
  every class in every context. The categorical encoder, the text features (`text_features`) and
  the regression target normalization still see every training row
- classification: softmax of the logits divided by a temperature (`softmax_temperature`, default
  0.9), averaged over members
- regression: y is z-normalized, and half of the members also apply a power transform to y (off,
  off, on, on, ...), exactly half when the member count is a multiple of 4. The model's 999
  quantile outputs become bucket probabilities on the regression borders per member (no
  temperature, `tabsil.models.quantile_distribution.quantiles_to_bucket_probs`). For the predictive
  distribution only the borders are inverse-transformed, moved onto the common borders, and
  averaged

Choices for the regression prediction (the mean):

- Values of the two tail buckets: in the borders built from the prior the outermost buckets are
  very wide (z width 24-28), so the mean of a half-normal tail lands near z ±34. On data whose
  training targets go beyond the inner borders (skewed y), the 1-2% of probability in the tails
  would be valued that far out and shift the prediction a lot, so a tail bucket is valued at the
  end of the training target range (only when that lies beyond the inner border, clipped inside
  the outermost border).
- The mean is computed per member in its own space rather than on the common borders; target
  power members inverse-transform their bucket values. Moving to the common borders assumes a
  uniform density within each bucket, so when mass is concentrated near a common border
  (cpu_activity's y=0, just above an inner border) part of the probability leaks into a tail
  bucket.
- Depending on λ, the Yeo-Johnson inverse is undefined (NaN) beyond one end and arbitrarily steep
  near it. Values outside the training target range are set to its end values, so the bucket
  values of target power members lie within the training target range.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, PowerTransformer
from torch import nn

from tabsil.inference.preprocessing import (
    CATEGORY_ENCODINGS,
    FEATURE_SUBSAMPLINGS,
    MEMBER_KINDS,
    Member,
    MemberPreprocessor,
    apply_encoder,
    balanced_feature_subsets,
    feature_subset,
    row_hashes,
    row_identifier,
    select_features,
    to_numeric,
)
from tabsil.inference.text import TextFeatures, text_columns
from tabsil.models.column_row_transformer import TrainContext
from tabsil.models.quantile_distribution import quantiles_to_bucket_probs

# One-hot width cap of a model whose config records no feature cap (`max_features_of`)
MAX_FEATURES = 160

SOFTMAX_TEMPERATURE = 0.9
# The autocast dtype of CUDA forwards (`_forward_mode`), as in training
AUTOCAST_DTYPE = torch.bfloat16
# Output width counted per test row when sizing a member batch at prediction (`_iter_logits`): at
# least the regression quantiles (999) and the class cap (160)
PREDICT_OUTPUT_WIDTH = 1000
DEFAULT_MEMBER_KINDS = ("standard",)
# How the members' contexts are drawn when the training rows exceed `max_context_rows`
CONTEXT_SAMPLINGS = ("shared", "per_member")


def context_rows(
    labels: np.ndarray | None,
    n_rows: int,
    n_members: int,
    max_rows: int | None,
    sampling: str,
    rng: np.random.Generator,
    threshold: int | None = None,
) -> list[np.ndarray | None]:
    """Each member's context: sorted training-row positions, or None for all rows (at most
    `max_rows` rows, or no cap). The cap applies to tables with more than `threshold` training
    rows (None: `max_rows`); a table at or below it keeps every row in every member.

    `"shared"`: one random subset for every member. `"per_member"`: one random row order, member i
    taking positions i·max_rows to (i + 1)·max_rows − 1 of it, wrapping around (distinct rows within
    a member; every row is in ⌊k⌋ or ⌈k⌉ members, k = members x max_rows / rows). With `labels`
    (classification), a class missing from a context replaces a row of that context's most frequent
    class, so every class keeps at least one row and the context size stays the same."""
    if sampling not in CONTEXT_SAMPLINGS:
        raise ValueError(f"context_sampling is one of {CONTEXT_SAMPLINGS}: {sampling}")
    if max_rows is not None and max_rows < 1:
        raise ValueError(f"max_context_rows must be at least 1: {max_rows}")
    _check_threshold(max_rows, threshold)
    if max_rows is None or n_rows <= (max_rows if threshold is None else threshold):
        return [None] * n_members
    order = rng.permutation(n_rows)
    if sampling == "shared":
        draws = [order[:max_rows]] * n_members
    else:
        draws = [order[(i * max_rows + np.arange(max_rows)) % n_rows] for i in range(n_members)]
    out = []
    for rows in draws:
        rows = np.sort(rows)
        if labels is not None:
            rows = _with_every_class(rows, labels, rng)
        out.append(rows)
    return out


# cgroup v2, then v1 (quota and period): the CPU time this container may use (`available_cpus`)
CGROUP_CPU_FILES = (
    "/sys/fs/cgroup/cpu.max",
    "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
    "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
)


def available_cpus(
    environ: dict[str, str] | None = None, files: tuple[str, str, str] = CGROUP_CPU_FILES
) -> int:
    """The CPUs this process may use, for the default thread count of the members' preprocessing
    (`n_jobs=None`): the CPUs it may run on (`os.sched_getaffinity` where available, else
    `os.cpu_count`), at most the container's CPU quota (cgroup v2 `cpu.max`, or v1's quota and
    period, rounded up), and at most `OMP_NUM_THREADS` when that is set (a process given a share
    of the CPUs, as `training/scripts/eval.py` gives its shard workers). At least 1."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        cpus = os.cpu_count() or 1
    quota = _cgroup_cpu_quota(files)
    if quota is not None:
        cpus = min(cpus, quota)
    omp = (os.environ if environ is None else environ).get("OMP_NUM_THREADS", "")
    first = omp.split(",")[0].strip()  # a list gives the threads per nesting level
    if first.isdigit() and int(first) > 0:
        cpus = min(cpus, int(first))
    return max(1, cpus)


def _cgroup_cpu_quota(files: tuple[str, str, str]) -> int | None:
    """The container's CPU quota in CPUs, rounded up; None if unreadable or unlimited."""
    v2, v1_quota, v1_period = files
    try:
        quota, _, period = Path(v2).read_text().strip().partition(" ")
    except OSError:
        try:
            quota = Path(v1_quota).read_text().strip()
            period = Path(v1_period).read_text().strip()
        except OSError:
            return None
    if not (quota.isdigit() and period.strip().isdigit()) or int(period) == 0:
        return None  # "max" (v2), or -1 (v1): no quota
    return max(1, math.ceil(int(quota) / int(period)))


def _check_threshold(max_rows: int | None, threshold: int | None) -> None:
    """A context threshold is at least the cap: below the cap the contexts would be every row."""
    if threshold is not None and max_rows is not None and threshold < max_rows:
        raise ValueError(
            f"context_threshold ({threshold}) must be at least max_context_rows ({max_rows})"
        )


def _with_every_class(rows: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """`rows` with every class of `labels` present: each missing class gets one random row of its
    own in place of a row of the context's most frequent class (`context_rows`)."""
    classes = np.unique(labels)
    present = np.unique(labels[rows])
    missing = np.setdiff1d(classes, present)
    if not len(missing):
        return rows
    rows = rows.copy()
    for c in missing:
        values, counts = np.unique(labels[rows], return_counts=True)
        top = values[np.argmax(counts)]
        slot = rng.choice(np.flatnonzero(labels[rows] == top))
        rows[slot] = rng.choice(np.flatnonzero(labels == c))
    return np.sort(rows)


def resolve_member_kinds(
    value: str | tuple[str, ...] | list[str], presets: dict[str, tuple[str, ...]] | None = None
) -> tuple[str, ...]:
    """Member preprocessing kinds: a name in `presets` (the recipe's `MEMBER_KIND_PRESETS`), a comma
    separated string, or a sequence of kinds from `MEMBER_KINDS`."""
    presets = presets or {}
    if isinstance(value, str):
        if value in presets:
            return presets[value]
        value = [k.strip() for k in value.split(",") if k.strip()]
    kinds = tuple(value)
    if not kinds or set(kinds) - set(MEMBER_KINDS):
        names = f" or one of the presets {tuple(presets)}" if presets else ""
        raise ValueError(f"member_kinds are chosen from {MEMBER_KINDS}{names}: {value}")
    return kinds


def max_features_of(model: nn.Module) -> int:
    """The feature cap the model saw in training (`config.max_features`).

    It is not part of the registry contract, so `MAX_FEATURES` is used when it is missing. Shared
    by the inference defaults and the evaluation scripts."""
    return getattr(model.config, "max_features", MAX_FEATURES)


def max_classes_of(model: nn.Module) -> int:
    """The maximum number of classes for classification: the model's `max_classes` (the
    column_row_transformer retrieval decoder groups label embeddings and accepts more classes than
    outputs), else the output count (`config.n_out`). Shared by `EnsembleClassifier` and the
    TabArena/BeyondArena limits of the evaluation scripts."""
    return int(getattr(model, "max_classes", model.config.n_out))


def forward_kwargs(model: nn.Module, task: str) -> dict:
    """Keyword arguments for the model forward: the task, and `inference=True` (the
    memory-saving computation of large tables) for a model that takes inference options
    (`supports_inference_options`)."""
    kwargs = {"task": task}
    if getattr(model, "supports_inference_options", False):
        kwargs["inference"] = True
    return kwargs


class _Base:
    # the task this ensemble predicts (passed to the forward of a multitask model)
    task = ""
    # Device memory all members' train contexts may take (`_fit_contexts`); above it, prediction
    # runs the training rows again (module docstring)
    train_context_device_bytes = 16 << 30
    # Test inputs and logits of the members predicted in one forward (`_iter_logits`)
    predict_batch_bytes = 2 << 30
    # Inputs of the members preprocessed at once by the threads (`n_jobs`; `_members_at_once`),
    # counted as float64 values (rows x columns x 8 bytes); the others wait. One member's
    # preprocessing holds 3 to 10 times its input at its peak (the selected columns, float64
    # intermediates, its output; 3.0 for "standard", 9.5 for "power" on a 20,000 x 100 table), so
    # this bounds the threads' extra memory at about 20 GB. The 50,000-row contexts of large tables
    # at 500 columns (0.2 GB each) run all 8 members at once, as measured (tabsil-research
    # `studies/v1-5/2026-12-inference-speed`, A15); a 200,000 x 500 context runs 2 at once, and a
    # 1,000,000 x 500 context or test set 1
    preprocess_batch_bytes = 2 << 30
    # CUDA forwards whose row ICL attention (query rows x train rows, over the batch) is smaller
    # than this do not use cuDNN attention: it builds a plan for every new input shape (about
    # 0.2 s per forward on an H100, paid by every table), and it is faster than the other kernels
    # only on large attention (15% on a table with 87K train rows)
    cudnn_attention_pairs = 1 << 31

    def __init__(
        self,
        model: nn.Module,
        *,
        n_estimators: int,
        categorical_features_indices: list[int] | None = None,
        member_kinds: tuple[str, ...] | str = DEFAULT_MEMBER_KINDS,
        softmax_temperature: float = SOFTMAX_TEMPERATURE,
        max_one_hot_width: int | None = None,
        max_features_per_member: int | None = None,
        feature_subsampling: str = "random",
        device: str = "cpu",
        random_state: int = 0,
        train_context: bool = True,
        categories: str = "codes",
        max_context_rows: int | None = None,
        context_sampling: str = "shared",
        context_threshold: int | None = None,
        text_features: str | Any | None = None,
        text_features_indices: list[int] | None = None,
        n_jobs: int | None = None,
    ) -> None:
        if context_sampling not in CONTEXT_SAMPLINGS:
            raise ValueError(f"context_sampling is one of {CONTEXT_SAMPLINGS}: {context_sampling}")
        if max_context_rows is not None and max_context_rows < 1:
            raise ValueError(f"max_context_rows must be at least 1: {max_context_rows}")
        _check_threshold(max_context_rows, context_threshold)
        if n_jobs is not None and n_jobs < 1:
            raise ValueError(f"n_jobs must be at least 1: {n_jobs}")
        # cap on the training rows of one member's context (None: all), how the contexts are
        # drawn, and the training-row count above which the cap applies (None: the cap; module
        # docstring, `context_rows`)
        self.max_context_rows = max_context_rows
        self.context_sampling = context_sampling
        self.context_threshold = context_threshold
        # threads for the members' CPU preprocessing (None: the CPUs this process may use,
        # `available_cpus`; 1: one member after another, without threads). At most one per
        # member, and at most `preprocess_batch_bytes` of inputs at once (`_fit_members`,
        # `_test_inputs`)
        self.n_jobs = n_jobs
        if feature_subsampling not in FEATURE_SUBSAMPLINGS:
            raise ValueError(
                f"feature_subsampling is one of {FEATURE_SUBSAMPLINGS}: {feature_subsampling}"
            )
        self.feature_subsampling = feature_subsampling
        # numeric transform kinds over the members (`_kind_index`, `tabsil.inference.preprocessing`)
        self.member_kinds = resolve_member_kinds(member_kinds)
        if categories not in CATEGORY_ENCODINGS:
            raise ValueError(f"categories is one of {CATEGORY_ENCODINGS}: {categories}")
        # many-category columns (`Member.categories`), the same for every member
        self.categories = categories
        self.softmax_temperature = softmax_temperature
        # cap on the column count after one-hot expansion: the feature count the model saw in
        # training (max_features of the model config)
        if max_one_hot_width is None:
            max_one_hot_width = max_features_of(model)
        self.max_one_hot_width = max_one_hot_width
        # cap on the original features one member uses (None: all, `feature_subsets`)
        self.max_features_per_member = max_features_per_member
        self.model = model
        self.n_estimators = n_estimators
        self.categorical_features_indices = categorical_features_indices
        self.device = torch.device(device)
        self.random_state = random_state
        # keep each member's train context at fit (module docstring); False: run the training and
        # test rows together at every prediction
        self.train_context = train_context
        # text columns as numeric features (`tabsil.inference.text`): None (off: codes like any
        # categorical column), "drop", "tfidf" or a callable encoder; `text_features_indices`
        # names the text columns (None: `text_columns` finds them)
        self.text_features = text_features
        self.text_features_indices = text_features_indices

    def _fit_text(self, X: Any) -> tuple[Any, list[int] | None]:
        """With `text_features`, fit `text_` on the training rows X and return them with their text
        columns replaced, and the categorical positions in that frame; otherwise (or without text
        columns) X and `categorical_features_indices` unchanged and `text_` None."""
        self.text_ = None
        categorical = self.categorical_features_indices
        if self.text_features is None:
            return X, categorical
        columns = self.text_features_indices
        if columns is None:
            columns = text_columns(X, exclude=categorical)
        self.text_columns_ = sorted(columns)
        if not columns:
            return X, categorical
        self.text_ = TextFeatures(self.text_features, columns, seed=self.random_state).fit(X)
        return self.text_.transform(X), self.text_.categorical(categorical)

    def _apply_text(self, X: Any) -> Any:
        # the fitted text features on other rows (test rows); X unchanged without them
        text = getattr(self, "text_", None)
        return X if text is None else text.transform(X)

    def _draw_contexts(self, n_rows: int, n_members: int, labels: np.ndarray | None) -> None:
        """Each member's context rows (`context_rows_`, `context_rows`), from their own random
        stream (the members' seeds are drawn as without a cap)."""
        rng = np.random.default_rng([self.random_state, 0xC0])
        self.context_rows_ = context_rows(
            labels,
            n_rows,
            n_members,
            self.max_context_rows,
            self.context_sampling,
            rng,
            getattr(self, "context_threshold", None),
        )

    def _member_rows(self, i: int, values: np.ndarray) -> np.ndarray:
        """Member i's context rows of `values` (training rows first; all rows without a cap)."""
        rows = getattr(self, "context_rows_", None)
        return values if rows is None or rows[i] is None else values[rows[i]]

    def _fit_members(self, X: Any, members: list[Member]) -> None:
        # training rows as a numeric array: `cat_ix_` are the categorical columns (strings and
        # categories turned into codes). With `text_features` the text columns are replaced first;
        # their feature columns are the last `n_text`. The text features and the encoder see every
        # training row; with `max_context_rows` each member's preprocessing sees its context only
        X, categorical = self._fit_text(X)
        contexts = self._member_contexts(len(members))
        X_num, self.cat_ix_, self.encoder_ = to_numeric(
            X, categorical, defer_float32=all(rows is not None for rows in contexts)
        )
        n_text = 0 if self.text_ is None else self.text_.n_features
        text_ix = np.arange(X_num.shape[1] - n_text, X_num.shape[1])
        # columns per member (only when features exceed the cap; set from the member seed, so a
        # member always gets the same columns)
        if self.feature_subsampling == "balanced":
            rng = np.random.default_rng([m.seed for m in members])
            self.feature_subsets_ = balanced_feature_subsets(
                X_num.shape[1], self.max_features_per_member, len(members), rng
            )
        else:
            self.feature_subsets_ = [
                feature_subset(X_num.shape[1], self.max_features_per_member, m.seed + 4)
                for m in members
            ]

        def fit_member(i: int) -> tuple[MemberPreprocessor, np.ndarray]:
            m, cols = members[i], self.feature_subsets_[i]
            # Match the dtype and row-major layout of the original encoded table before selecting
            # columns. On a sampled float32 matrix this conversion only touches the context.
            x = np.asarray(self._member_rows(i, X_num), dtype=np.float64, order="C")
            x, cat_ix = select_features(x, self.cat_ix_, cols)
            # text feature columns do not count toward the one-hot width (module docstring)
            n_text_member = len(text_ix) if cols is None else int(np.isin(cols, text_ix).sum())
            prep = MemberPreprocessor(m, cat_ix, self.max_one_hot_width + n_text_member).fit(x)
            # the transformed training rows do not change, so compute them once per member
            identifier = np.random.default_rng(m.seed + 2).standard_normal((x.shape[0], 1))
            return prep, prep.transform(x, identifier)

        # the members are independent and seeded by themselves, so a pool of threads (`n_jobs`)
        # gives the same preprocessors as one member after another
        n = len(members)
        rows = [len(X_num) if c is None else len(c) for c in contexts]
        widths = [X_num.shape[1] if c is None else len(c) for c in self.feature_subsets_]
        largest = max(r * w for r, w in zip(rows, widths, strict=True))
        at_once = self._members_at_once(n, largest * 8)
        if at_once == 1:
            done = [fit_member(i) for i in range(n)]
        else:
            pool = ThreadPoolExecutor(at_once)
            try:
                done = list(pool.map(fit_member, range(n)))
            finally:
                # after an error the members not started are dropped, and the running ones are
                # waited for (at most `at_once`)
                pool.shutdown(wait=True, cancel_futures=True)
        self.preprocessors_ = [prep for prep, _ in done]
        self.X_trains_ = [x for _, x in done]

    def _member_contexts(self, n_members: int) -> list:
        """Each member's context rows (`context_rows_`; None: every training row)."""
        rows = getattr(self, "context_rows_", None)
        return [None] * n_members if rows is None else list(rows)

    def _threads(self) -> int:
        """Threads for the members' preprocessing (`n_jobs`; None: `available_cpus`)."""
        return getattr(self, "n_jobs", None) or available_cpus()

    def _members_at_once(self, n_members: int, member_bytes: int) -> int:
        """Members preprocessed at once: at most `_threads`, at most `n_members`, and as many
        inputs of `member_bytes` (float64) as `preprocess_batch_bytes` holds; at least 1."""
        fit = self.preprocess_batch_bytes // max(1, member_bytes)
        return max(1, min(n_members, self._threads(), fit))

    def _model_targets(self, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """The training-row targets for the model (1, train rows) and extra forward kwargs."""
        return y, {}

    def _kind_index(self, i: int) -> int:
        """Member i's position in `member_kinds` before taking it modulo the kind count: round
        robin."""
        return i

    def _member_options(self, i: int) -> dict:
        """The preprocessing options of member i (`Member` fields)."""
        kinds = self.member_kinds
        return {"kind": kinds[self._kind_index(i) % len(kinds)], "categories": self.categories}

    @contextlib.contextmanager
    def _test_inputs(self, X: Any) -> Iterator[Callable[[int], np.ndarray]]:
        """A function `inputs(i)`, used inside the context: member i's model input columns of the
        test rows X (T, F_i), asked for in member order.

        With more than one thread (`n_jobs`), the members after the one asked for are prepared in
        a pool of threads while the caller works on it: as many as `_members_at_once` allows for
        the test rows (at least 1). Each member's inputs are dropped by the pool once returned,
        so the pool holds at most that many members' inputs beyond the caller's. On exit, also
        on an exception, the members not started are dropped and the running ones waited for."""
        X_test = apply_encoder(pd.DataFrame(self._apply_text(X)), self.cat_ix_, self.encoder_)
        # a test row's identifier depends on that row only (not on the batch or row order): a hash
        # of all its encoded values, hashed once and mixed with each member's seed
        hashes = row_hashes(X_test)

        def transform(i: int) -> np.ndarray:
            prep = self.preprocessors_[i]
            x_test, _ = select_features(X_test, self.cat_ix_, self.feature_subsets_[i])
            return prep.transform(x_test, row_identifier(hashes, prep.member.seed + 3))

        n = len(self.preprocessors_)
        if n < 2 or self._threads() == 1:
            yield transform
            return
        widths = [X_test.shape[1] if c is None else len(c) for c in self.feature_subsets_]
        ahead = self._members_at_once(n - 1, len(X_test) * max(widths) * 8)
        pool = ThreadPoolExecutor(ahead)
        futures: dict[int, Future] = {}
        submitted = 0

        def inputs(i: int) -> np.ndarray:
            nonlocal submitted
            # members i to i + ahead are started (in order); i's result leaves the pool here
            while submitted < min(n, i + 1 + ahead):
                futures[submitted] = pool.submit(transform, submitted)
                submitted += 1
            future = futures.pop(i, None)
            return transform(i) if future is None else future.result()

        try:
            yield inputs
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _iter_inputs(self, X: Any, y_trains: list[np.ndarray]):
        """Per member (index, model input x (1, train + test rows, F), y_train (1, train rows))
        (prediction without a train context)."""
        with self._test_inputs(X) as inputs:
            for i, y_train in enumerate(y_trains):
                x = np.concatenate([self.X_trains_[i], inputs(i)])
                x = torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
                y = torch.as_tensor(y_train, dtype=torch.float32, device=self.device).unsqueeze(0)
                yield i, x, y

    def _device_model(self) -> nn.Module:
        return self.model.to(self.device).eval()

    def _device_contexts(self) -> list[tuple[int, int, TrainContext]]:
        # the train contexts on `device`, as `_device_model` moves the network: setting `device`
        # after fit moves the estimator. The attention keys and values go to the dtype of this
        # device's forward (`_forward_mode`: the autocast dtype on CUDA, float32 on the CPU), so
        # a context fit on CUDA reads on the CPU, and a round trip keeps the fit's dtype and
        # device memory (`_fit_contexts`' budget). The moved contexts replace the fitted ones
        # (the old device's copy is released)
        cuda = self.device.type == "cuda"
        dtype = AUTOCAST_DTYPE if cuda else torch.float32
        self.contexts_ = [(a, b, c.to(self.device, dtype)) for a, b, c in self.contexts_]
        return self.contexts_

    @contextlib.contextmanager
    def _forward_mode(self, attention_pairs: int):
        # bfloat16 autocast on CUDA, as in training; no autograd; cuDNN attention only for large
        # attention (`cudnn_attention_pairs`, `attention_pairs` of this forward)
        cuda = self.device.type == "cuda"
        kernels = contextlib.nullcontext()
        if cuda and attention_pairs < self.cudnn_attention_pairs:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            kernels = sdpa_kernel(backends)
        with (
            torch.autocast(self.device.type, dtype=AUTOCAST_DTYPE, enabled=cuda),
            torch.inference_mode(),
            kernels,
        ):
            yield

    def _member_runs(self) -> list[tuple[int, int]]:
        """(start, stop) of the runs of consecutive members with the same input column count
        (the members a train context batch can hold)."""
        widths = [x.shape[1] for x in self.X_trains_]
        runs, start = [], 0
        for i in range(1, len(widths) + 1):
            if i == len(widths) or widths[i] != widths[start]:
                runs.append((start, i))
                start = i
        return runs

    def _context_budget(self) -> int:
        # device bytes all train contexts may take: `train_context_device_bytes`, and at most an
        # eighth of the GPU's memory (fit briefly holds two copies while stacking a run)
        budget = self.train_context_device_bytes
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            budget = min(budget, total // 8)
        return budget

    def _fit_contexts(self, y_trains: list[np.ndarray]) -> None:
        """Each member's train context (module docstring), kept per run of members with the same
        column count (`contexts_`: (start, stop, context of members start..stop-1)), or None when
        the model has none or they would not fit in `_context_budget`."""
        self.contexts_ = None
        model = self.model
        if not (self.train_context and getattr(model, "supports_train_context", False)):
            return
        n_train = self.X_trains_[0].shape[0]
        itemsize = 2 if self.device.type == "cuda" else 4  # bfloat16 autocast on CUDA
        classes = len(self.classes_) if self.task == "classification" else None
        need = sum(
            model.train_context_bytes(
                n_train, x.shape[1], classes=classes, attention_itemsize=itemsize
            )
            for x in self.X_trains_
        )
        if need > self._context_budget():
            return
        model = self._device_model()
        runs = []
        hold = getattr(model, "hold_host_state", None)
        with hold() if hold is not None else contextlib.nullcontext():
            for start, stop in self._member_runs():
                # members that stay within one unchunked forward go through the model together
                width = self.X_trains_[start].shape[1]
                step = max(1, model.inference_chunk_cells // max(1, n_train * width))
                parts = []
                for a in range(start, stop, step):
                    b = min(a + step, stop)
                    x = torch.as_tensor(
                        np.stack(self.X_trains_[a:b]), dtype=torch.float32, device=self.device
                    )
                    y = torch.as_tensor(
                        np.stack(y_trains[a:b]), dtype=torch.float32, device=self.device
                    )
                    y, extra = self._model_targets(y)
                    with self._forward_mode((b - a) * n_train * n_train):
                        parts.append(model.train_context(x, y, self.task, **extra))
                    del x, y, extra
                runs.append((start, stop, TrainContext.cat(parts)))
                del parts
        self.contexts_ = runs
        self.X_trains_ = None  # the contexts hold what prediction needs from the training rows

    def _iter_logits(self, X: Any, y_trains: list[np.ndarray]):
        """Per member, in member order: (index, test-row logits (T, outputs), float32)."""
        if getattr(self, "contexts_", None) is None:
            yield from self._iter_logits_joint(X, y_trains)
            return
        model = self._device_model()
        n_test = len(X)
        with self._test_inputs(X) as inputs:
            for start, stop, context in self._device_contexts():
                # members per forward: their test inputs and logits stay within
                # `predict_batch_bytes`
                per_member = n_test * (context.n_columns + PREDICT_OUTPUT_WIDTH) * 4
                step = max(1, min(stop - start, self.predict_batch_bytes // max(1, per_member)))
                for a in range(start, stop, step):
                    b = min(a + step, stop)
                    x = np.stack([inputs(i) for i in range(a, b)])
                    x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
                    with self._forward_mode((b - a) * n_test * context.n_train):
                        logits = model.forward_test(x, context.select(a - start, b - start)).float()
                    del x
                    # yielded outside autocast: the consumer's math (e.g. the regression mean
                    # matmul) runs in float32
                    for j in range(b - a):
                        yield a + j, logits[j]
                    del logits

    def test_representations(self, X: Any, layers: list[int]) -> list[torch.Tensor]:
        """Per member, in member order: the test rows' outputs after the row-ICL `layers` (in
        the order given), float32 (len(layers), T, icl_dim) on the device, what the member's
        forward reads before its head (`ColumnRowTransformer.test_representations`). Needs a model
        with `supports_train_context`. The train contexts kept at fit are read; without them
        (`train_context=False`, or contexts beyond `_context_budget`) each member's context is
        computed here from its training rows, one member at a time, as fit would have (the same
        values), and released after its rows."""
        model = self._device_model()
        if not getattr(model, "supports_train_context", False):
            raise ValueError("the model has no train context, so no test-row representation")
        if getattr(self, "contexts_", None) is None:
            contexts = (
                (i, i + 1, self._member_context(model, i)) for i in range(len(self.X_trains_))
            )
        else:
            contexts = iter(self._device_contexts())
        out = []
        with self._test_inputs(X) as inputs:
            for start, stop, context in contexts:
                for i in range(start, stop):
                    x = torch.as_tensor(inputs(i)[None], dtype=torch.float32, device=self.device)
                    one = context.select(i - start, i - start + 1)
                    with self._forward_mode(len(X) * context.n_train):
                        out.append(model.test_representations(x, one, layers)[:, 0])
                    del x, one
                del context
        return out

    def _member_context(self, model: nn.Module, i: int) -> TrainContext:
        # member i's train context as `_fit_contexts` computes it, in the dtype of this device's
        # forward (`_device_contexts`), for a prediction without kept contexts
        n_train = self.X_trains_[i].shape[0]
        x = torch.as_tensor(self.X_trains_[i][None], dtype=torch.float32, device=self.device)
        y = torch.as_tensor(self.y_trains_[i][None], dtype=torch.float32, device=self.device)
        y, extra = self._model_targets(y)
        hold = getattr(model, "hold_host_state", None)
        with hold() if hold is not None else contextlib.nullcontext():
            with self._forward_mode(n_train * n_train):
                context = TrainContext.cat([model.train_context(x, y, self.task, **extra)])
        dtype = AUTOCAST_DTYPE if self.device.type == "cuda" else torch.float32
        return context.to(self.device, dtype)

    def _iter_logits_joint(self, X: Any, y_trains: list[np.ndarray]):
        # prediction without a train context: per member, the training and test rows together
        model = self._device_model()
        kwargs = forward_kwargs(model, self.task)
        # member forwards reuse one large CPU buffer (the cell state of the interleaved
        # column_row_transformer), released after the last member (also on an exception)
        hold = getattr(model, "hold_host_state", None)
        with hold() if hold is not None else contextlib.nullcontext():
            for i, x, y in self._iter_inputs(X, y_trains):
                y, extra = self._model_targets(y)
                with self._forward_mode(x.shape[1] * y.shape[1]):
                    logits = model(x, y, **kwargs, **extra)[0].float()
                # yielded outside autocast: the consumer's math (e.g. the regression mean matmul)
                # runs in float32
                yield i, logits


class EnsembleClassifier(_Base):
    """Classification: shuffle the class indices per member, softmax the logits divided by a
    temperature, and average.

    More classes than model outputs (`config.n_out`, the number of label embeddings) are accepted
    only by a retrieval decoder model (one with a larger `max_classes_of`, column_row_transformer).
    The label embedding gets the shuffled index modulo `n_out` (its group), the decoder gets the
    shuffled index itself. The decoder averages the training rows' original-class one-hots with
    its attention weights, so every class gets a probability. Indices are shuffled per member, so
    the classes sharing an embedding differ between members. With 11 classes only one group has 2.
    (Our choice; the official TabPFN-3.5 learns 160 label embeddings and does not group them.)
    """

    task = "classification"

    def fit(self, X: Any, y: Any) -> EnsembleClassifier:
        rng = np.random.default_rng(self.random_state)
        y = self._fit_labels(y)
        return self.fit_members(X, y, self._default_members(rng, len(self.classes_)))

    def _default_members(self, rng: np.random.Generator, n_classes: int) -> list[Member]:
        return [
            Member(
                class_permutation=rng.permutation(n_classes),
                target_power=False,
                seed=int(rng.integers(0, 2**31 - 1)),
                **self._member_options(i),
            )
            for i in range(self.n_estimators)
        ]

    def _fit_labels(self, y: Any) -> np.ndarray:
        """Set the classes (`classes_`) and return the targets as indices starting at 0."""
        self.label_encoder_ = LabelEncoder()
        y = self.label_encoder_.fit_transform(np.asarray(y))
        self.classes_ = self.label_encoder_.classes_
        n_classes = len(self.classes_)
        if n_classes > max_classes_of(self.model):
            raise ValueError(
                f"{n_classes} classes exceed what the model accepts ({max_classes_of(self.model)})."
            )
        return y

    def _model_targets(self, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
        # with more classes than label embeddings: group index for the embedding, original index
        # for the decoder (class docstring)
        n_out, n_classes = self.model.config.n_out, len(self.classes_)
        if n_classes <= n_out:
            return y, {}
        return torch.remainder(y, n_out), {"y_classes": y, "n_classes": n_classes}

    def fit_members(self, X: Any, y: np.ndarray, members: list[Member]) -> EnsembleClassifier:
        """Fit with the given members. `y` holds `classes_` indices (after `_fit_labels`)."""
        y = np.asarray(y)
        self._draw_contexts(len(y), len(members), y)
        self._fit_members(X, members)
        # each member gets its context's targets as shuffled indices: original class c -> perm[c]
        self.y_trains_ = [
            m.class_permutation[self._member_rows(i, y)] for i, m in enumerate(members)
        ]
        self._fit_contexts(self.y_trains_)
        return self

    def member_logits(self, X: Any):
        """Per member (index, logits in the original class order (n, n_classes))."""
        n_classes = len(self.classes_)
        with contextlib.closing(self._iter_logits(X, self.y_trains_)) as members:
            for i, logits in members:
                perm = self.preprocessors_[i].member.class_permutation
                yield i, logits[:, :n_classes][:, perm]  # shuffled-index logits back to class order

    def predict_proba(self, X: Any) -> np.ndarray:
        with contextlib.closing(self.member_logits(X)) as members:
            probs = [
                torch.softmax(logits / self.softmax_temperature, dim=-1) for _, logits in members
            ]
        return torch.stack(probs).mean(0).cpu().numpy()

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _probs_on_borders(probs: torch.Tensor, frm: torch.Tensor, to: torch.Tensor) -> torch.Tensor:
    """Move bucket probabilities on borders `frm` onto borders `to` (uniform within a bucket)."""
    cdf = torch.cat([torch.zeros_like(probs[:, :1]), probs.cumsum(-1)], dim=-1)  # CDF on frm
    idx = (torch.searchsorted(frm, to) - 1).clamp(0, len(frm) - 2)
    width = (frm[idx + 1] - frm[idx]).clamp_min(1e-12)
    share = ((to - frm[idx]) / width).clamp(0, 1)
    at_to = cdf[:, idx] + probs[:, idx] * share
    at_to[:, to <= frm[0]] = 0.0
    at_to[:, to >= frm[-1]] = 1.0
    at_to[:, 0], at_to[:, -1] = 0.0, 1.0
    return (at_to[:, 1:] - at_to[:, :-1]).clamp_min(0)


def _clipped_inverse(
    transform: PowerTransformer, u_train: np.ndarray, z_train: np.ndarray | None = None
):
    """Inverse of the power transform, with values outside the training target range [lo, hi]
    set to its end values.

    The inverse is undefined beyond the right end for λ < 0 and beyond the left end for λ > 2, and
    arbitrarily steep near it, so extending it past the range (even linearly with the end slope)
    sends z into the thousands.

    With a λ far below 0 (about -14 on a target that is 95% zeros, about -19 on one with most
    values just above 0 and a long right tail) the training end itself lies at the edge of the
    domain up to rounding, and its inverse is NaN or inf. With the training targets `z_train` a
    non-finite value is set to the end of `z_train` on that side (the exact inverse of the end),
    and the rest is kept within [min z_train, max z_train]. Without them it behaves as before.
    """
    lo, hi = float(u_train.min()), float(u_train.max())

    def g(u: np.ndarray) -> np.ndarray:
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(-1, 1), lo, hi)
        with np.errstate(all="ignore"):
            z = transform.inverse_transform(u).ravel()
        if z_train is None:
            return z
        z_lo, z_hi = float(np.min(z_train)), float(np.max(z_train))
        end = np.where(u.ravel() > (lo + hi) / 2, z_hi, z_lo)
        return np.clip(np.where(np.isfinite(z), z, end), z_lo, z_hi)

    return g


def _bucket_values(borders: torch.Tensor, u_train: np.ndarray) -> np.ndarray:
    """The value of each bucket for the mean: inner buckets use their midpoint, the two tail
    buckets the ends of the training target range.

    Tail values are clipped inside the outermost borders (so a single extreme row does not set
    them).
    """
    b = borders.double().numpy()
    values = (b[1:] + b[:-1]) / 2
    values[0] = max(b[0], min(b[1], float(u_train.min())))
    values[-1] = min(b[-1], max(b[-2], float(u_train.max())))
    return values


class EnsembleRegressor(_Base):
    """Regression: bucket probabilities computed per member in its own space and averaged (module
    docstring). Half of the members apply a Yeo-Johnson power transform to the target."""

    task = "regression"

    def __init__(self, model: nn.Module, borders: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self.borders = borders.float().cpu()  # moved to the device only to compute; results on CPU

    def fit(self, X: Any, y: Any) -> EnsembleRegressor:
        rng = np.random.default_rng(self.random_state)
        return self.fit_members(X, y, self._default_members(rng))

    def _kind_index(self, i: int) -> int:
        # the target power runs off, off, on, on (`_default_members`), as long as the 4-kind cycle:
        # members 0, 1, 2, 3, 4, 5, 6, 7 take kinds 0, 1, 0, 1, 2, 3, 2, 3, so each kind gets
        # the plain and the power-transformed target once in 8 members
        return i % 2 + 2 * (i // 4)

    def _default_members(self, rng: np.random.Generator) -> list[Member]:
        return [
            Member(
                class_permutation=None,
                target_power=(i // 2) % 2 == 1,  # off, off, on, on, ...
                seed=int(rng.integers(0, 2**31 - 1)),
                **self._member_options(i),
            )
            for i in range(self.n_estimators)
        ]

    def fit_members(self, X: Any, y: Any, members: list[Member]) -> EnsembleRegressor:
        """Fit with the given members. `y` is in original units."""
        y = np.asarray(y, dtype=np.float64)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std()) + 1e-12
        z_all = (y - self.y_mean_) / self.y_std_
        self._draw_contexts(len(y), len(members), None)
        self._fit_members(X, members)
        b = self.borders.double().numpy()
        self.y_trains_, self.bucket_values_, self.border_maps_ = [], [], []
        for i, m in enumerate(members):
            z = self._member_rows(i, z_all)  # the member's context (all rows without a cap)
            u, values, border_map = z, _bucket_values(self.borders, z), None
            if m.target_power:
                transform = PowerTransformer(method="yeo-johnson", standardize=True)
                u = np.asarray(transform.fit_transform(z.reshape(-1, 1))).ravel()
                inverse = _clipped_inverse(transform, u, z)
                # bucket values and borders from member space to z space (the borders are used
                # by predict_distribution)
                values = np.clip(inverse(_bucket_values(self.borders, u)), b[0], b[-1])
                back = np.clip(np.maximum.accumulate(inverse(b)), b[0], b[-1])
                border_map = torch.as_tensor(back, dtype=torch.float32)
            self.y_trains_.append(u)
            self.bucket_values_.append(torch.as_tensor(values, dtype=torch.float32))
            self.border_maps_.append(border_map)
        self._fit_contexts(self.y_trains_)
        return self

    def predict_distribution(self, X: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """(bucket log probabilities (n, n_buckets), borders in original units (float64)).

        The mixture of the members moved onto the common borders. Its tails are the common
        borders' half-normal tails, so the mean of this distribution differs from `predict` (use
        `predict` for the mean). Borders are mapped to original units in float64: inner buckets
        are as narrow as 1e-6 in z, so with a large target mean and small spread several borders
        would collapse to one value in float32.
        """
        with contextlib.closing(self._member_probs(X)) as members:
            probs = [self._on_common_borders(i, p) for i, p in members]
        return self._mixture(probs)

    def predict(self, X: Any) -> np.ndarray:
        """Mean of the predictive distribution. The mean of the member mixture is the average of
        the member means, so each member uses its own bucket values (`bucket_values_`) without
        moving to the common borders."""
        with contextlib.closing(self._member_probs(X)) as members:
            return self._mean([self._member_mean(i, p) for i, p in members])

    def predict_full(self, X: Any) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """(the `predict` mean, the `predict_distribution` log probabilities and borders) from one
        forward pass. Distribution-quality evaluation
        (`tabsil_train.benchmarks.tabular.uncertainty`) uses the point prediction and the
        distribution together."""
        means, probs = [], []
        with contextlib.closing(self._member_probs(X)) as members:
            for i, p in members:
                means.append(self._member_mean(i, p))
                probs.append(self._on_common_borders(i, p))
        return (self._mean(means), *self._mixture(probs))

    def _member_probs(self, X: Any):
        """Per member (index, bucket probabilities in its own space): the quantile outputs turned
        into bucket probabilities on the borders, without a temperature (module docstring)."""
        with contextlib.closing(self._iter_logits(X, self.y_trains_)) as members:
            for i, logits in members:
                p = quantiles_to_bucket_probs(logits, self.borders)
                yield i, torch.softmax(p.clamp_min(1e-30).log(), dim=-1)

    def _member_mean(self, i: int, p: torch.Tensor) -> torch.Tensor:
        return p @ self.bucket_values_[i].to(p.device)

    def _mean(self, means: list[torch.Tensor]) -> np.ndarray:
        return torch.stack(means).mean(0).cpu().numpy() * self.y_std_ + self.y_mean_

    def _on_common_borders(self, i: int, p: torch.Tensor) -> torch.Tensor:
        if self.border_maps_[i] is None:
            return p
        # move the probabilities from the power-transformed borders mapped back to z space
        borders = self.borders.to(p.device)
        return _probs_on_borders(p, self.border_maps_[i].to(p.device), borders)

    def _mixture(self, probs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = torch.stack(probs).mean(0).clamp_min(1e-12).log().cpu()
        return log_probs, self.borders.double() * self.y_std_ + self.y_mean_
