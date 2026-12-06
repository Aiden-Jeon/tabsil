"""Numeric features from text columns (an inference option of the ensembles, off by default).

Without this option a text column is one more categorical column: its strings become ordinal
codes (`tabsil.inference.preprocessing.to_numeric`), so free text, where almost every value is
new, reaches the model as a near-unique code. With `text_features` set on `EnsembleClassifier` /
`EnsembleRegressor`, each text column is replaced by numeric columns fitted on the training rows
(`TextFeatures`) before the members' preprocessing, so the members see them as ordinary numeric
columns:

- `"tfidf"`: TF-IDF of character 3- and 4-grams within word boundaries, reduced to
  `TFIDF_COMPONENTS` columns with a truncated SVD fitted on the training rows. The settings are
  skrub's `StringEncoder` defaults, the string encoder of the STRABLE benchmark's TF-IDF board
- `"drop"`: the text columns are removed
- a callable `encoder(strings) -> array (n, d)`: an embedding of each distinct string (for example
  a sentence-transformers model's `encode`). The same `d` for every call

Missing cells give missing values in every column of their text column. A string not seen in the
training rows is transformed like any other (its n-grams that are in the vocabulary count). A
test row's text features depend on that row only, so predictions stay inductive.

Which columns are text (`text_columns`) follows TabArena's preprocessing: a column with pandas'
`"string"` dtype (the curated TabArena and BeyondArena tables mark their text columns with it),
or an `object` column (or pandas 3's default `str` dtype) that AutoGluon's type inference calls
text (`looks_like_text`); categorical, numeric, boolean and datetime columns never are, and
neither is a column with at most two distinct values (AutoGluon encodes it as a boolean).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

TEXT_FEATURES = ("drop", "tfidf")  # named options; a callable encoder is the third kind
TFIDF_COMPONENTS = 30
TFIDF_NGRAMS = (3, 4)
# AutoGluon's text rule (`looks_like_text`): rows sampled, unique ratio, words per distinct value
TEXT_SAMPLE_ROWS = 5000
TEXT_MIN_UNIQUE_RATIO = 0.01
TEXT_MIN_WORDS = 3


def looks_like_text(values: pd.Series) -> bool:
    """AutoGluon's rule for an `object` column holding text: in at most `TEXT_SAMPLE_ROWS` rows
    (sampled with seed 0), more than 1% of the rows are distinct values (missing counts as one),
    and the distinct values have at least 3 words on average.

    Reimplements AutoGluon's `autogluon.common.features.infer_types.check_if_nlp_feature`
    (Apache-2.0; see NOTICE), without its dtype check."""
    if len(values) > TEXT_SAMPLE_ROWS:
        values = values.sample(n=TEXT_SAMPLE_ROWS, random_state=0)
    if not len(values):
        return False
    unique = values.unique()
    if len(unique) / len(values) <= TEXT_MIN_UNIQUE_RATIO:
        return False
    words = pd.Series(unique.astype(str)).str.split().str.len().mean()
    return bool(words >= TEXT_MIN_WORDS)


def text_columns(X: Any, exclude: list[int] | None = None) -> list[int]:
    """Positions of the text columns of `X` (module docstring), skipping the positions in
    `exclude` (the columns the caller marked categorical)."""
    df = pd.DataFrame(X)
    skip = set(exclude or [])
    out = []
    for i, dtype in enumerate(df.dtypes):
        if i in skip or isinstance(dtype, pd.CategoricalDtype):
            continue
        # pandas' "string" dtype is text, as in TabArena; pandas 3's default "str" dtype (also a
        # StringDtype) and object columns are text when they look like it
        marked = "string" in str(dtype)
        if not (marked or pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype)):
            continue
        column = df.iloc[:, i]
        if column.nunique(dropna=False) <= 2:
            continue
        if marked or looks_like_text(column):
            out.append(i)
    return out


def _strings(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(the non-missing cells as str, a mask of where they are)."""
    present = column.notna().to_numpy()
    return column[present].astype(str).to_numpy(dtype=object), present


class _Tfidf:
    """One column's TF-IDF of character n-grams and truncated SVD, fitted on training strings."""

    def __init__(self, strings: np.ndarray, n_components: int, seed: int) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=TFIDF_NGRAMS, dtype=np.float32
        )
        counts = self.vectorizer.fit_transform(strings)
        self.svd = None
        # more n-grams and rows than components: reduce; otherwise keep the TF-IDF columns
        k = min(n_components, counts.shape[0], counts.shape[1])
        if counts.shape[1] > n_components and k >= 1:
            self.svd = TruncatedSVD(n_components=k, random_state=seed % 2**32).fit(counts)
        self.width = k if self.svd is not None else counts.shape[1]

    def __call__(self, strings: np.ndarray) -> np.ndarray:
        counts = self.vectorizer.transform(strings)
        if self.svd is None:
            return counts.toarray().astype(np.float64)
        return np.asarray(self.svd.transform(counts), dtype=np.float64)


class _Encoder:
    """A caller's embedding of distinct strings (module docstring), width fixed at fit."""

    def __init__(self, encoder: Callable, strings: np.ndarray) -> None:
        self.encoder = encoder
        self.width = (
            self._encode(np.unique(strings.astype(str))[:1]).shape[1] if len(strings) else 0
        )

    def _encode(self, unique: np.ndarray) -> np.ndarray:
        out = np.asarray(self.encoder(unique), dtype=np.float64)
        if out.ndim != 2 or out.shape[0] != len(unique):
            raise ValueError(
                f"the text encoder returned shape {out.shape} for {len(unique)} strings"
            )
        return out

    def __call__(self, strings: np.ndarray) -> np.ndarray:
        unique, inverse = np.unique(strings.astype(str), return_inverse=True)
        out = self._encode(unique)
        if out.shape[1] != self.width:
            raise ValueError(f"the text encoder returned {out.shape[1]} columns, not {self.width}")
        return out[inverse.reshape(-1)]


class TextFeatures:
    """Replace the text columns of a table with numeric columns (module docstring), fitted on the
    training rows only.

    `transform(X)` returns the other columns in their order, then each text column's features in
    column order; `categorical(indices)` maps the caller's categorical positions into that frame,
    and `n_features` is the number of text feature columns (they are the last ones)."""

    def __init__(
        self,
        mode: str | Callable,
        columns: list[int],
        *,
        n_components: int = TFIDF_COMPONENTS,
        seed: int = 0,
    ) -> None:
        if not callable(mode) and mode not in TEXT_FEATURES:
            raise ValueError(f"text_features is one of {TEXT_FEATURES} or a callable: {mode}")
        self.mode = mode
        self.columns = sorted(columns)
        self.n_components = n_components
        self.seed = seed

    def fit(self, X: Any) -> TextFeatures:
        df = pd.DataFrame(X).reset_index(drop=True)
        self.n_columns_in = df.shape[1]
        self.featurizers = []
        for i in self.columns:
            strings, _ = _strings(df.iloc[:, i])
            self.featurizers.append(self._fit_column(strings))
        self.n_features = sum(f.width for f in self.featurizers if f is not None)
        return self

    def _fit_column(self, strings: np.ndarray):
        if self.mode == "drop" or not len(strings):
            return None  # no column: dropped, or no training value to learn from
        if callable(self.mode):
            return _Encoder(self.mode, strings)
        try:
            return _Tfidf(strings, self.n_components, self.seed)
        except ValueError:  # no n-gram in the training strings (empty vocabulary)
            return None

    def categorical(self, indices: list[int] | None) -> list[int] | None:
        """The caller's categorical column positions in the transformed frame (text columns
        among them are no longer categorical)."""
        if indices is None:
            return None
        kept = [i for i in range(self.n_columns_in) if i not in set(self.columns)]
        position = {i: j for j, i in enumerate(kept)}
        return [position[i] for i in indices if i in position]

    def transform(self, X: Any) -> pd.DataFrame:
        df = pd.DataFrame(X).reset_index(drop=True)
        if df.shape[1] != self.n_columns_in:
            raise ValueError(f"expected {self.n_columns_in} columns, got {df.shape[1]}")
        text = set(self.columns)
        out = df.iloc[:, [i for i in range(df.shape[1]) if i not in text]]
        blocks = []
        for i, f in zip(self.columns, self.featurizers, strict=True):
            if f is None:
                continue
            strings, present = _strings(df.iloc[:, i])
            block = np.full((len(df), f.width), np.nan)
            if len(strings):
                block[present] = f(strings)
            blocks.append(block)
        if not blocks:
            return out
        # positional column names, so the feature columns cannot collide with the others
        out = out.set_axis(range(out.shape[1]), axis=1)
        features = pd.DataFrame(
            np.concatenate(blocks, axis=1),
            columns=range(out.shape[1], out.shape[1] + self.n_features),
        )
        return pd.concat([out, features], axis=1)
