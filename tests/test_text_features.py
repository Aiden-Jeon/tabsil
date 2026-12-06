"""Text columns as numeric features (`tabsil.inference.text`, the ensembles' `text_features`
option), on a tiny randomized `ColumnRowTransformer`."""

import numpy as np
import pandas as pd
import pytest
import torch
from helpers import tiny_model

from tabsil.inference.text import TFIDF_COMPONENTS, TextFeatures, looks_like_text, text_columns
from tabsil.tasks.classification import TabSilClassifier
from tabsil.tasks.regression import TabSilRegressor

WORDS = "red blue green fast slow small large old new bright dark heavy light warm cold".split()


def _sentences(rng, n, words=WORDS, length=(3, 9)):
    return [" ".join(rng.choice(words, rng.integers(*length))) for _ in range(n)]


def _table(n=80, seed=0, text=True):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "color": rng.choice(["red", "blue", "green", None], n),  # a categorical string column
            "b": rng.normal(size=n),
        }
    )
    if text:
        df["note"] = pd.array(_sentences(rng, n), dtype="string")
        df.loc[[3, 7], "note"] = pd.NA
    y_class = (df["a"] + (df["color"] == "red") > 0).astype(int).to_numpy()
    return df, y_class, df["a"].to_numpy() + 0.1 * rng.normal(size=n)


def _estimators(**kwargs):
    return (
        TabSilClassifier(tiny_model(), **kwargs),
        TabSilRegressor(tiny_model(), torch.linspace(-4, 4, 33), **kwargs),
    )


@pytest.mark.parametrize("mode", ["tfidf", "drop"])
def test_tables_without_text_columns_predict_exactly_as_without_the_option(mode):
    # numeric columns and a short categorical string column: nothing is text, so the option does
    # not touch the table and the predictions are bit-identical
    df, y_class, y_value = _table(text=False)
    for numeric in (False, True):
        x = df[["a", "b"]].to_numpy() if numeric else df
        base_clf, base_reg = _estimators()
        clf, reg = _estimators(text_features=mode)
        base_clf.fit(x[:60], y_class[:60])
        clf.fit(x[:60], y_class[:60])
        assert clf.text_ is None and clf.text_columns_ == []
        assert np.array_equal(clf.predict_proba(x[60:]), base_clf.predict_proba(x[60:]))
        base_reg.fit(x[:60], y_value[:60])
        reg.fit(x[:60], y_value[:60])
        assert np.array_equal(reg.predict(x[60:]), base_reg.predict(x[60:]))
        base_mean, base_probs = base_reg.predict_full(x[60:])[:2]
        mean, probs = reg.predict_full(x[60:])[:2]
        assert np.array_equal(mean, base_mean) and torch.equal(probs, base_probs)


def test_text_columns_follow_tabarena_and_autogluon():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "marked": pd.array(rng.choice(["a", "b", "c"], n), dtype="string"),  # "string" dtype
            "sentences": np.array(_sentences(rng, n), dtype=object),  # object, many words
            "labels": np.array(rng.choice(["red car", "blue car", "green"], n), dtype=object),
            "codes": np.array([f"id{i}" for i in range(n)], dtype=object),  # unique, one word
            "category": pd.Categorical(_sentences(rng, n)),
            "flag": pd.array(rng.choice(["yes no maybe", "no yes maybe"], n), dtype="string"),
            "number": rng.normal(size=n),
        }
    )
    # the "string" column is text whatever its values; the object column with sentences is text;
    # few distinct labels (unique ratio 1.5%, but under 3 words) and one-word ids are not; a
    # categorical dtype never is; two distinct values become a boolean in AutoGluon
    assert text_columns(df) == [0, 1]
    assert text_columns(df, exclude=[1]) == [0]
    # an object array: the rule decides every column (the categorical sentences are text now)
    assert text_columns(df.to_numpy()) == [1, 4]
    assert looks_like_text(df["sentences"]) and not looks_like_text(df["labels"])
    assert not looks_like_text(pd.Series(["a few words here"] * 500 + ["other words in it"]))


def test_text_features_are_fitted_on_the_training_rows_only():
    df, y, _ = _table()
    clf = TabSilClassifier(tiny_model(), text_features="tfidf").fit(df[:60], y[:60])
    assert clf.text_columns_ == [3]
    tfidf = clf.text_.featurizers[0]
    vocabulary = dict(tfidf.vectorizer.vocabulary_)
    components = tfidf.svd.components_.copy()
    # the vocabulary is the n-grams of the training strings
    analyzer = tfidf.vectorizer.build_analyzer()
    assert set(vocabulary) == {g for s in df["note"][:60].dropna() for g in analyzer(s)}
    test = df[60:].copy()
    test["note"] = ["zebra quartz unseen words" for _ in range(len(test))]
    clf.predict_proba(test)
    assert tfidf.vectorizer.vocabulary_ == vocabulary  # prediction does not refit
    assert np.array_equal(tfidf.svd.components_, components)
    # a test row's text features depend on that row only
    one = clf.text_.transform(test.iloc[:1]).iloc[:, 3:].to_numpy(dtype=float)
    assert np.array_equal(one, clf.text_.transform(test).iloc[:1, 3:].to_numpy(dtype=float))
    assert np.allclose(clf.predict_proba(test.iloc[:1]), clf.predict_proba(test)[:1], atol=1e-6)


def test_missing_and_unseen_text_values():
    df, y, y_value = _table()
    features = TextFeatures("tfidf", [3]).fit(df[:60])
    assert features.n_features == TFIDF_COMPONENTS
    out = features.transform(df)
    assert out.shape == (80, 3 + TFIDF_COMPONENTS)
    text = out.iloc[:, 3:].to_numpy(dtype=float)
    assert np.isnan(text[[3, 7]]).all()  # a missing cell: every text column is missing
    assert np.isfinite(np.delete(text, [3, 7], axis=0)).all()
    unseen = df.iloc[[60]].assign(note=pd.array(["zebra"], dtype="string"))
    assert np.isfinite(features.transform(unseen).iloc[:, 3:].to_numpy(dtype=float)).all()
    # a text column without any value in the training rows gives no feature column (the rule
    # would not call it text: one distinct value)
    empty = df.assign(note=pd.array([pd.NA] * 60 + list(df["note"][60:]), dtype="string"))
    assert TextFeatures("tfidf", [3]).fit(empty[:60]).n_features == 0
    assert text_columns(empty[:60]) == []
    for estimator in _estimators(text_features="tfidf", text_features_indices=[3]):
        target = y if isinstance(estimator, TabSilClassifier) else y_value
        estimator.fit(empty[:60], target[:60])
        out = estimator.predict_proba(df[60:]) if target is y else estimator.predict(df[60:])
        assert np.isfinite(out).all()


def test_estimators_predict_with_text_features():
    df, y, y_value = _table()
    for mode in ("tfidf", "drop"):
        clf, reg = _estimators(text_features=mode)
        proba = clf.fit(df[:60], y[:60]).predict_proba(df[60:])
        assert proba.shape == (20, 2) and np.allclose(proba.sum(1), 1.0)
        assert np.isfinite(reg.fit(df[:60], y_value[:60]).predict(df[60:])).all()
    # dropping removes the text column; TF-IDF replaces it with its components (the last columns)
    assert clf.text_.n_features == 0 and clf.preprocessors_[0].cat_ix == [1]
    tfidf = TabSilClassifier(tiny_model(), text_features="tfidf").fit(df[:60], y[:60])
    assert tfidf.text_.n_features == TFIDF_COMPONENTS and tfidf.cat_ix_ == [1]


def test_text_features_leave_the_one_hot_choices_of_the_other_columns():
    # 3 columns, one of them categorical with 3 categories: 5 columns after one-hot, the cap. With
    # the 30 text columns counted, the one-hot block would revert to codes
    df, y, _ = _table()
    common = dict(max_one_hot_width=5)
    drop = TabSilClassifier(tiny_model(), text_features="drop", **common).fit(df[:60], y[:60])
    tfidf = TabSilClassifier(tiny_model(), text_features="tfidf", **common).fit(df[:60], y[:60])
    for a, b in zip(drop.preprocessors_, tfidf.preprocessors_, strict=True):
        assert a.one_hot_sizes == b.one_hot_sizes == {1: 3}


def test_explicit_text_columns_and_categorical_positions():
    df, y, _ = _table()
    df["tag"] = df["color"].fillna("none") + " tag"  # a short string column the rule leaves alone
    clf = TabSilClassifier(
        tiny_model(),
        text_features="tfidf",
        text_features_indices=[4, 3],
        categorical_features_indices=[1, 4],
    ).fit(df[:60], y[:60])
    assert clf.text_columns_ == [3, 4]
    # color stays categorical; the text column "tag" is no longer one
    assert clf.cat_ix_ == [1] and clf.text_.categorical([1, 4]) == [1]
    assert clf.predict_proba(df[60:]).shape == (20, 2)


def test_a_callable_encoder_embeds_each_distinct_string():
    df, y, _ = _table()
    calls = []

    def encoder(strings):
        calls.append(len(strings))
        return np.stack([[len(s), s.count(" ")] for s in strings]).astype(float)

    features = TextFeatures(encoder, [3]).fit(df[:60])
    assert features.n_features == 2
    out = features.transform(df[60:]).iloc[:, 3:].to_numpy(dtype=float)
    assert np.array_equal(out, [[len(s), s.count(" ")] for s in df["note"][60:]])
    assert calls[-1] == df["note"][60:].nunique()  # one call per distinct string
    clf = TabSilClassifier(tiny_model(), text_features=encoder).fit(df[:60], y[:60])
    assert clf.predict_proba(df[60:]).shape == (20, 2)
    with pytest.raises(ValueError, match="columns"):
        features.featurizers[0].encoder = lambda s: np.zeros((len(s), 5))
        features.transform(df[60:])
    with pytest.raises(ValueError, match="text_features"):
        TextFeatures("bag", [3])


def test_listing_a_string_column_as_categorical_or_not_predicts_the_same():
    # every non-numeric column becomes codes whether or not the caller lists it (the arena
    # harness leaves its text columns out of the list, `prepare_frame`)
    df, y, y_value = _table()
    listed, unlisted = (
        TabSilClassifier(tiny_model(), categorical_features_indices=c).fit(df[:60], y[:60])
        for c in ([1, 3], [1])
    )
    assert listed.cat_ix_ == unlisted.cat_ix_ == [1, 3]
    assert np.array_equal(listed.predict_proba(df[60:]), unlisted.predict_proba(df[60:]))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_text_features_with_per_member_contexts_are_fitted_on_every_training_row(task):
    # Both options on: the text features are fitted on every training row, like the categorical
    # encoder and the regression target normalization (the ensemble module docstring), and each
    # member's preprocessing and context take its own rows of the transformed table
    df, y_class, y_value = _table(n=120)
    y = y_class if task == "classification" else y_value
    kw = dict(
        text_features="tfidf", max_context_rows=30, context_sampling="per_member", n_estimators=4
    )
    if task == "classification":
        make = lambda **extra: TabSilClassifier(tiny_model(), **kw, **extra)  # noqa: E731
    else:
        borders = torch.linspace(-4, 4, 33)
        make = lambda **extra: TabSilRegressor(tiny_model(), borders, **kw, **extra)  # noqa: E731
    est = make().fit(df[:100], y[:100])
    assert est.text_columns_ == [3]
    tfidf = est.text_.featurizers[0]
    analyzer = tfidf.vectorizer.build_analyzer()
    every_row = {g for s in df["note"][:100].dropna() for g in analyzer(s)}
    assert set(tfidf.vectorizer.vocabulary_) == every_row
    alone = TextFeatures("tfidf", [3], seed=est.random_state).fit(df[:100])
    assert np.array_equal(alone.featurizers[0].svd.components_, tfidf.svd.components_)
    # 4 members x 30 rows over 100 training rows: each member its own 30, together every row
    assert all(len(rows) == 30 for rows in est.context_rows_)
    assert len(np.unique(np.concatenate(est.context_rows_))) == 100
    predict = "predict_proba" if task == "classification" else "predict"
    out = getattr(est, predict)(df[100:])
    assert np.isfinite(out).all()
    # the joint path (no train context) reads the same member contexts and text features
    joint = make(train_context=False).fit(df[:100], y[:100])
    np.testing.assert_allclose(getattr(joint, predict)(df[100:]), out, atol=1e-5)
