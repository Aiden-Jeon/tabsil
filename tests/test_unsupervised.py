"""TabSilUnsupervised: conditional distributions, chain-rule log density, outlier score (tiny
randomized model on the CPU)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from helpers import tiny_model

from tabsil.tasks import unsupervised
from tabsil.tasks.unsupervised import (
    EMBEDDING_FOLDS,
    EMBEDDING_HALVES,
    EMBEDDING_MIN_ROWS,
    PROBABILITY_FLOOR,
    CategoricalConditional,
    NumericConditional,
    TabSilUnsupervised,
    _knn,
    _layer_scores,
    _nearest,
    _standardized,
    column_orders,
    infer_categorical,
)

BORDERS = torch.linspace(-4, 4, 33)


def _model(**kwargs) -> TabSilUnsupervised:
    return TabSilUnsupervised(tiny_model(), BORDERS, n_estimators=2, **kwargs)


def _table(n: int = 60, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n)
    b = a + 0.1 * rng.standard_normal(n)
    c = rng.integers(0, 3, n).astype(float) * 0.5  # categorical: 3 values, 20 rows each
    return np.column_stack([a, b, c])


def test_infer_categorical_rule():
    x = _table()
    assert infer_categorical(x) == [2]
    # 3 values but only 20 rows: 20 / 3 <= 10 rows per value -> numeric
    assert infer_categorical(x[:20]) == []


def test_column_orders_distinct_and_all_when_few():
    orders = column_orders(4, 10, 0)
    assert len(orders) == len(set(orders)) == 10
    assert all(sorted(o) == [0, 1, 2, 3] for o in orders)
    assert column_orders(4, 10, 0) == orders
    assert len(column_orders(3, 10, 0)) == 6  # 3! <= 10: every order


def test_shapes_and_determinism():
    x = _table()
    model = _model(n_permutations=3).fit(x[:40])
    assert model.categorical_ == [2]
    log_p = model.log_density(x[40:])
    assert log_p.shape == (20,) and np.isfinite(log_p).all()
    np.testing.assert_array_equal(model.outlier_score(x[40:], method="density"), -log_p)
    again = _model(n_permutations=3).fit(x[:40]).log_density(x[40:])
    np.testing.assert_array_equal(again, log_p)


def test_log_density_is_log_mean_over_orders_of_chain_rule():
    x = _table()
    model = _model(n_permutations=2).fit(x[:40])
    per_order, orders = model.log_density_per_order(x[40:])
    assert len(orders) == 2
    for k, order in enumerate(orders):
        chain = sum(
            model.conditional(x[40:], j, order[:i]).log_prob(x[40:, j]) for i, j in enumerate(order)
        )
        np.testing.assert_allclose(per_order[k], chain)
    expected = np.log(np.exp(per_order).mean(0))
    np.testing.assert_allclose(model.log_density(x[40:]), expected)


def test_conditional_kinds():
    x = _table()
    model = _model().fit(x[:40])
    cat = model.conditional(x[40:], 2, [0, 1])
    assert isinstance(cat, CategoricalConditional)
    np.testing.assert_array_equal(cat.classes, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(cat.proba.sum(1), 1.0, atol=1e-5)
    num = model.conditional(x[40:], 0, [2])
    assert isinstance(num, NumericConditional)
    assert num.log_probs.shape == (20, len(BORDERS) - 1)
    # the borders are in the column's original units: z borders x std + mean of the context
    y = x[:40, 0]
    np.testing.assert_allclose(
        num.borders, BORDERS.double().numpy() * y.std() + y.mean(), atol=1e-5
    )
    # order of the conditioning columns does not matter (evaluated in index order)
    np.testing.assert_array_equal(
        model.conditional(x[40:], 0, [2, 1]).log_prob(x[40:, 0]),
        model.conditional(x[40:], 0, [1, 2]).log_prob(x[40:, 0]),
    )
    with pytest.raises(ValueError, match="among the given"):
        model.conditional(x[40:], 0, [0])


def test_numeric_density_is_bucket_probability_over_width():
    borders = np.array([0.0, 1.0, 1.0, 3.0])  # a zero-width bucket at 1
    log_probs = np.log(np.array([[0.5, 0.0 + 1e-30, 0.5]] * 5))
    cond = NumericConditional(log_probs, borders)
    out = cond.log_prob(np.array([0.5, 1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(out[:4], np.log([0.5, 0.25, 0.25, 0.25]))
    assert out[4] == pytest.approx(np.log(PROBABILITY_FLOOR / 2.0))  # beyond the borders
    assert cond.log_prob(np.array([np.nan] * 5))[0] == 0.0  # missing: integrated out


def test_categorical_unseen_value_gets_floor():
    cond = CategoricalConditional(np.array([[0.2, 0.8]] * 3), np.array([0.0, 1.0]))
    out = cond.log_prob(np.array([1.0, 0.5, np.nan]))
    np.testing.assert_allclose(out, [np.log(0.8), np.log(PROBABILITY_FLOOR), 0.0])


def test_obvious_outliers_score_highest():
    rng = np.random.default_rng(1)
    n = 80
    a = rng.standard_normal(n)
    inliers = np.column_stack([a, a + 0.1 * rng.standard_normal(n)])
    model = _model(n_permutations=2).fit(inliers[:60])
    test = np.vstack([inliers[60:], [[8.0, 8.0], [-8.0, 8.0]]])
    scores = model.outlier_score(test, method="density")
    assert scores[-2:].min() > scores[:-2].max()


def test_unseen_category_is_an_outlier():
    x = _table(n=80)
    model = _model(n_permutations=2).fit(x[:60])
    test = x[60:].copy()
    test[0, 2] = 0.25  # not a value of the categorical column
    scores = model.outlier_score(test, method="density")
    assert scores.argmax() == 0


def test_missing_values():
    x = _table()
    x_fit = x[:40].copy()
    x_fit[[0, 5], 1] = np.nan
    model = _model(n_permutations=2).fit(x_fit)
    test = x[40:].copy()
    test[0, 0] = np.nan
    log_p = model.log_density(test)
    assert np.isfinite(log_p).all()


def test_constant_column_and_checks():
    x = _table()
    x[:, 2] = 1.0
    model = _model(n_permutations=2).fit(x[:40])
    cond = model.conditional(x[40:], 2, [0])
    np.testing.assert_array_equal(cond.log_prob(x[40:, 2]), 0.0)
    with pytest.raises(ValueError, match="columns"):
        model.log_density(x[40:, :2])
    with pytest.raises(RuntimeError, match="fit"):
        _model().log_density(x)
    with pytest.raises(ValueError, match="borders"):
        TabSilUnsupervised(tiny_model())


def test_estimators_get_the_large_table_default_and_the_callers_context_arguments():
    model = _model()
    assert model._estimator(False, []).max_context_rows == 50_000
    assert model._estimator(True, []).max_context_rows == 50_000
    assert model._estimator(True, []).context_threshold == 200_000
    model = _model(max_context_rows=None)
    assert model._estimator(False, []).max_context_rows is None
    assert model._estimator(True, []).max_context_rows is None


def test_small_context_score_is_the_mean_over_small_contexts():
    # `outlier_score(context_rows=m)`: minus the mean of the log densities of `n_contexts` models
    # fit on m random rows each, with one column order and `context_estimators` members
    x = _table()
    model = _model(n_permutations=3, random_state=5).fit(x[:40])
    logs = model.context_log_densities(x[40:], 16, n_contexts=3, context_estimators=1)
    assert logs.shape == (3, 20) and np.isfinite(logs).all()
    rng = np.random.default_rng([5, 16])
    for b in range(3):
        rows = np.sort(rng.choice(40, 16, replace=False))
        one = TabSilUnsupervised(
            tiny_model(),
            BORDERS,
            n_permutations=1,
            n_estimators=1,
            categorical_features=[2],
            random_state=5 + 1000 * (b + 1),
        )
        np.testing.assert_allclose(logs[b], one.fit(x[:40][rows]).log_density(x[40:]), rtol=1e-6)
    score = model.outlier_score(x[40:], context_rows=16, n_contexts=3, context_estimators=1)
    np.testing.assert_allclose(score, -logs.mean(0))
    # context_rows means the density; contexts of at least the fit rows use them all
    np.testing.assert_allclose(
        model.outlier_score(
            x[40:], method="density", context_rows=16, n_contexts=3, context_estimators=1
        ),
        score,
    )
    np.testing.assert_array_equal(
        model.outlier_score(x[40:], method="density"), -model.log_density(x[40:])
    )
    whole = model.context_log_densities(x[40:], 40, n_contexts=2, context_estimators=1)
    fit_all = TabSilUnsupervised(
        tiny_model(), BORDERS, n_permutations=1, n_estimators=1, random_state=1005
    ).fit(x[:40])
    np.testing.assert_allclose(whole[0], fit_all.log_density(x[40:]), rtol=1e-6)
    with pytest.raises(ValueError, match="context_rows"):
        model.outlier_score(x[40:], context_rows=0)


# --- the default outlier score: kNN in the row representation ------------------------------


def _fitted_classifier(x: np.ndarray):
    from tabsil.tasks.classification import TabSilClassifier

    labels = np.arange(len(x)) % 2
    return TabSilClassifier(tiny_model(), n_estimators=2, random_state=0).fit(x, labels)


def test_test_representations_are_forward_tests_rows():
    """Through every row-ICL layer and the head, the representation path gives `forward_test`'s
    logits; the ensemble's representations are the model's, member by member; a query row's
    representation does not depend on the other query rows."""
    x = _table()
    clf = _fitted_classifier(x[:40])
    model = clf._device_model()
    n = len(model.icl_layers)
    with clf._test_inputs(x[40:]) as inputs:
        ((start, stop, context),) = clf._device_contexts()
        xt = torch.as_tensor(np.stack([inputs(i) for i in range(start, stop)]), dtype=torch.float32)
    with torch.inference_mode():
        kept, last = model._test_icl(xt, context, list(range(n)))
        head = model.pre_head[context.task](model.icl_norm(last))
        ours = model.heads[context.task].from_keys(
            head, context.decoder_keys, context.labels, context.n_train
        )
        torch.testing.assert_close(ours, model.forward_test(xt, context), rtol=0, atol=0)
        reps = model.test_representations(xt, context, [n - 1])
    torch.testing.assert_close(reps[0], last.float(), rtol=0, atol=0)
    per_member = clf.test_representations(x[40:], [n - 1])
    assert len(per_member) == 2 and per_member[0].shape == (1, 20, model.config.icl_dim)
    torch.testing.assert_close(per_member[1][0], reps[0, 1], rtol=1e-6, atol=1e-6)
    alone = clf.test_representations(x[43:44], [n - 1])
    torch.testing.assert_close(alone[0][0], per_member[0][0, 3:4], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="row-ICL layers"):
        model.test_representations(xt, context, [n])


def test_default_outlier_score_is_the_embedding_score():
    x = _table()
    model = _model(random_state=3).fit(x[:40])
    s = model.outlier_score(x[40:])
    assert s.shape == (20,) and np.isfinite(s).all()
    np.testing.assert_array_equal(s, model.embedding_scores(x[40:]))
    np.testing.assert_array_equal(s, model.outlier_score(x[40:], method="embedding"))
    again = _model(random_state=3).fit(x[:40]).outlier_score(x[40:])
    np.testing.assert_array_equal(again, s)
    plain = model.embedding_scores(x[40:], form="plain", neighbours=5)
    assert plain.shape == (20,) and np.isfinite(plain).all()
    with pytest.raises(ValueError, match="method"):
        model.outlier_score(x[40:], method="knn")
    with pytest.raises(ValueError, match="context_rows"):
        model.outlier_score(x[40:], method="embedding", context_rows=16)
    for kwargs in (
        {"n_contexts": 4},
        {"context_estimators": 1},
        {"method": "density", "n_contexts": 4},
    ):
        with pytest.raises(ValueError, match="options of context_rows"):
            model.outlier_score(x[40:], **kwargs)
    with pytest.raises(ValueError, match="form"):
        model.embedding_scores(x[40:], form="full")


def test_embedding_score_fits_one_member_per_fold_and_view(monkeypatch):
    """Three fits per view (the scored rows, then each of the two folds), six views, one member
    each, whatever `n_estimators`."""
    from tabsil.tasks import classification

    fits = []
    original = classification.TabSilClassifier.fit

    def fit(self, X, y):
        fits.append((self.n_estimators, X.shape))
        return original(self, X, y)

    monkeypatch.setattr(classification.TabSilClassifier, "fit", fit)
    x = _table()
    _model().fit(x[:40]).embedding_scores(x[40:])
    assert len(fits) == (EMBEDDING_HALVES + 1) * (1 + EMBEDDING_FOLDS)
    assert {m for m, _ in fits} == {1}
    # the scored rows' context: the 40 fit rows and 40 synthetic rows; a fold's: 20 and 40
    assert {shape[0] for _, shape in fits} == {80, 60}


def test_knn_scores_rank_a_far_row_highest():
    g = torch.Generator().manual_seed(0)
    E_ref = torch.randn(3, 50, 8, generator=g)
    E_test = torch.randn(3, 10, 8, generator=g)
    E_test[:, 7] += 20.0
    for w in (None, torch.rand(50, generator=g) + 0.5):
        s_test, s_ref = _layer_scores(E_ref, E_test, 5, w)
        assert s_test.shape == (3, 10) and s_ref.shape == (3, 50)
        assert (s_test.argmax(1) == 7).all()
        assert int(_standardized(s_test, s_ref).argmax()) == 7
    D = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    dist, idx = torch.topk(D, 2, dim=1, largest=False)
    w = torch.tensor([1.0, 0.5, 2.0])
    torch.testing.assert_close(_knn(dist, idx, w), torch.tensor([2.5, 1.5]))
    _, s_ref = _layer_scores(torch.tensor([[[0.0], [1.0], [3.0]]]), torch.zeros(1, 1, 1), 1)
    torch.testing.assert_close(s_ref[0], torch.tensor([1.0, 1.0, 2.0]))  # itself left out


def test_nearest_in_blocks_is_the_whole_computation(monkeypatch):
    """Distances in blocks of rows (`EMBEDDING_DISTANCE_CELLS`) and the scored rows' chunks
    (`EMBEDDING_QUERY_ROWS`) give the same neighbours and scores within float rounding (a block
    of a few rows can take another matrix-product kernel); below the bounds nothing changes."""
    g = torch.Generator().manual_seed(1)
    R, Q = torch.randn(40, 6, generator=g), torch.randn(9, 6, generator=g)
    whole = [_nearest(Q, R, 5), _nearest(R, R, 5, own=True)]
    x = _table()
    s = _model(random_state=2).fit(x[:40]).outlier_score(x[40:])
    monkeypatch.setattr(unsupervised, "EMBEDDING_DISTANCE_CELLS", 100)
    monkeypatch.setattr(unsupervised, "EMBEDDING_QUERY_ROWS", 3)
    for (d, i), (d2, i2) in zip(
        whole, [_nearest(Q, R, 5), _nearest(R, R, 5, own=True)], strict=True
    ):
        torch.testing.assert_close(d2, d, rtol=1e-6, atol=1e-6)
        assert torch.equal(i2, i)
    assert not (whole[1][1] == torch.arange(40)[:, None]).any()  # a row is not its own neighbour
    chunked = _model(random_state=2).fit(x[:40]).outlier_score(x[40:])
    np.testing.assert_allclose(chunked, s, rtol=1e-5, atol=1e-5)


def test_representations_without_a_kept_context_are_the_kept_ones():
    """`train_context=False` (or contexts above the budget): the context is computed at
    prediction, with the same values; the default score is the same."""
    from tabsil.tasks.classification import TabSilClassifier

    x = _table()
    labels = np.arange(40) % 2
    kept = TabSilClassifier(tiny_model(), n_estimators=2, random_state=0).fit(x[:40], labels)
    none = TabSilClassifier(tiny_model(), n_estimators=2, random_state=0, train_context=False)
    none.fit(x[:40], labels)
    assert kept.contexts_ is not None and none.contexts_ is None
    for a, b in zip(
        kept.test_representations(x[40:], [0, 1]),
        none.test_representations(x[40:], [0, 1]),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    s = _model(random_state=1).fit(x[:40]).outlier_score(x[40:])
    t = _model(random_state=1, train_context=False).fit(x[:40]).outlier_score(x[40:])
    np.testing.assert_array_equal(s, t)


def test_test_representations_layer_order_zero_rows_and_checks():
    x = _table()
    clf = _fitted_classifier(x[:40])
    model = clf._device_model()
    both = clf.test_representations(x[40:], [0, 1])[0]
    swapped = clf.test_representations(x[40:], [1, 0])[0]
    torch.testing.assert_close(swapped, both.flip(0), rtol=0, atol=0)  # in the order given
    assert clf.test_representations(x[40:], [1, 1])[0].shape[0] == 2
    with clf._test_inputs(x[40:]) as inputs:
        ((start, stop, context),) = clf._device_contexts()
        xt = torch.as_tensor(np.stack([inputs(i) for i in range(start, stop)]), dtype=torch.float32)
    with torch.inference_mode():
        empty = model.test_representations(xt[:, :0], context, [0, 1])
        assert empty.shape == (2, 2, 0, model.config.icl_dim)
        with pytest.raises(ValueError, match="empty"):
            model.test_representations(xt, context, [])


def test_embedding_score_checks_its_inputs():
    x = _table()
    for n in range(1, EMBEDDING_MIN_ROWS):
        with pytest.raises(ValueError, match="at least"):
            _model().fit(x[:n]).outlier_score(x[40:])
    assert np.isfinite(_model().fit(x[:EMBEDDING_MIN_ROWS]).outlier_score(x[40:])).all()
    y = x[:40].copy()
    y[:, 1] = np.nan
    with pytest.raises(ValueError, match="column 1 has no observed value"):
        _model().fit(y).outlier_score(x[40:])
    y = x[:40].copy()
    y[3, 0] = np.inf
    with pytest.raises(ValueError, match="column 0 of the fit rows"):
        _model().fit(y).outlier_score(x[40:])
    t = x[40:].copy()
    t[2, 2] = -np.inf
    with pytest.raises(ValueError, match="column 2 of the scored rows"):
        _model().fit(x[:40]).outlier_score(t)


def test_identical_fit_rows_get_a_floor_of_spread_and_a_warning():
    c = np.ones((20, 3))
    model = _model().fit(c)
    with pytest.warns(UserWarning, match="almost no spread"):
        s = model.outlier_score(np.vstack([c[:2], [[1.0, 1.0, 5.0]]]))
    assert np.isfinite(s).all() and s[2] > s[:2].max()


def test_embedding_score_ranks_far_rows_highest_given_the_representation(monkeypatch):
    """Everything after the representation (views, synthetic rows, folds, cleaning weights,
    standardization, the sum over views) on a representation that is the rows themselves: far
    scored rows rank highest, and the fit rows' anomalies get lower weights. The representation
    itself is `forward_test`'s path (`test_test_representations_are_forward_tests_rows`)."""
    from tabsil.tasks import classification

    def rows(self, X, layers):
        return [torch.as_tensor(np.nan_to_num(X), dtype=torch.float32).expand(len(layers), -1, -1)]

    monkeypatch.setattr(classification.TabSilClassifier, "test_representations", rows)
    rng = np.random.default_rng(0)
    fit = rng.standard_normal((80, 4))
    fit[:3] += 6.0  # three anomalies in the context
    test = np.vstack([rng.standard_normal((20, 4)), [[8.0, 8.0, 8.0, 8.0], [-7.0, 6.0, -7.0, 6.0]]])
    model = _model().fit(fit)
    for form in ("zen", "plain"):
        s = model.embedding_scores(test, form=form)
        assert s[-2:].min() > s[:-2].max(), form
    weights = {}

    def knn(dist, idx, w):
        if w is not None:
            weights["w"] = w
        return original(dist, idx, w)

    original = unsupervised._knn
    monkeypatch.setattr(unsupervised, "_knn", knn)
    model.embedding_scores(test)
    w = weights["w"]
    assert w[:3].max() < w[3:].min()
