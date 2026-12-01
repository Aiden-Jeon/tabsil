"""Tests of the rank-1 training hypotheses (`training/docs/rank1-training.md`): the heavy-tailed
regression targets (`WarpTargetTails`, `graph_scm_hicard_missing_tails`), the prior without
near-deterministic tables (`graph_scm_hicard_missing_nontrivial`), and `redraw_borders`."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from train_helpers import load_script, tabsil_smoke

from tabsil_train.priors import PRIOR_TYPES, prior_module
from tabsil_train.priors import graph_scm as P
from tabsil_train.priors.graph_scm.variants import (
    HICARD_MISSING,
    HICARD_MISSING_NONTRIVIAL,
    HICARD_MISSING_TAILS,
)
from tabsil_train.priors.pipeline import Group, Rng
from tabsil_train.priors.transforms import WarpTargetTails
from tabsil_train.priors.transforms import target as T
from tabsil_train.training.config import TrainConfig

SIZES = dict(min_rows=60, max_rows=120, log_uniform_rows=True, max_cells=120 * 12, max_features=12)
# for the tail statistics: with n train rows |z| is at most sqrt(n - 1), so tables need some rows
TAIL_SIZES = dict(
    min_rows=500,
    max_rows=500,
    min_train_fraction=0.8,
    max_train_fraction=0.8,
    max_cells=500 * 6,
    max_features=6,
)


def _config(prior_type, **changes):
    return replace(tabsil_smoke(), prior_type=prior_type, **{**SIZES, **changes})


def _group(y, n_train, n_features=3):
    y = torch.as_tensor(y, dtype=torch.float32)
    if y.ndim == 1:
        y = y[:, None]
    x = torch.randn(y.shape[0], y.shape[1], n_features)
    return Group(x, y, n_train, {})


def _excess_kurtosis(v):
    z = (v - v.mean()) / v.std()
    return float((z**4).mean() - 3)


# --- the warp itself --------------------------------------------------------------------------


def test_the_two_warps_are_sdms_formulas():
    v = torch.arange(-30, 31, dtype=torch.float64) / 10  # holds an exact 0
    exp = T.warp_tails(v, True, 9.0, 9.0, 0.7)
    assert torch.allclose(exp, v.sign() * torch.expm1(v.abs() * 0.7))
    power = T.warp_tails(v, False, 2.5, 0.3, 9.0)
    expected = torch.where(v >= 0, v.abs() ** 2.5, -(v.abs() ** 0.3))
    assert torch.allclose(power, expected)
    # the clip at +-100 (sdm `WarpTargetTails`)
    big = T.warp_tails(torch.tensor([-8.0, 8.0], dtype=torch.float64), True, 1, 1, 2.0)
    assert big.tolist() == [-T.WARP_CLIP, T.WARP_CLIP]
    # both keep the order of the rows and 0 at 0
    for out in (exp, power):
        assert (out.diff() >= 0).all() and out[30] == 0


def test_a_warped_target_is_scaled_with_its_train_rows_and_keeps_its_order():
    rng = np.random.default_rng(0)
    y = rng.normal(size=400)
    x_before = None
    for seed in range(20):
        group = _group(y, 300)
        x_before = group.x.clone()
        out = WarpTargetTails(1.0)(group, Rng.from_seed(seed))
        assert out is not None
        warped = out.y[:, 0].double()
        train = warped[:300]
        assert abs(float(train.mean())) < 1e-5
        assert abs(float(train.std(correction=0)) - 1.0) < 1e-5  # as inference standardizes
        assert torch.isfinite(warped).all()
        order = np.argsort(y, kind="stable")
        assert (np.diff(warped.numpy()[order]) >= -1e-6).all()  # the rows keep their order
        assert torch.equal(out.x, x_before)  # x is not touched
    # the same seed gives the same target
    a = WarpTargetTails(1.0)(_group(y, 300), Rng.from_seed(3)).y
    b = WarpTargetTails(1.0)(_group(y, 300), Rng.from_seed(3)).y
    assert torch.equal(a, b)


def test_the_warp_makes_the_tails_heavier_with_both_kinds():
    rng = np.random.default_rng(1)
    kurt_in, kurt_out, far, kinds = [], [], 0, set()
    for seed in range(200):
        y = rng.normal(size=500)
        r = Rng.from_seed(seed)
        out = WarpTargetTails(1.0)(_group(y, 400), r)
        if out is None:
            continue
        warped = out.y[:, 0].double()
        kurt_in.append(_excess_kurtosis(torch.as_tensor(y)))
        kurt_out.append(_excess_kurtosis(warped))
        far += float(warped[:400].abs().max()) > 5
        # the kind drawn for this dataset (the fifth number after the share draw)
        replay = Rng.from_seed(seed).numpy
        replay.random(), replay.random(), replay.random(), replay.random()
        kinds.add(bool(replay.random() < 0.5))
    assert kinds == {True, False}
    assert np.median(kurt_out) > np.median(kurt_in) + 1.0
    # most warped normal targets reach 5 train-row sds (a normal sample of 400 hardly ever does)
    assert far / len(kurt_out) > 0.4


def test_the_share_of_warped_targets_is_the_probability():
    rng = np.random.default_rng(2)
    y = torch.as_tensor(rng.normal(size=(200, 2000)), dtype=torch.float32)
    out = WarpTargetTails(0.2)(_group(y, 150), Rng.from_seed(0))
    changed = (out.y != y).any(0).float().mean().item()
    assert 0.17 < changed < 0.23


def test_a_narrow_train_spread_is_drawn_again():
    # the train rows nearly constant, the spread in the eval rows: the warped train-row sd is at
    # most a tenth of the all-row sd, so the group is dropped as `TrainRowTargetScale` drops it
    y = np.concatenate([np.full(100, 0.5) + 1e-4 * np.arange(100), np.linspace(-5, 5, 100)])
    assert WarpTargetTails(1.0)(_group(y, 100), Rng.from_seed(0)) is None
    with pytest.raises(ValueError):
        WarpTargetTails(1.5)
    with pytest.raises(ValueError):
        WarpTargetTails(0.2, min_train_std=-1)


# --- the two prior variants ----------------------------------------------------------------------


def test_the_variants_are_registered_on_top_of_hicard_missing():
    assert PRIOR_TYPES["graph_scm_hicard_missing_tails"].endswith(":HICARD_MISSING_TAILS")
    assert prior_module("graph_scm_hicard_missing_tails") is HICARD_MISSING_TAILS
    assert prior_module("graph_scm_hicard_missing_nontrivial") is HICARD_MISSING_NONTRIVIAL
    assert HICARD_MISSING_TAILS.OPTIONS == {**HICARD_MISSING.OPTIONS, "tail_warp_prob": 0.2}
    assert HICARD_MISSING_NONTRIVIAL.OPTIONS == {
        **HICARD_MISSING.OPTIONS,
        "reject_trivial_prob": 1.0,
    }
    # the options that change y are those the borders are drawn with
    assert HICARD_MISSING_TAILS.TARGET_OPTIONS == {"tail_warp_prob": 0.2}
    assert HICARD_MISSING_NONTRIVIAL.TARGET_OPTIONS == {"reject_trivial_prob": 1.0}
    from tabsil_train.training.loop import prior_options

    assert json.loads(prior_options("graph_scm_hicard_missing_tails")) == (
        HICARD_MISSING_TAILS.OPTIONS
    )


def test_the_default_prior_has_no_warp():
    for task in ("classification", "regression"):
        prior = _config("graph_scm").make_prior(task, seed=0)
        assert not any(isinstance(t, WarpTargetTails) for t in prior.pipeline.transforms)
        prior = _config("graph_scm_hicard_missing").make_prior(task, seed=0)
        assert not any(isinstance(t, WarpTargetTails) for t in prior.pipeline.transforms)


def test_the_tails_prior_warps_only_regression_targets():
    config = _config("graph_scm_hicard_missing_tails", filter_unpredictable=False)
    regression = config.make_prior("regression", seed=0)
    (warp,) = [t for t in regression.pipeline.transforms if isinstance(t, WarpTargetTails)]
    assert warp.prob == 0.2
    # classification tables are the tables of graph_scm_hicard_missing, draw for draw
    a = config.make_prior("classification", seed=4).sample_batch(4)
    b = replace(config, prior_type="graph_scm_hicard_missing").make_prior("classification", seed=4)
    b = b.sample_batch(4)
    assert torch.equal(a.y, b.y) and torch.equal(a.x.nan_to_num(-9), b.x.nan_to_num(-9))
    batch = regression.sample_batch(3)
    assert batch.x.shape[0] == 3 and torch.isfinite(batch.y).all()


def test_the_warp_takes_scm_targets_past_the_4_sd_clip():
    # paired: the same SCM tables with and without the warp. The SCM clips targets at 4 sds, so
    # few of them reach 5 train-row sds (with 400 train rows, |z| could reach sqrt(399)). sdm's
    # power warp lightens the tails as often as it makes them heavier, so not every warped target
    # gets there: about three times as many as without (measured 3 and 9 of 39 at seed 7)
    config = _config("graph_scm_hicard_missing", filter_unpredictable=False, **TAIL_SIZES)
    prior = config.make_prior("regression", seed=7)

    def far(y, n_train):
        y = y[:n_train].double()
        return float(((y - y.mean()) / y.std(correction=0)).abs().max()) > 5

    before, after, n = 0, 0, 0
    for seed in range(40):
        x, y = prior._one_dataset(*prior.sample_shape())
        n_train = int(0.8 * len(y))
        warped = WarpTargetTails(1.0)(
            Group(x[:, None], y[:, None], n_train, {}), Rng.from_seed(seed)
        )
        if warped is None:
            continue
        n += 1
        before += far(y, n_train)
        after += far(warped.y[:, 0], n_train)
    assert n >= 30 and after >= 2 * before and after >= before + 0.08 * n


def test_borders_follow_the_warped_targets():
    # every table warped against none, at the same sizes: the borders get buckets past 4 sds
    config = _config("graph_scm", border_datasets=30, filter_unpredictable=False, **TAIL_SIZES)
    warped = P.make_borders(config, 1000, seed=1, tail_warp_prob=1.0)
    plain = P.make_borders(config, 1000, seed=1)
    assert warped.shape == plain.shape == (1001,) and (warped.diff() > 0).all()
    assert int((warped.abs() > 4.0).sum()) > int((plain.abs() > 4.0).sum())
    assert float(warped.abs().max()) > 2 * float(plain.abs().max())
    # the variant passes its value to the border draw
    assert HICARD_MISSING_TAILS.TARGET_OPTIONS == {"tail_warp_prob": 0.2}


def test_the_nontrivial_prior_draws_too_easy_tables_again():
    config = _config("graph_scm_hicard_missing_nontrivial")
    for task in ("classification", "regression"):
        prior = config.make_prior(task, seed=0)
        generator = prior.pipeline.generator
        assert generator.reject_trivial_prob == 1.0 and generator.filters
        # with probability 1 every attempt is probed for both checks, from no extra stream
        assert generator._trivial_rng is None and generator.probe_config().remove_trivial_datasets
        assert generator.filter_unpredictable is config.filter_unpredictable
        probe = generator.probe_config()
        for _ in range(8):
            x, y = prior._one_dataset(*prior.sample_shape())
            assert not generator._should_filter(x, y, probe, is_classif=task == "classification")


# --- redraw_borders and a training smoke on the tails prior ------------------------------------


def _tiny_train_config(**changes):
    values = dict(
        filter_unpredictable=False,
        border_datasets=6,
        batch_size=4,
        micro_batch=4,
        min_rows=32,
        max_rows=32,
        max_features=4,
        max_cells=128,
        steps=2,
        warmup_steps=1,
        log_every=1,
        val_every=2,
        checkpoint_every=2,
        collapse_threshold=None,
    )
    return replace(tabsil_smoke(), **{**values, **changes})


def test_redraw_borders_draws_the_runs_own_borders(tmp_path):
    from tabsil_train.training.loop import train

    config = _tiny_train_config()
    train(config, tmp_path / "init", mlflow_log=False)
    init = tmp_path / "init" / "latest.pt"
    state = torch.load(init, weights_only=True)
    state["borders"] = torch.linspace(-1.0, 1.0, state["borders"].numel())  # marked borders
    torch.save(state, tmp_path / "marked.pt")
    marked = tmp_path / "marked.pt"

    kept = train(config, tmp_path / "kept", init_from=marked, mlflow_log=False)
    redrawn = train(
        replace(config, redraw_borders=True),
        tmp_path / "redrawn",
        init_from=marked,
        mlflow_log=False,
    )
    kept_borders = torch.load(kept["final_path"], weights_only=True)["borders"]
    redrawn_borders = torch.load(redrawn["final_path"], weights_only=True)["borders"]
    assert torch.equal(kept_borders, state["borders"])
    assert not torch.equal(redrawn_borders, state["borders"])
    assert (redrawn_borders.diff() > 0).all() and redrawn_borders.abs().max() > 1.0
    # a resumed run keeps its own borders whatever the option says
    resumed = train(
        replace(config, steps=3, redraw_borders=True),
        tmp_path / "resumed",
        resume_from=tmp_path / "kept" / "latest.pt",
        mlflow_log=False,
    )
    assert torch.equal(
        torch.load(resumed["final_path"], weights_only=True)["borders"], kept_borders
    )


def test_training_on_the_tails_prior_runs_with_finite_losses(tmp_path):
    from tabsil_train.training.loop import train

    config = _tiny_train_config(prior_type="graph_scm_hicard_missing_tails", steps=4)
    result = train(config, tmp_path, mlflow_log=False)
    losses = torch.tensor(result["history"]["train_loss"])
    assert torch.isfinite(losses).all()
    state = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert all(torch.isfinite(t).all() for t in state["model"].values() if t.is_floating_point())


def test_train_script_sets_redraw_borders(monkeypatch):
    for name in (
        "TABSIL_CONFIG_NAME",
        "TABSIL_STEPS",
        "TABSIL_REDRAW_BORDERS",
        "TABSIL_PRIOR_TYPE",
    ):
        monkeypatch.delenv(name, raising=False)
    script = load_script("scripts/train.py", "train_script_redraw")
    base = script.build_config(script.parse_args(["--config-name", "medium"]))
    assert base == TrainConfig.medium() and not base.redraw_borders
    args = ["--config-name", "medium", "--redraw-borders"]
    args += ["--prior-type", "graph_scm_hicard_missing_tails"]
    flag = script.build_config(script.parse_args(args))
    assert flag == replace(
        TrainConfig.medium(), redraw_borders=True, prior_type="graph_scm_hicard_missing_tails"
    )
    monkeypatch.setenv("TABSIL_REDRAW_BORDERS", "1")
    script = load_script("scripts/train.py", "train_script_redraw")
    assert script.build_config(script.parse_args(["--config-name", "medium"])).redraw_borders


def test_the_graph_scm_option_reaches_make_prior_and_make_borders():
    config = _config("graph_scm", filter_unpredictable=False, border_datasets=4)
    prior = P.make_prior(config, "regression", 0, tail_warp_prob=0.5)
    assert any(isinstance(t, WarpTargetTails) and t.prob == 0.5 for t in prior.pipeline.transforms)
    borders = P.make_borders(config, 20, seed=1, tail_warp_prob=0.5)
    assert borders.shape == (21,) and (borders.diff() > 0).all()


def test_swap_borders_keeps_the_weights_of_one_and_the_borders_of_the_other(tmp_path):
    from train_helpers import tiny_checkpoint, tiny_model

    from tabsil.models import load_checkpoint, save_checkpoint

    script = load_script("scripts/rank1_training/swap_borders.py", "swap_borders_script")
    a = tiny_checkpoint(tmp_path / "a.pt", seed=0)
    b = tmp_path / "b.pt"
    save_checkpoint(b, tiny_model(1), torch.linspace(-30.0, 30.0, 33))
    script.main(["--weights", str(a), "--borders", str(b), "--out", str(tmp_path / "out.pt")])
    model, borders = load_checkpoint(tmp_path / "out.pt")
    original, _ = load_checkpoint(a)
    assert torch.equal(borders, torch.linspace(-30.0, 30.0, 33))
    for (name, p), q in zip(
        model.state_dict().items(), original.state_dict().values(), strict=True
    ):
        assert torch.equal(p, q), name
    state = torch.load(a, weights_only=True)
    state["borders"] = None
    with pytest.raises(ValueError, match="no regression borders"):
        script.swap(torch.load(b, weights_only=True), state)
