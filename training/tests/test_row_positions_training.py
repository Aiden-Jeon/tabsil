"""Row ICL positions in training (`TrainConfig.icl_row_positions`): the sorted-split tables the
prior marks as ordered, the share prior of the forecasting study (`graph_scm_sorted_mix`), the
flags through the batches, and a run with positions started from weights without them."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from train_helpers import tabsil_smoke

from tabsil import models as registry
from tabsil_train import recipe
from tabsil_train.priors import graph_scm as P
from tabsil_train.priors import prior_module
from tabsil_train.priors.pipeline import Group, Rng
from tabsil_train.priors.transforms import SortedSplit
from tabsil_train.priors.transforms import tasks as T
from tabsil_train.training.data import PriorBatches
from tabsil_train.training.loop import check_checkpoint, train

SIZES = dict(min_rows=80, max_rows=160, log_uniform_rows=True, max_cells=160 * 12, max_features=12)
GATE = "attention.position_gate"


def _plain_sorted_split(group: Group, rng: Rng, transform: SortedSplit) -> Group | None:
    """`SortedSplit.__call__` without the flags: the tables must be the same."""
    r = rng.numpy
    xs, ys = [], []
    for d in range(group.y.shape[1]):
        x, y = group.x[:, d], group.y[:, d]
        if r.random() < transform.prob:
            out = T.sorted_split(
                x.double().numpy(), y.double().numpy(), group.n_train, r,
                transform.index_prob, transform.target_prob,
            )  # fmt: skip
            if out is None:
                return None
            x, y = torch.as_tensor(out[0], dtype=x.dtype), torch.as_tensor(out[1], dtype=y.dtype)
        xs.append(x)
        ys.append(y)
    return group.with_tensors(torch.stack(xs, 1), torch.stack(ys, 1))


def test_sorted_split_marks_the_tables_it_orders_and_draws_the_same_tables():
    torch.manual_seed(0)
    x = torch.randn(100, 6, 3)
    x[:, 5] = torch.randint(0, 2, (100, 3)).float()  # binary columns only: nothing to order by
    group = Group(x, torch.randn(100, 6), 70, {})
    transform = SortedSplit(0.5)
    out = transform(group, Rng.from_seed(3))
    ref = _plain_sorted_split(group, Rng.from_seed(3), transform)
    assert out.x.equal(ref.x) and out.y.equal(ref.y)
    changed = [not out.x[:, d].equal(group.x[:, d]) for d in range(6)]
    assert out.ordered.tolist() == changed
    assert not out.ordered[5]
    assert group.ordered is None and not group.ordered_flags().any()


def test_batches_carry_the_flags():
    probe = P.GraphSCMPrior(
        "regression", seed=1, sorted_split_prob=1.0, missing_dataset_prob=0.0, **SIZES
    )
    batch = probe.sample_batch(4)
    assert (
        batch.ordered is not None
        and batch.ordered.shape == (4,)
        and batch.ordered.dtype == torch.bool
    )
    plain = P.GraphSCMPrior("regression", seed=1, missing_dataset_prob=0.0, **SIZES)
    assert plain.sample_batch(4).ordered is None


def test_the_share_prior_of_the_forecasting_study():
    mix = prior_module("graph_scm_sorted_mix")
    base = prior_module("graph_scm_hicard_missing").OPTIONS
    assert mix.OPTIONS == {**base, "sorted_split_prob": 0.5}
    assert mix.TARGET_OPTIONS == {}  # the borders are the base prior's
    config = replace(recipe.curriculum(2), **SIZES)
    regression = mix.make_prior(config, "regression", 5)
    marked = []
    for _ in range(60):
        batch = regression.sample_batch(1)
        marked.append(bool(batch.ordered is not None and batch.ordered.any()))
    assert 10 <= sum(marked) <= 50  # about half of the regression tables
    # classification tables are ordinary: no outlier tables, nothing marked
    classification = mix.make_prior(config, "classification", 5)
    batch = classification.sample_batch(2)
    assert batch.ordered is None or not batch.ordered.any()


def test_prior_batches_yield_the_flags():
    config = replace(tabsil_smoke(), prior_type="graph_scm_task_probe", micro_batch=2, **SIZES)
    x, y, n_train, ordered = next(iter(PriorBatches(config, "regression", seed=(0,))))
    assert ordered.shape == (x.shape[0],) and ordered.dtype == torch.bool
    x, y, n_train, ordered = next(iter(PriorBatches(config, "classification", seed=(0,))))
    assert not ordered.any()


def _small(**changes):
    return replace(
        tabsil_smoke(),
        filter_unpredictable=False,
        border_datasets=6,
        batch_size=4,
        micro_batch=4,
        min_rows=64,
        max_rows=64,
        max_features=4,
        max_cells=256,
        warmup_steps=1,
        log_every=1,
        val_every=4,
        checkpoint_every=4,
        collapse_threshold=None,
        **changes,
    )


def test_a_run_with_positions_starts_from_weights_without_them(tmp_path):
    plain = _small(steps=2)
    train(plain, tmp_path / "a", mlflow_log=False)
    final = tmp_path / "a" / "final.pt"
    state = torch.load(final, weights_only=True)
    positioned = _small(steps=4, prior_type="graph_scm_task_probe", icl_row_positions=True)
    check_checkpoint(state, positioned, "init_from")  # allowed: the gates start at 0
    # a resumed run must keep the structure it was saved with
    with pytest.raises(ValueError, match="icl_row_positions"):
        check_checkpoint(state, positioned, "resume_from")
    result = train(positioned, tmp_path / "b", init_from=final, mlflow_log=False)
    assert np.isfinite(result["history"]["train_loss"]).all()
    model, _ = registry.load_checkpoint(result["final_path"])
    assert model.config.icl_row_positions
    gates = [float(p) for name, p in model.named_parameters() if name.endswith(GATE)]
    assert len(gates) == model.config.nlayers and any(g != 0 for g in gates)
    # every weight of the source is in the new model, which adds only the gates
    source, _ = registry.load_checkpoint(final)
    added = set(model.state_dict()) - set(source.state_dict())
    assert set(source.state_dict()) <= set(model.state_dict())
    assert added and all(name.endswith(GATE) for name in added)


@pytest.fixture
def script(monkeypatch):
    import os

    from train_helpers import load_script

    for name in [name for name in os.environ if name.startswith("TABSIL_")]:
        monkeypatch.delenv(name)
    return load_script("scripts/train.py", "train_script_row_positions")


def test_the_script_takes_positions_on_init_and_keeps_them_on_resume(script):
    from tabsil_train.hub import run_architecture

    plain = run_architecture({})  # a source run without positions (1.5's)
    assert plain["icl_row_positions"] is False
    args = script.parse_args(
        ["--config-name", "stage2", "--init-run-id", "x", "--icl-row-positions"]
    )
    assert script.build_config(args, plain).icl_row_positions
    # a resumed run keeps its positions without the flag, and cannot gain them
    resumed = {**plain, "icl_row_positions": True}
    args = script.parse_args(["--config-name", "stage2", "--resume-run-id", "x"])
    assert script.build_config(args, resumed).icl_row_positions
    args = script.parse_args(
        ["--config-name", "stage2", "--resume-run-id", "x", "--icl-row-positions"]
    )
    with pytest.raises(SystemExit, match="off in the resumed run"):
        script.build_config(args, plain)
    args = script.parse_args(["--config-name", "stage2", "--resume-run-id", "x"])
    assert not script.build_config(args, plain).icl_row_positions
