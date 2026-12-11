import pytest
import torch

from tabsil_train.priors.base import PriorBatch
from tabsil_train.priors.panel import MixedPanelPrior, draw_panel
from tabsil_train.training.losses import panel_loss


@pytest.mark.parametrize("width", [1, 3, 6, 100])
def test_panel_roles_replay_and_scalar_budget(width):
    panel = draw_panel(3, 24, 16, width, seed=9, ordinal=7)
    same = draw_panel(3, 24, 16, width, seed=9, ordinal=7)
    torch.testing.assert_close(panel.visible, same.visible, equal_nan=True)
    assert torch.isnan(panel.visible[:, 16:, : panel.target_count + panel.past_count]).all()
    assert torch.isfinite(panel.visible[:, 16:, panel.target_count + panel.past_count :]).all()
    assert panel.origins.unique(dim=0).shape[0] == 3
    assert list(panel.case_origins(4)) == list(range(1, 13))
    assert not panel.case_origins(16)
    assert panel.coupled.shape == panel.lags.shape == (3, panel.target_count)
    before = panel.scalar_batch()
    assert before.x.shape[-1] <= width and before.y.shape == (3, 24)
    panel.labels += 999
    after = panel.scalar_batch()
    torch.testing.assert_close(before.x, after.x, equal_nan=True)
    torch.testing.assert_close(before.y_train, after.y_train)
    assert (after.y_eval > before.y_eval).all()


def test_replaced_draws_stay_in_ordinary_order():
    class Tables:
        def __init__(self):
            self.i = 0

        def sample_batch(self, size):
            self.i += 1
            return PriorBatch(torch.full((size, 16, 4), self.i), torch.zeros(size, 16), 8)

    m = MixedPanelPrior(Tables(), 11)
    for i in range(4):
        batch = m.sample_batch(2)
        if i % 2:
            assert batch.panel is not None
            assert batch.panel.origins[0, 1] == i
        else:
            assert batch.panel is None
            assert (batch.x == i + 1).all()


def test_panel_loss_equal_weights_and_missing_gradients():
    y = torch.tensor([[1.0, float("nan"), float("nan")], [3.0, 3.0, 3.0]])
    q = torch.zeros(2, 3, 3, requires_grad=True)
    value = panel_loss(q, y)
    torch.testing.assert_close(value, torch.tensor(1.0))
    value.backward()
    assert q.grad[0, 1:].count_nonzero() == 0


def test_regression_microbatches_follow_the_optimizer_update_after_resume():
    from itertools import islice
    from types import SimpleNamespace

    from tabsil_train.training.data import PriorBatches

    class Tables:
        def sample_batch(self, size):
            return PriorBatch(torch.zeros(size, 16, 4), torch.zeros(size, 16), 8)

    config = SimpleNamespace(
        micro_batch=2,
        tasks=("classification", "regression"),
        prior_type="graph_scm_panel_mix",
        make_prior=lambda task, seed: MixedPanelPrior(Tables(), seed),
    )
    batches = PriorBatches(config, "regression", seed=(11, 2, 0, 1), accumulation=2, from_step=2)
    first = list(islice(iter(batches), 4))
    replay = list(islice(iter(batches), 4))
    assert [len(b) for b in first] == [4, 4, 3, 3]
    for actual, expected in zip(first, replay, strict=True):
        torch.testing.assert_close(actual[0], expected[0], equal_nan=True)
        torch.testing.assert_close(actual[1], expected[1])
