"""Graph SCM prior variants (prior axis): the `graph_scm` prior (`tabsil_train.priors.graph_scm`,
the v1 training data) with some of its options turned on, at fixed values. Each has its own
`prior_type` name (`tabsil_train.priors.PRIOR_TYPES`):

- `HICARD_MISSING` (`graph_scm_hicard_missing`): high-cardinality categorical columns and
  structured missing values
- `REALISM` (`graph_scm_realism`): `HICARD_MISSING` plus the realism parts of Kumo-Tabular's prior
  that TabSil's lacks
- `BASE_REALISM` (`graph_scm_base_realism`): the realism parts that Kumo-Tabular's prior has in
  every stage
- `HICARD_MISSING_NONTRIVIAL` (`graph_scm_hicard_missing_nontrivial`): `HICARD_MISSING` with
  near-deterministic tables drawn again
- `HICARD_MISSING_TAILS` (`graph_scm_hicard_missing_tails`): `HICARD_MISSING` with heavy-tailed
  regression targets in 20% of the tables

    TrainConfig(prior_type="graph_scm_hicard_missing")

A variant is a `Variant`: the options it fixes (`OPTIONS`) and what the training loop asks of a
registered prior (`make_prior`, `make_borders`, `check_config`, `MAX_CLASSES`), as the `graph_scm`
module provides them for its own name. The comment above each variant says why it has its values.
An experiment that changes the options or their values gets a new `Variant` here and its own name
in `PRIOR_TYPES`.
"""

from __future__ import annotations

import torch

from tabsil_train.priors import graph_scm
from tabsil_train.priors.graph_scm import GraphSCMPrior


class Variant:
    """The `graph_scm` prior with `options` at fixed values. `tabsil_train.priors.prior_module`
    gives this object for the variant's name; it is used like the `graph_scm` module."""

    MAX_CLASSES = graph_scm.MAX_CLASSES
    check_config = staticmethod(graph_scm.check_config)

    def __init__(self, options: dict) -> None:
        # The `GraphSCMPrior` options the variant fixes (logged as the `prior_options` run param)
        self.OPTIONS = options
        # The options that change y (the regression borders are drawn with them)
        self.TARGET_OPTIONS = {k: v for k, v in options.items() if k in graph_scm.TARGET_FIELDS}

    def make_prior(self, config, task: str, seed: int) -> GraphSCMPrior:
        """The `task` prior with the dataset sizes of the training config and `OPTIONS`."""
        return graph_scm.make_prior(config, task, seed, **self.OPTIONS)

    def make_borders(self, config, n_buckets: int, seed: int, n_jobs: int = 1) -> torch.Tensor:
        """Regression borders drawn from this prior's targets (`TARGET_OPTIONS`)."""
        return graph_scm.make_borders(config, n_buckets, seed, n_jobs, **self.TARGET_OPTIONS)


# ---------------------------------------------------------------------------
# graph_scm_hicard_missing
# ---------------------------------------------------------------------------
# Graph SCM prior with high-cardinality categorical columns and structured missing values
# (prior axis, `prior_type="graph_scm_hicard_missing"`).
#
# The `graph_scm` prior (`tabsil_train.priors.graph_scm`, the v1 training data) with two of its
# options turned on, at fixed values (`OPTIONS`):
#
# - `high_cardinality_prob` 0.1 (`transforms.HighCardinality`): 1-3 columns of 10% of the tables
#   become categorical columns with LogUniformInt(21, rows) categories, coded as inference codes
#   them. Kumo-Tabular recodes 5% of its tables (at least 201 categories), but its SCM already
#   makes columns with up to 200 categories, where the TabICL SCM stops at 9; 10% covers both
#   ranges
# - `structured_missing_prob` 0.2, `near_empty_missing_prob` 0.05, `latent_missing_prob` 0.03
#   (`transforms.StructuredMissing`): Kumo-Tabular's stage 2/3 values. With the v1 MCAR values
#   (30% of tables), about half of the tables have missing values, as in Seldon's prior
#
# Everything else (table sizes, classes, filters, MCAR) is the graph SCM prior's, and so are the
# regression borders: the options change only x.
HICARD_MISSING = Variant(
    {
        "high_cardinality_prob": 0.1,
        "structured_missing_prob": 0.2,
        "near_empty_missing_prob": 0.05,
        "latent_missing_prob": 0.03,
    }
)

# ---------------------------------------------------------------------------
# graph_scm_realism
# ---------------------------------------------------------------------------
# Graph SCM prior with the realism parts of Kumo-Tabular's prior that TabSil's lacks
# (prior axis, `prior_type="graph_scm_realism"`).
#
# It is `graph_scm_hicard_missing` (`HICARD_MISSING`, unchanged, so that the run that tests this
# prior can use the #14 stage 2 run as its control) plus, at Kumo-Tabular's rates
# (NVIDIA structured-data-models `train/kumo/tabular/prior.py` `make_prior`):
#
# - `corrected_num_converters`: dataset columns (and the regression target) can be
#   Kumaraswamy-warped, so skewed and bounded marginals appear. sdm warps the dataset value in
#   every stage
# - `corrected_cat_sizes`: the SCM's categorical columns get up to 200 categories instead of 9, as
#   sdm draws them (`max_cardinality=LogUniformInt(2, 200)`) in every stage
# - `correlate_prob` 0.3 (`transforms.CorrelateColumns`): sdm `correlated_block_prob`, every stage
# - `relabel_prob` 0.1 (`transforms.Relabel`): sdm `relabel_prob`, stages 2 and 3
# - `coarsen_prob` 0.1 (`transforms.Coarsen`): sdm `coarsen_prob`, stages 2 and 3
#
# Not included: sdm's count/distributional columns (`DistributionalMixtureConverter`; TabSil's
# nearest part is `noise_prob`), the trivial-table filter, the regression target tail warp (stage 3
# only), and the stage 3 row replay. The first two options and Relabel change y, so the
# regression borders are drawn with them (`make_borders`).
REALISM = Variant(
    {
        **HICARD_MISSING.OPTIONS,
        "corrected_num_converters": True,
        "corrected_cat_sizes": True,
        "correlate_prob": 0.3,
        "relabel_prob": 0.1,
        "coarsen_prob": 0.1,
    }
)

# ---------------------------------------------------------------------------
# graph_scm_base_realism
# ---------------------------------------------------------------------------
# Graph SCM prior with the realism parts that Kumo-Tabular's prior has in every stage
# (prior axis, `prior_type="graph_scm_base_realism"`).
#
# The `graph_scm` prior (the v1 training data) with the parts that Kumo-Tabular turns on in all
# three of its stages, at its stage-1 values (`OPTIONS`; NVIDIA structured-data-models
# `train/kumo/tabular/prior.py` `make_prior`, `loader.py` `PriorDataset`, and the stage-1 commands
# of `train/kumo/tabular/README.md`):
#
# - `corrected_num_converters`: dataset columns (and the regression target) can be
#   Kumaraswamy-warped (sdm `DistributionalMixtureConverter` warps the dataset value)
# - `corrected_cat_sizes`: categorical columns get up to 200 categories instead of 9 (sdm
#   `max_cardinality=LogUniformInt(2, 200)`)
# - `correlate_prob` 0.3 (`transforms.CorrelateColumns`): sdm `correlated_block_prob`. Columns with
#   at most 200 distinct values keep their values (`correlate_discrete_levels` 200), so that every
#   categorical column the SCM makes is kept categorical, as sdm keeps its categorical columns
# - `structured_missing_prob` 0.2 (`transforms.StructuredMissing`, MAR/MNAR in column groups): sdm
#   `structured_missingness_prob`. Kumo's near-empty and latent-factor missing values are stage 2
#   and 3 parts and stay off
# - random missing cells (`transforms.Missing`): 1% of the tables, each cell missing at a rate of
#   U(0.01, 0.08) (sdm `mcar_missingness_prob` 0.01, `MaskRandom(Uniform(0.01, 0.08))`). This
#   replaces the v1 values (30% of the tables at U(0, 0.3)), so the training config's
#   `missing_dataset_prob` is not used
# - `reject_trivial_prob` 1 (`generator.GraphSCM`): a table that an ExtraTrees probe predicts with
#   an OOB RMSE of at most 0.05 times the mean's is drawn again (sdm `should_drop` with the
#   loader's `keep_trivial_prob` 0 in stage 1; stages 2 and 3 keep half of them)
#
# Left out, as stage 2 and 3 parts of Kumo's prior: high-cardinality codes, near-empty columns,
# latent-factor missing values, relabeled targets, coarse values (`graph_scm_realism` has them).
# Not ported: noisy-measurement columns, per-table function preferences, argmax classes,
# heavy-tailed targets, row replay. Everything else is the graph SCM prior's: table sizes, the
# class count (`binary_prob`; Kumo draws 2-10 classes uniformly), `filter_unpredictable` (Kumo's
# `drop_unlearnable`, on in every stage).
#
# The column warp, the category sizes and the too-easy filter change y, so the regression borders
# are drawn with them (`TARGET_OPTIONS`).
BASE_REALISM = Variant(
    {
        "corrected_num_converters": True,
        "corrected_cat_sizes": True,
        "correlate_prob": 0.3,
        "correlate_discrete_levels": 200,
        "structured_missing_prob": 0.2,
        "missing_dataset_prob": 0.01,
        "min_missing_rate": 0.01,
        "max_missing_rate": 0.08,
        "reject_trivial_prob": 1.0,
    }
)

# ---------------------------------------------------------------------------
# graph_scm_hicard_missing_nontrivial
# ---------------------------------------------------------------------------
# `graph_scm_hicard_missing` without near-deterministic tables (prior axis,
# `prior_type="graph_scm_hicard_missing_nontrivial"`; `training/docs/rank1-training.md`, H1).
#
# `HICARD_MISSING` (unchanged, so that a stage-2 branch on it compares with item 2.1, the v1.2
# weights) plus `reject_trivial_prob` 1 (`generator.GraphSCM`): a table that the ExtraTrees probe
# of the dataset filter predicts with an OOB RMSE of at most 0.05 times the mean's is drawn again,
# for up to `generator.FILTER_ATTEMPTS` tries; after that the next table is accepted, so this is not
# a guarantee of zero such tables. A diagnostic proxy of that probe (its estimator and threshold on
# at most 3,000 permuted rows of each table, `scripts/rank1_training/prior_coverage.py`) flags 13%
# of the classification and 20% of the regression tables of `HICARD_MISSING` at stage-2 sizes, and
# none of the 23 classification and 25 regression tables of the development suite (fold 0's
# outer-train rows). The proxy sees other rows than this filter (which probes the raw table: every
# row, generation order), so how many tables the option redraws in training is not measured
# (`training/docs/rank1-training.md` §1.5). Kumo-Tabular draws such tables again in its stage 1
# (its loader's `keep_trivial_prob` 0) and keeps half in stages 2 and 3; 1 is its stage-1 value.
# The probe already runs for every table (`filter_unpredictable` is on in the recipe), so the
# option adds the redraws and no probe. The option changes y, so a run that draws its own
# regression borders draws them with it.
HICARD_MISSING_NONTRIVIAL = Variant({**HICARD_MISSING.OPTIONS, "reject_trivial_prob": 1.0})

# ---------------------------------------------------------------------------
# graph_scm_hicard_missing_tails
# ---------------------------------------------------------------------------
# `graph_scm_hicard_missing` with heavy-tailed regression targets (prior axis,
# `prior_type="graph_scm_hicard_missing_tails"`; `training/docs/rank1-training.md`, H2).
#
# `HICARD_MISSING` (unchanged, for the same comparison as above) plus `tail_warp_prob` 0.2
# (`transforms.WarpTargetTails`, Kumo-Tabular's stage-3 `--y-heavy-tail-prob`): with probability
# 0.2 per attempt a regression target gets sdm's random power or exponential warp and is then
# standardized with its train rows, as inference does (some power draws lighten the tails). The
# SCM clips targets at 4 sds, so without it 5.0% of the tables at stage-2 sizes reach 5 train-row
# sds and 0.5% reach 8 (with it 12% and 6%), against 32% and 20% of the development suite's
# regression targets. Classification tables are unchanged (the same tables, draw for draw). The
# option changes y, so the regression borders are drawn with it: a stage-2 run that starts from
# stage-1 weights needs `redraw_borders`, or it keeps the stage-1 borders, whose last bucket spans
# 4.2 to 22.6 sds (v1.2's).
HICARD_MISSING_TAILS = Variant({**HICARD_MISSING.OPTIONS, "tail_warp_prob": 0.2})

__all__ = [
    "BASE_REALISM",
    "HICARD_MISSING",
    "HICARD_MISSING_NONTRIVIAL",
    "HICARD_MISSING_TAILS",
    "REALISM",
    "Variant",
]
