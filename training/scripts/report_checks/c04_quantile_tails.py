"""Appendix D.4 of the technical report: what 999 quantiles keep of a predictive distribution.

`tabsil.models.quantile_distribution.quantiles_to_bucket_probs` takes the CDF as linear between
the quantiles q_1 .. q_999 (levels k / 1000) and puts the mass outside q_1 and q_999 (0.001 each)
into the buckets that hold them. So the distribution the estimators read has no mass beyond the
outermost quantiles, whatever the model learned.

1. The mean: with exact quantiles of a lognormal target, the mean of that distribution misses
   E[(Y - q_999)^+] at the top; as a share of the mean it is 0.5% at sigma 1 and 7% at sigma 2.
2. The CRPS of the truncated distribution against the exact one: the excess is below 1e-3 of the
   CRPS for a normal target, so the pinball loss of training (a quadrature of the CRPS over the
   same levels) cannot see the tails either.
3. The log score: an observation beyond q_999 has density 0 under the truncated distribution;
   this happens with probability 0.002 for a calibrated model, and the bucket floor the
   estimators add (1e-12 per bucket, 1e-30 before the member softmax) sets its value.

    uv run --no-project --with numpy --with scipy python -I \
        training/scripts/report_checks/c04_quantile_tails.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

LEVELS = np.arange(1, 1000) / 1000


def truncated_mean(q: np.ndarray) -> float:
    """Mean of the distribution with a CDF linear between the quantiles and the mass outside the
    outermost quantiles placed at them."""
    mid = (q[1:] + q[:-1]) / 2
    return float(mid.sum() / 1000 + 0.001 * (q[0] + q[-1]))


def check_mean() -> None:
    print("1. mean of a lognormal target read from its exact 999 quantiles")
    for sigma in (0.5, 1.0, 1.5, 2.0):
        dist = stats.lognorm(s=sigma)
        got, true = truncated_mean(dist.ppf(LEVELS)), dist.mean()
        top = dist.ppf(0.999)
        missing = true * stats.norm.cdf(sigma - stats.norm.ppf(0.999)) - top * 0.001
        print(
            f"   sigma {sigma}: mean {true:8.3f}, read {got:8.3f}"
            f" ({100 * (got / true - 1):+.2f}%), E[(Y - q999)+] / mean ="
            f" {100 * missing / true:.2f}%, q999 at z = {(top - true) / dist.std():.1f}"
        )
        assert got < true and abs((true - got) - missing) < 0.15 * missing + 2e-3 * true
    heavy = stats.lognorm(s=2.0)
    assert heavy.mean() - truncated_mean(heavy.ppf(LEVELS)) > 0.05 * heavy.mean()


def crps_from_quantiles(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2 x the mean pinball loss over the 999 levels (the training loss, as a CRPS quadrature)."""
    diff = y[:, None] - q[None, :]
    return 2 * np.maximum(LEVELS * diff, (LEVELS - 1) * diff).mean(1)


def check_crps() -> None:
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200_000)
    q = stats.norm.ppf(LEVELS)
    exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)
    quad = crps_from_quantiles(q, y)
    print("2. normal target: mean CRPS exact, from 999 quantiles, relative difference")
    print(f"   {exact.mean():.5f}  {quad.mean():.5f}  {quad.mean() / exact.mean() - 1:+.2e}")
    assert abs(quad.mean() / exact.mean() - 1) < 2e-3
    tail = np.abs(y) > stats.norm.ppf(0.999)
    print(f"   observations beyond the outermost quantiles: {tail.mean():.4f} (0.002 expected)")
    assert abs(tail.mean() - 0.002) < 5e-4


if __name__ == "__main__":
    check_mean()
    check_crps()
    print("ok")
