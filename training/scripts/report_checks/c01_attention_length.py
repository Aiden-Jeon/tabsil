"""Appendices E.2 and E.3 of the technical report (its section 6.1 in short): what the temperature
a_h log n does to a softmax over n keys.

Setting (`tabsil.models.column_row_transformer.LogScale`): q and k are RMS-normalized, so the logit
of key i is tau(n) c_i with c_i = cos(q, k_i) in [-1, 1] and tau(n) = gamma log n,
gamma = a_h sqrt(d) (d = 64 per head). exp(tau c) = n^(gamma c).

1. Needle: k relevant keys at cosine c_r, n - k others at c_0, gap D = c_r - c_0. The mass on the
   relevant keys is 1 / (1 + (n - k) / k * n^(-gamma D)): for fixed k it goes to 1 if gamma D > 1
   and to 0 if gamma D < 1; for k = rho n it goes to 1 for every gamma D > 0. With a fixed
   temperature (no log n) it goes to 0 for fixed k and stays constant for k = rho n.
2. Independent Gaussian scores (a random-energy model): c_i ~ N(0, s^2). The effective number of
   keys n_eff = (sum w)^2 / sum w^2 is n exp(-(gamma s log n)^2) while gamma s log n is below
   sqrt(log n) (the second moment's own freezing point), and of order 1 beyond
   log n_c = 2 / (gamma s)^2, where the largest scores carry the sum.
3. Keys on a low-dimensional manifold (uniform on a sphere of dimension m, query at the pole): the
   kernel exp(tau cos) has bandwidth tau^(-1/2), n_eff grows like n tau^(-m/2): no freezing.

So whether a growing temperature starves the attention of keys depends on how the scores are
spread, which the report's probe measures on the real model. NumPy only; seconds on a CPU.

    uv run --no-project --with numpy python -I \
        training/scripts/report_checks/c01_attention_length.py
"""

from __future__ import annotations

import math

import numpy as np

D_HEAD = 64


def needle_mass(n: int, k: float, gamma_gap: float, log_scaled: bool = True, n0: int = 8293):
    """Softmax mass on k relevant keys whose logit gap to the n - k others is gamma_gap log n
    (or gamma_gap log n0 with a temperature fixed at n0)."""
    log_n = math.log(n) if log_scaled else math.log(n0)
    return 1.0 / (1.0 + (n - k) / k * math.exp(-gamma_gap * log_n))


def n_eff(logits: np.ndarray) -> float:
    s = logits - logits.max()
    w = np.exp(s)
    return float(w.sum() ** 2 / (w**2).sum())


def check_needle() -> None:
    rng = np.random.default_rng(0)
    print("1. needle: mass on the relevant keys")
    print("   n         k fixed=8, gD=0.8   gD=1.2   k=1% of n, gD=0.3   fixed temp, k=8, gD=1.2")
    rows = []
    for n in (1_000, 8_293, 50_000, 200_000, 1_000_000):
        a = needle_mass(n, 8, 0.8)
        b = needle_mass(n, 8, 1.2)
        c = needle_mass(n, 0.01 * n, 0.3)
        d = needle_mass(n, 8, 1.2, log_scaled=False)
        rows.append((a, b, c, d))
        print(f"   {n:>9,}   {a:.4f}              {b:.4f}   {c:.4f}              {d:.4f}")
        # the formula against a softmax built key by key
        logits = np.zeros(n)
        idx = rng.choice(n, 8, replace=False)
        logits[idx] = 1.2 * math.log(n)
        w = np.exp(logits - logits.max())
        assert abs(w[idx].sum() / w.sum() - b) < 1e-12
    a, b, c, d = (np.array(x) for x in zip(*rows, strict=True))
    assert np.all(np.diff(a) < 0) and np.all(np.diff(b) > 0)  # below / above gamma D = 1
    assert np.all(np.diff(c) > 0) and np.all(np.diff(d) < 0)
    # the temperatures of the 1.5 weights (row ICL mean 0.198, largest 0.722, first layer 0.056)
    for name, a_h in (
        ("mean row ICL head", 0.198),
        ("largest", 0.722),
        ("first layer mean", 0.056),
    ):
        gamma = a_h * math.sqrt(D_HEAD)
        print(
            f"   {name}: a_h {a_h}, gamma {gamma:.2f}, a fixed needle needs a cosine gap"
            f" > {1 / gamma:.2f}"
        )


def check_gaussian_scores() -> None:
    print("2. independent Gaussian scores: n_eff, simulated and n exp(-(gamma s log n)^2)")
    rng = np.random.default_rng(1)
    gs = 0.12  # gamma s: e.g. gamma 1.6 (a_h 0.2) and a cosine spread s of 0.075
    log_nc = 2 / gs**2
    print(
        f"   gamma s = {gs}: freezing at log n = {log_nc:.0f}; n_eff peaks at log n ="
        f" {1 / (2 * gs**2):.1f}"
    )
    print("   n           simulated   formula    n_eff / n")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        tau_s = gs * math.log(n)
        sims = [n_eff(tau_s * rng.standard_normal(n)) for _ in range(20)]
        formula = n * math.exp(-(tau_s**2))
        print(f"   {n:>9,}   {np.mean(sims):>9.0f}   {formula:>9.0f}  {np.mean(sims) / n:.3f}")
        assert tau_s**2 < math.log(n) / 2  # inside the regime where the formula holds
        assert abs(np.mean(sims) / formula - 1) < 0.05
    # a stronger temperature: gamma s = 0.6 puts the freezing point at log n = 5.6 (n = 260)
    gs = 0.6
    print(f"   gamma s = {gs}: freezing at log n = {2 / gs**2:.1f}")
    for n in (1_000, 100_000, 1_000_000):
        tau_s = gs * math.log(n)
        sims = [n_eff(tau_s * rng.standard_normal(n)) for _ in range(20)]
        print(
            f"   {n:>9,}   n_eff {np.mean(sims):.1f}  (unfrozen formula"
            f" {n * math.exp(-(tau_s**2)):.2e})"
        )
        assert np.mean(sims) < 10  # frozen: a handful of keys, whatever n
    # with a temperature fixed at its value for n0 keys, n_eff grows in proportion to n
    gs, n0 = 0.12, 8_293
    fixed = [
        np.mean([n_eff(gs * math.log(n0) * rng.standard_normal(n)) for _ in range(20)]) / n
        for n in (10_000, 100_000, 1_000_000)
    ]
    print(
        f"   fixed temperature (log n0, n0 = {n0:,}): n_eff / n ="
        f" {[round(float(x), 3) for x in fixed]}"
    )
    assert max(fixed) - min(fixed) < 0.02


def check_manifold() -> None:
    print("3. keys uniform on an m-sphere, query at the pole: n_eff against n tau^(-m/2)")
    rng = np.random.default_rng(2)
    gamma = 1.6
    for m in (2, 6):
        print(f"   m = {m}")
        ratios = []
        for n in (10_000, 100_000, 1_000_000):
            x = rng.standard_normal((n, m + 1))
            cos = x[:, 0] / np.linalg.norm(x, axis=1)
            tau = gamma * math.log(n)
            value = n_eff(tau * cos)
            ratios.append(value / (n * tau ** (-m / 2)))
            print(
                f"     n {n:>9,}  tau {tau:5.1f}  n_eff {value:>10.0f}  n_eff / (n tau^(-m/2)) ="
                f" {ratios[-1]:.3f}"
            )
        # the ratio settles to a constant (the kernel's normalization): no freezing
        assert abs(ratios[-1] / ratios[-2] - 1) < 0.15


if __name__ == "__main__":
    check_needle()
    check_gaussian_scores()
    check_manifold()
    print("ok")
