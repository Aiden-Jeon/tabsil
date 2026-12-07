"""Appendix D.7 of the technical report: an ensemble of M members whose contexts are m of N rows.

Each member's prediction is f(S_i) + e_i: S_i its context rows, e_i what the member adds itself
(column order, transforms). Two ways to draw the contexts:

- shared: one subset S for every member. The mean over members is f(S) + mean(e): the subsample's
  variance is not averaged, only the members' own
- per member: M disjoint subsets (M m <= N). For a linear smoother (the prediction is a mean of
  the context's targets) the average of the M members is the smoother on all M m rows

1. The sample mean, exactly: Var(shared) = s^2 / m (1 - m / N), Var(per member) =
   s^2 / (M m) (1 - M m / N); simulated to check the two formulas.
2. A local estimator (k nearest neighbours in one dimension), where a member's bias depends on its
   own context size: the average of M members with m rows each has the variance of M m rows and
   the bias of m rows. So per-member contexts recover the variance part of what a context of M m
   rows would give, and none of its bias part.

    uv run --no-project --with numpy python -I \
        training/scripts/report_checks/c02_context_sampling.py
"""

from __future__ import annotations

import numpy as np


def check_sample_mean() -> None:
    rng = np.random.default_rng(0)
    n_rows, m, members, reps = 20_000, 1_000, 8, 4_000
    y = rng.standard_normal(n_rows)
    y = (y - y.mean()) / y.std()  # population variance exactly 1
    shared, per_member = [], []
    for _ in range(reps):
        order = rng.permutation(n_rows)
        shared.append(y[order[:m]].mean())
        per_member.append(np.mean([y[order[i * m : (i + 1) * m]].mean() for i in range(members)]))
    v_shared, v_member = np.var(shared), np.var(per_member)
    f_shared = (1 - m / n_rows) / m * n_rows / (n_rows - 1)
    f_member = (1 - members * m / n_rows) / (members * m) * n_rows / (n_rows - 1)
    print("1. sample mean, variance over draws: simulated (formula)")
    print(f"   shared      {v_shared:.3e} ({f_shared:.3e})")
    print(f"   per member  {v_member:.3e} ({f_member:.3e})   ratio {v_member / v_shared:.3f}")
    assert abs(v_shared / f_shared - 1) < 0.08 and abs(v_member / f_member - 1) < 0.08
    # the per-member setting of the 1.5 weights: 8 members, 50,000 of 1,000,000 rows
    n_rows, m = 1_000_000, 50_000
    ratio = (1 - members * m / n_rows) / (members * m) / ((1 - m / n_rows) / m)
    print(
        f"   8 members, 50,000 of 1,000,000 rows: variance ratio per member / shared = {ratio:.3f}"
    )


def knn_predict(x: np.ndarray, y: np.ndarray, x0: float, k: int) -> float:
    idx = np.argpartition(np.abs(x - x0), k)[:k]
    return float(y[idx].mean())


def check_local_estimator() -> None:
    rng = np.random.default_rng(1)
    n_rows, m, members, reps, x0 = 64_000, 1_000, 8, 600, 0.3
    truth = lambda x: np.sin(6 * x)  # noqa: E731
    out = {"shared (m rows)": [], "per member (M x m rows)": [], "one context of M m rows": []}
    for _ in range(reps):
        x = rng.uniform(-1, 1, n_rows)
        y = truth(x) + 0.5 * rng.standard_normal(n_rows)
        order = rng.permutation(n_rows)
        # k grows with the context as for a consistent local estimator: k = m^(4/5)
        k_small, k_big = int(m**0.8), int((members * m) ** 0.8)
        first = order[:m]
        out["shared (m rows)"].append(knn_predict(x[first], y[first], x0, k_small))
        parts = [order[i * m : (i + 1) * m] for i in range(members)]
        out["per member (M x m rows)"].append(
            np.mean([knn_predict(x[p], y[p], x0, k_small) for p in parts])
        )
        big = order[: members * m]
        out["one context of M m rows"].append(knn_predict(x[big], y[big], x0, k_big))
    print("2. k nearest neighbours at one query: bias^2, variance, MSE (x 1e4)")
    stats = {}
    for name, values in out.items():
        values = np.array(values)
        bias2, var = (values.mean() - truth(x0)) ** 2, values.var()
        stats[name] = (bias2, var)
        print(f"   {name:<26} {1e4 * bias2:7.2f} {1e4 * var:7.2f} {1e4 * (bias2 + var):7.2f}")
    shared, member, big = (stats[k] for k in out)
    assert member[1] < 0.25 * shared[1]  # the variance of M m rows (1/8 here, up to noise)
    assert abs(member[0] - shared[0]) < 0.3 * shared[0] + 1e-5  # the bias of m rows
    assert big[0] < 0.5 * shared[0]  # one large context also lowers the bias


if __name__ == "__main__":
    check_sample_mean()
    check_local_estimator()
    print("ok")
