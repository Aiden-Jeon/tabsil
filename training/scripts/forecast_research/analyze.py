"""Readings of finished fev runs, from their files (no model, a few seconds; run locally):

    python analyze.py fetch --run-id <MLflow run> --name v15          # files into --data/<name>
    python analyze.py paired --a v15 --b v12                          # b against a, per task
    python analyze.py diagnose --runs v15,v12 --tasks rohlik_orders_1D,ecdc_ili
    python analyze.py combine --runs v15,v12 --name avg-v15-v12       # quantile average

A run folder (`--data/<name>`) holds what `fev_run.py` logs: `fev/windows.csv` (and the suite's
other files), `arrays/<task>.npz`, `series.csv`. `paired` needs only `fev/windows.csv`, so it also
reads the suite runs of `eval.py --suite fev` (their files are under `eval/fev` in MLflow, fetched
the same way).

`paired`: for each task the ratio of b's task-mean SQL (and MASE) to a's, which is what moves the
task-mean Elo pool, with a 95% interval from a paired bootstrap over the task's windows, and the
count of windows where b is lower. Over the tasks: the geometric mean of the ratios, with two
intervals: windows resampled within every task (the noise of these windows, the tasks fixed) and
tasks resampled (the spread over tasks, which is wide with 10). The SQL and MASE Elo of b in the
suite's task-mean pool are given with it.

`diagnose`: per task and run, from the kept forecasts: SQL per quantile level, SQL over the first,
middle and last third of the horizon, the median's bias ((median - truth) / scale, negative means
too low), the share of the truth below the 0.1 / 0.5 / 0.9 quantiles, the 80% interval's width in
scales, and how often the median reaches the context maximum while the truth goes above it.

`combine`: the quantile average of several runs' forecasts (the point forecast averaged too),
scored as fev does (`fev_run.sql_mase`) and written as a run folder with `fev/windows.csv` and
`fev/elo.csv` (the suite's Elo pools, `fevbench.pools`), so `paired` reads it like a run.

`splice`: a run of some tasks (`--over`) put in place of the same tasks of a whole-suite run
(`--base`), as a run folder with the suite's Elo pools: for an arm that changes only those tasks
(`arms.CONTEXT_TASKS` for `ctx<N>`), so that it is read on the whole suite without running the
others again.

`width`: every kept forecast narrowed or widened around its median by a factor c (the quantile
offsets times c), each run's task-mean SQL relative to c = 1: a diagnostic of how much of a run's
loss is its width (the factors are chosen on the scored tasks, so this is a bound, not an arm).

`split`: per task, the mean SQL over series and windows of two runs, split by whether the truth of
the series and window goes above the context's largest value, and the ratio of the two runs in
each group.

`whatif`: the suite's task-mean SQL Elo of a run with the task means of some tasks (`--tasks`) set
to another method's (`--to`, a method of the reference results) or scaled (`--scale`), the pool
refit without bootstrap: what a gain on those tasks would be worth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("/tmp/fr-data")
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
METHOD = "TabSil"
ROUNDS = 2000


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def fetch(run_id: str, name: str, data: Path = DATA) -> Path:
    """The files of a finished run into `data/<name>`: `eval/fev/*` to `fev/`, and the arrays of
    `fev_run.py` (`forecast_research/*`) where the run has them."""
    import shutil

    import mlflow
    from mlflow.exceptions import MlflowException

    folder = data / name
    staging = data / f".staging-{name}"
    shutil.rmtree(staging, ignore_errors=True)
    # download_artifacts returns the local folder of the artifact path (its last component)
    suite = Path(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="eval/fev", dst_path=str(staging / "suite")
        )
    )
    try:
        kept = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="forecast_research", dst_path=str(staging / "kept")
            )
        )
    except MlflowException:
        kept = None  # a suite run of eval.py: windows only
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "fev").mkdir(parents=True)
    for path in suite.iterdir():
        shutil.move(str(path), folder / "fev" / path.name)
    if kept is not None:
        for path in kept.iterdir():
            shutil.move(str(path), folder / path.name)
    shutil.rmtree(staging)
    (folder / "run_id.txt").write_text(run_id + "\n")
    return folder


def windows(folder: Path) -> pd.DataFrame:
    """TabSil's per-window rows of a run folder, indexed by (task, window)."""
    df = pd.read_csv(folder / "fev" / "windows.csv")
    df = df[df.method == METHOD].set_index(["task", "window"]).sort_index()
    if df.index.duplicated().any():
        raise ValueError(f"{folder}: repeated windows")
    return df


def arrays(folder: Path, task: str) -> dict[int, dict]:
    """The kept forecasts of a task: window index -> {ids, y, point, q, scale}."""
    kept = np.load(folder / "arrays" / f"{task}.npz")
    out: dict[int, dict] = {}
    for key in kept.files:
        head, name = key.split("_", 1)
        out.setdefault(int(head[1:]), {})[name] = kept[key]
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Paired ratios
# ---------------------------------------------------------------------------
def _task_ratio(a: np.ndarray, b: np.ndarray) -> float:
    return float(b.mean() / a.mean())


def paired(a: pd.DataFrame, b: pd.DataFrame, metric: str = "SQL", seed: int = 0) -> dict:
    """b against a (module docstring) for one metric. Both have the same (task, window) rows."""
    if not a.index.equals(b.index):
        raise ValueError("the two runs have different windows")
    rng = np.random.default_rng(seed)
    tasks = list(dict.fromkeys(a.index.get_level_values("task")))
    rows, boot_logs = [], np.zeros((ROUNDS, len(tasks)))
    for j, task in enumerate(tasks):
        x, y = a.loc[task, metric].to_numpy(), b.loc[task, metric].to_numpy()
        n = len(x)
        picks = rng.integers(0, n, size=(ROUNDS, n))
        boot = y[picks].mean(1) / x[picks].mean(1)
        boot_logs[:, j] = np.log(boot)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(
            {
                "task": task,
                "ratio": _task_ratio(x, y),
                "lo": lo,
                "hi": hi,
                "windows": n,
                "b_lower": int((y < x).sum()),
                "a_mean": x.mean(),
                "b_mean": y.mean(),
            }
        )
    table = pd.DataFrame(rows).set_index("task")
    logs = np.log(table.ratio.to_numpy())
    g = float(np.exp(logs.mean()))
    by_windows = np.exp(boot_logs.mean(1))
    task_picks = rng.integers(0, len(tasks), size=(ROUNDS, len(tasks)))
    by_tasks = np.exp(logs[task_picks].mean(1))
    return {
        "table": table,
        "geomean": g,
        "ci_windows": tuple(np.quantile(by_windows, [0.025, 0.975])),
        "ci_tasks": tuple(np.quantile(by_tasks, [0.025, 0.975])),
        "tasks_lower": int((table.ratio < 1).sum()),
    }


def elo_of(folder: Path) -> dict:
    """TabSil's SQL and MASE Elo in the suite's task-mean pool, from the run's `fev/elo.csv`."""
    elo = pd.read_csv(folder / "fev" / "elo.csv")
    mine = elo[(elo.method == METHOD) & (elo["pool"] == "mean")].set_index("metric")
    return {m: (mine.loc[m, "elo"], mine.loc[m, "elo+"], mine.loc[m, "elo-"]) for m in mine.index}


def print_paired(name_a: str, name_b: str, data: Path = DATA) -> None:
    fa, fb = data / name_a, data / name_b
    a, b = windows(fa), windows(fb)
    for metric in ("SQL", "MASE"):
        out = paired(a, b, metric)
        print(f"\n{metric}: {name_b} / {name_a} per task (95% interval over windows)")
        print(out["table"].round(4).to_string())
        lo, hi = out["ci_windows"]
        tlo, thi = out["ci_tasks"]
        print(
            f"geometric mean {out['geomean']:.4f}  windows [{lo:.4f}, {hi:.4f}]"
            f"  tasks [{tlo:.4f}, {thi:.4f}]  {name_b} lower on {out['tasks_lower']} of"
            f" {len(out['table'])} tasks"
        )
    for name, folder in ((name_a, fa), (name_b, fb)):
        e = elo_of(folder)
        text = ", ".join(f"{m} {v[0]:.0f} (+{v[1]:.0f}/{v[2]:.0f})" for m, v in e.items())
        print(f"Elo {name}: {text}")


# ---------------------------------------------------------------------------
# Diagnosis from the kept forecasts
# ---------------------------------------------------------------------------
def _scaled_losses(w: dict) -> tuple[np.ndarray, np.ndarray]:
    """(scaled quantile loss (series, steps, levels), finite mask (series, steps)) of a window."""
    y, q, scale = w["y"], w["q"], w["scale"]
    levels = np.asarray(LEVELS)
    ql = 2 * np.abs((y[..., None] - q) * ((y[..., None] <= q) - levels))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = ql / scale[:, None, None]
    s = np.where(np.isfinite(s), s, np.nan)
    return s, np.isfinite(s).all(-1)


def diagnose_task(folder: Path, task: str, stats: pd.DataFrame | None = None) -> dict:
    """The readings of `diagnose` for one task of one run, as means over its windows (each window
    weighted equally, as fev's task mean)."""
    per_window = []
    for index, w in arrays(folder, task).items():
        s, ok = _scaled_losses(w)
        y, q, scale = w["y"], w["q"], w["scale"]
        h = y.shape[1]
        thirds = np.array_split(np.arange(h), 3)
        med = q[..., LEVELS.index(0.5)]
        with np.errstate(divide="ignore", invalid="ignore"):
            bias = (med - y) / scale[:, None]
            width = (q[..., -1] - q[..., 0]) / scale[:, None]
        row = {f"SQL[{lv}]": np.nanmean(s[..., k]) for k, lv in enumerate(LEVELS)}
        row["SQL"] = np.nanmean([row[f"SQL[{lv}]"] for lv in LEVELS])
        for name, steps in zip(("first", "middle", "last"), thirds, strict=True):
            row[f"SQL {name} third"] = np.nanmean(s[:, steps])
        row["bias"] = np.nanmean(np.where(ok, bias, np.nan))
        row["width80"] = np.nanmean(np.where(ok, width, np.nan))
        for lv in (0.1, 0.5, 0.9):
            below = (y <= q[..., LEVELS.index(lv)]).astype(float)
            row[f"below {lv}"] = np.nanmean(np.where(ok & np.isfinite(y), below, np.nan))
        if stats is not None:
            st = stats[(stats.task == task) & (stats.window == index)].set_index("item")
            ctx_max = st.loc[[str(i) for i in w["ids"]], "ctx_max"].to_numpy()
            row["median at ctx max"] = np.mean(med.max(1) >= ctx_max - 1e-9 * np.abs(ctx_max))
            row["truth above ctx max"] = np.mean((y > ctx_max[:, None]).any(1))
        per_window.append(row)
    return pd.DataFrame(per_window).mean().to_dict()


def print_diagnose(names: list[str], tasks: list[str] | None, data: Path = DATA) -> pd.DataFrame:
    rows = []
    for name in names:
        folder = data / name
        stats = pd.read_csv(folder / "series.csv", dtype={"item": str})
        found = sorted(p.stem for p in (folder / "arrays").glob("*.npz"))
        for task in tasks or found:
            rows.append({"run": name, "task": task, **diagnose_task(folder, task, stats)})
    table = pd.DataFrame(rows).set_index(["task", "run"]).sort_index()
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.round(3).to_string())
    return table


# ---------------------------------------------------------------------------
# Quantile average of runs
# ---------------------------------------------------------------------------
def combine(names: list[str], out_name: str, data: Path = DATA) -> Path:
    """The quantile average of the runs' kept forecasts as a run folder (module docstring)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fev_run import sql_mase

    folders = [data / n for n in names]
    tasks = sorted(p.stem for p in (folders[0] / "arrays").glob("*.npz"))
    rows = []
    for task in tasks:
        runs = [arrays(f, task) for f in folders]
        for index, first in runs[0].items():
            others = [r[index] for r in runs[1:]]
            for w in others:
                if not np.array_equal(w["ids"], first["ids"]) or not np.allclose(
                    w["y"], first["y"], equal_nan=True
                ):
                    raise ValueError(f"{task} window {index}: the runs have other series")
            mixed = {
                "y": first["y"],
                "scale": first["scale"],
                "q": np.mean([r[index]["q"] for r in runs], axis=0),
                "point": np.mean([r[index]["point"] for r in runs], axis=0),
            }
            sql, mase = sql_mase(mixed)
            rows.append({"method": METHOD, "task": task, "window": index, "SQL": sql, "MASE": mase})
    ours = pd.DataFrame(rows)
    ref = windows(folders[0]).reset_index()
    ours = ours.merge(ref[["task", "window", "cutoff"]], on=["task", "window"])
    folder = data / out_name
    _elo_files(ours, folder)
    (folder / "combined_from.json").write_text(json.dumps(names))
    return folder


def _elo_files(ours: pd.DataFrame, folder: Path) -> None:
    """`fev/windows.csv` and `fev/elo.csv` (the suite's pools) of TabSil rows `ours`."""
    from tabsil_train.benchmarks.forecast import fevbench

    (folder / "fev").mkdir(parents=True, exist_ok=True)
    ours.to_csv(folder / "fev" / "windows.csv", index=False)
    elos = []
    for metric in fevbench.ELO_METRICS:
        for pool, long in fevbench.pools(ours, metric).items():
            elos.append(fevbench.elo(long).reset_index().assign(pool=pool, metric=metric))
    pd.concat(elos, ignore_index=True).to_csv(folder / "fev" / "elo.csv", index=False)


def splice(base: str, over: str, out_name: str, data: Path = DATA) -> Path:
    """`over`'s tasks in place of the same tasks of `base` (module docstring), arrays too."""
    import shutil

    a, b = windows(data / base).reset_index(), windows(data / over).reset_index()
    tasks = set(b.task)
    if not tasks <= set(a.task):
        raise ValueError(f"{over} has tasks that {base} lacks: {sorted(tasks - set(a.task))}")
    if len(b) != len(a[a.task.isin(tasks)]):
        raise ValueError(f"{over} does not have every window of its tasks")
    ours = pd.concat([a[~a.task.isin(tasks)], b], ignore_index=True)
    folder = data / out_name
    shutil.rmtree(folder, ignore_errors=True)
    _elo_files(ours.assign(method=METHOD), folder)
    (folder / "arrays").mkdir()
    for source in (data / base, data / over):
        for path in (source / "arrays").glob("*.npz"):
            if (path.stem in tasks) == (source == data / over):
                shutil.copy(path, folder / "arrays" / path.name)
    (folder / "spliced_from.json").write_text(json.dumps({"base": base, "over": over}))
    return folder


def width(names: list[str], factors: list[float], data: Path = DATA) -> pd.DataFrame:
    """Task-mean SQL after narrowing every forecast around its median by each factor, relative
    to the factor 1, per (task, run) (module docstring)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fev_run import sql_mase

    median = LEVELS.index(0.5)
    rows = []
    for name in names:
        for path in sorted((data / name / "arrays").glob("*.npz")):
            kept = arrays(data / name, path.stem)
            for c in [*factors, 1.0]:
                sql = []
                for w in kept.values():
                    m = w["q"][..., median : median + 1]
                    sql.append(sql_mase(dict(w, q=m + c * (w["q"] - m)))[0])
                rows.append({"run": name, "task": path.stem, "c": c, "SQL": float(np.mean(sql))})
    table = pd.DataFrame(rows).drop_duplicates(["run", "task", "c"])
    wide = table.pivot_table(index=["task", "run"], columns="c", values="SQL")
    return wide.div(wide[1.0], axis=0)


def split_above(name_a: str, name_b: str, data: Path = DATA) -> pd.DataFrame:
    """`split` (module docstring): per task and group (truth above the context's largest value
    or not), the series-and-window count, both runs' mean SQL and b / a."""
    rows = []
    for name in (name_a, name_b):
        stats = pd.read_csv(data / name / "series.csv", dtype={"item": str})
        for path in sorted((data / name / "arrays").glob("*.npz")):
            task = path.stem
            for index, w in arrays(data / name, task).items():
                s, _ = _scaled_losses(w)
                st = stats[(stats.task == task) & (stats.window == index)].set_index("item")
                ctx_max = st.loc[[str(i) for i in w["ids"]], "ctx_max"].to_numpy()
                above = (w["y"] > ctx_max[:, None]).any(1)
                with np.errstate(invalid="ignore"):
                    sql = np.nanmean(s, axis=(1, 2))
                for k in range(len(sql)):
                    rows.append(
                        {"run": name, "task": task, "window": index, "item": str(w["ids"][k]),
                         "above": bool(above[k]), "SQL": sql[k]}
                    )  # fmt: skip
    df = pd.DataFrame(rows)
    wide = df.pivot_table(
        index=["task", "window", "item", "above"], columns="run", values="SQL"
    ).reset_index()
    out = wide.groupby(["task", "above"]).agg(
        n=(name_a, "size"), a=(name_a, "mean"), b=(name_b, "mean")
    )
    out["b/a"] = out.b / out.a
    return out


def whatif(name: str, tasks: list[str], to: str | None, scale: float | None, data: Path = DATA):
    """`whatif` (module docstring): (SQL Elo, place) of the run with the given tasks moved."""
    from tabsil_train.benchmarks.forecast import fevbench

    rows = windows(data / name).reset_index()
    if to is not None:
        ref = fevbench.reference_windows().groupby(["method", "task"]).SQL.mean()
        public = fevbench.reference_public().set_index(["method", "task"]).SQL
        means = rows.groupby("task").SQL.mean()
        for task in tasks:
            target = ref[(to, task)] if (to, task) in ref.index else public[(to, task)]
            rows.loc[rows.task == task, "SQL"] *= target / means[task]
    if scale is not None:
        rows.loc[rows.task.isin(tasks), "SQL"] *= scale
    long = fevbench.pools(rows.assign(method=METHOD), "SQL")["mean"]
    elo = fevbench.elo(long, rounds=0)
    return float(elo.loc[METHOD, "elo"]), list(elo.index).index(METHOD) + 1


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "command",
        choices=("fetch", "paired", "diagnose", "combine", "splice", "width", "split", "whatif"),
    )
    parser.add_argument("--factors", default="0.6,0.7,0.8,0.9,1.1,1.25")
    parser.add_argument("--to", help="whatif: the method whose task means the tasks take")
    parser.add_argument("--scale", type=float, help="whatif: a factor on the tasks' SQL")
    parser.add_argument("--base")
    parser.add_argument("--over")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--run-id")
    parser.add_argument("--name")
    parser.add_argument("--a")
    parser.add_argument("--b")
    parser.add_argument("--runs", default="")
    parser.add_argument("--tasks", default="")
    args = parser.parse_args(argv)
    runs = [r for r in args.runs.split(",") if r]
    tasks = [t for t in args.tasks.split(",") if t] or None
    if args.command == "fetch":
        print(fetch(args.run_id, args.name, args.data))
    elif args.command == "paired":
        print_paired(args.a, args.b, args.data)
    elif args.command == "diagnose":
        print_diagnose(runs, tasks, args.data)
    elif args.command == "splice":
        print(splice(args.base, args.over, args.name, args.data))
    elif args.command == "width":
        factors = [float(f) for f in args.factors.split(",")]
        table = width(runs, factors, args.data)
        print(table.round(3).to_string())
        for name in runs:
            g = np.exp(np.log(table.xs(name, level="run")).mean())
            print(f"{name}, geometric mean over tasks:", g.round(4).to_dict())
    elif args.command == "split":
        print(split_above(args.a, args.b, args.data).round(3).to_string())
    elif args.command == "whatif":
        elo, place = whatif(args.name, tasks or [], args.to, args.scale, args.data)
        print(f"SQL Elo {elo:.0f}, place {place}")
    else:
        print(combine(runs, args.name, args.data))


if __name__ == "__main__":
    main()
