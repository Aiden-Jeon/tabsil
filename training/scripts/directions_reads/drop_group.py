"""Read 3 of `training/docs/tabsil-1-5-directions.md` section 5.2 (candidate A1c), in the form the
grouped probe made necessary (`grouped_probe.py`): TabSil's arena system is handed the raw table,
group column included, so the read is the arm that drops the group column of label-per-sample
grouped tasks before the model sees it.

`install()` wraps `tabsil_train.benchmarks.tabular._arena_system.EstimatorSystem` for one process:
on a task whose validation metadata names a group column with labels per sample, that column is
dropped from the frames of fit and prediction; every other task is unchanged. Nothing else
changes (the same weights, settings and seed as the run it is paired with).

    python drop_group.py --suite beyondarena --datasets <...> [eval.py's arguments]

runs `training/scripts/eval.py` with the wrapper installed (the harness runs in this process).

The rule (directions section 5.2, read 3; written before the run): over the datasets the arm
changes, $G$ of the arm against the run with the column at least 1.02 with its interval above 1:
the column was giving TabSil a gain; within 1% of 1: it gave nothing.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

DROPPED: list[tuple[str, ...]] = []


def _labels(value) -> str:
    return str(getattr(value, "value", value) or "").lower()


def columns_to_drop(validation_metadata, columns) -> list[str]:
    """The group columns of a label-per-sample grouped task that are among `columns`."""
    group = getattr(validation_metadata, "group_on", None)
    if group is None or "per_sample" not in _labels(getattr(validation_metadata, "group_labels", None)):
        return []
    group = [group] if isinstance(group, str) else list(group)
    return [c for c in group if c in set(columns)]


def install() -> None:
    from tabsil_train.benchmarks.tabular import _arena_system as system

    cls = system.EstimatorSystem
    if getattr(cls, "_drop_group_installed", False):
        return
    fit, predict, proba, post_fit = cls._fit_system, cls._predict, cls._predict_proba, cls.post_fit

    def _fit_system(self, X, y, **kwargs):
        self.dropped_group_ = columns_to_drop(kwargs.get("validation_metadata"), X.columns)
        if self.dropped_group_:
            DROPPED.append(tuple(self.dropped_group_))
            print(f"drop_group: fit without {self.dropped_group_}", flush=True)
        return fit(self, X.drop(columns=self.dropped_group_), y, **kwargs)

    def _drop(self, X):
        return X.drop(columns=getattr(self, "dropped_group_", []), errors="ignore")

    cls._fit_system = _fit_system
    cls._predict = lambda self, X: predict(self, _drop(self, X))
    cls._predict_proba = lambda self, X: proba(self, _drop(self, X))
    cls.post_fit = lambda self, X, y, X_test: post_fit(self, _drop(self, X), y, _drop(self, X_test))
    cls._drop_group_installed = True


def main() -> None:
    install()
    eval_py = Path(__file__).resolve().parents[1] / "eval.py"
    sys.argv = [str(eval_py), *sys.argv[1:]]
    runpy.run_path(str(eval_py), run_name="__main__")
    print(f"drop_group: {len(DROPPED)} fits without their group column", flush=True)


if __name__ == "__main__":
    main()
