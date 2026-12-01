"""Which numpy, pandas, scipy, scikit-learn, torch and tabicl a Databricks Jobs serverless task
imports: the forensic probe of `training/docs/rank1-training.md` §1 (the stage-1 provenance). It
imports the packages and reads their metadata; no prior, model, data or weights are touched.

The stage-1 coverage run recorded its package versions in the task's parent process as
`{d.metadata['Name']: d.version for d in importlib.metadata.distributions()}`. When a name is
installed in two places, a later entry of that walk overwrites an earlier one, while `import` takes
the first match on `sys.path`. So the record need not be what the run's child process imported.
This probe records, in the parent and in a child started as that run started its own:

- `sys.executable`, `sys.prefix`, `sys.base_prefix`, `sys.path`, `PYTHONPATH` and the venv's
  `pyvenv.cfg`
- for each package: `__version__` and `__file__` of the imported module,
  `importlib.metadata.version`, and every matching distribution with its path, in walk order
- the run's collapsed dict, computed the same way, next to them

The child gets the parent's environment with the run's own updates: `PYTHONHASHSEED=0`, one BLAS/OMP
thread, no CUDA, and `PYTHONPATH=<source>/src:<source>/training/src` (empty folders at the same
places). It is started with `sys.executable` from the same folder layout. Serverless runs this file
through `exec`, so `__file__` is not used: the folder comes from `--root`.

    spark_python_task: python_file <root>/serverless_import_probe.py, parameters --root <root>

writes `<root>/results/<UTC stamp>/import_probe.json` and prints a short summary. A probe run
later than a run shows the mechanism of that environment. It does not prove which modules the
earlier run imported.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import importlib.metadata
import json
import os
import shutil
import site
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# module -> distribution name
PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "torch": "torch",
    "tabicl": "tabicl",
}
CHILD_TIMEOUT = 120


def _norm(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def snapshot(role: str) -> dict:
    """What this process sees and imports (module docstring)."""
    wanted = {_norm(d) for d in PACKAGES.values()}
    entries, collapsed = [], {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if not name:
            continue
        collapsed[name] = dist.version  # the stage-1 run's comprehension, in the same order
        if _norm(name) in wanted:
            path = getattr(dist, "_path", None)
            entries.append({"name": name, "version": dist.version, "path": str(path)})
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    out = {
        "role": role,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "path": list(sys.path),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "enable_user_site": site.ENABLE_USER_SITE,
        "pyvenv_cfg": cfg.read_text() if cfg.exists() else None,
        "distributions_in_walk_order": entries,
        "collapsed_dict": {k: v for k, v in collapsed.items() if _norm(k) in wanted},
        "modules": {},
    }
    for module, dist in PACKAGES.items():
        record = {"distribution": dist}
        try:
            record["metadata_version"] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError as error:
            record["metadata_version"] = f"not found: {error}"
        try:
            imported = importlib.import_module(module)
            record["__version__"] = getattr(imported, "__version__", None)
            record["__file__"] = getattr(imported, "__file__", None)
        except Exception as error:  # an import failure is a result, not a crash
            record["import_error"] = repr(error)
        out["modules"][module] = record
    return out


def run_child(root: Path) -> dict:
    """The child, started as the stage-1 run started its coverage subprocess."""
    work = Path(tempfile.mkdtemp(prefix="tabsil-rank1-probe-"))
    source = work / "source"
    (source / "src").mkdir(parents=True)
    (source / "training" / "src").mkdir(parents=True)
    scripts = source / "training" / "scripts" / "rank1_training"
    scripts.mkdir(parents=True)
    shutil.copy2(root / "serverless_import_probe.py", scripts / "serverless_import_probe.py")
    child_out = work / "child.json"
    env = os.environ.copy()
    env.update(
        PYTHONHASHSEED="0",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONPATH=f"{source / 'src'}:{source / 'training/src'}",
    )
    argv = [
        sys.executable,
        "training/scripts/rank1_training/serverless_import_probe.py",
        "--child",
        str(child_out),
    ]
    started = time.monotonic()
    done = subprocess.run(
        argv, cwd=source, env=env, capture_output=True, text=True, timeout=CHILD_TIMEOUT
    )
    result = {
        "argv": argv,
        "cwd": str(source),
        "exit_code": done.returncode,
        "seconds": round(time.monotonic() - started, 3),
        "stderr_tail": done.stderr[-2000:],
    }
    if child_out.exists():
        result["snapshot"] = json.loads(child_out.read_text())
    return result


def summary(report: dict) -> dict:
    """Per package: what each process imported, its metadata version and the collapsed dict."""
    out = {}
    child = report["child"].get("snapshot", {})
    for module, dist in PACKAGES.items():
        row = {}
        for role, snap in (("parent", report["parent"]), ("child", child)):
            record = snap.get("modules", {}).get(module, {})
            row[f"{role}_import"] = record.get("__version__")
            row[f"{role}_file"] = record.get("__file__")
            row[f"{role}_metadata"] = record.get("metadata_version")
            entries = snap.get("distributions_in_walk_order", [])
            row[f"{role}_entries"] = [
                e["version"] for e in entries if _norm(e["name"]) == _norm(dist)
            ]
            collapsed = snap.get("collapsed_dict", {})
            row[f"{role}_collapsed"] = next(
                (v for k, v in collapsed.items() if _norm(k) == _norm(dist)), None
            )
        out[module] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--child", type=Path, help="(internal) write this process's snapshot")
    args = parser.parse_args()
    if args.child is not None:
        args.child.write_text(json.dumps(snapshot("child"), indent=1) + "\n")
        return
    if args.root is None:
        parser.error("--root is required")
    root = args.root.resolve()
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    result = root / "results" / stamp
    result.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"started_utc": stamp, "parent": snapshot("parent"), "child": run_child(root)}
    report["seconds"] = round(time.monotonic() - started, 3)
    report["summary"] = summary(report)
    (result / "import_probe.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"result": str(result), "summary": report["summary"]}, indent=1))
    if report["child"]["exit_code"] != 0:
        raise RuntimeError(f"the child probe exited {report['child']['exit_code']}")


if __name__ == "__main__":
    main()
