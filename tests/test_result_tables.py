"""The result tables that are written in more than one place agree: the README, the model card
(training/hub/tabsil-1-5/README.md), docs/benchmark-results.md and docs/pypi.md. A new measurement
is edited in every file that carries it, or this fails."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOC = ROOT / "docs" / "benchmark-results.md"
CARD = ROOT / "training" / "hub" / "tabsil-1-5" / "README.md"
PYPI = ROOT / "docs" / "pypi.md"

_spec = importlib.util.spec_from_file_location(
    "make_charts", ROOT / "assets" / "charts" / "make_charts.py"
)
make_charts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_charts)

BENCHMARKS = (
    "BeyondArena",
    "RamanBench",
    "STRABLE",
    "MulTaBench text",
    "MulTaBench image",
    "ScoringBench",
)


def _table(path: Path, heading: str) -> tuple[list[str], list[list[str]]]:
    """The first table under `heading` (cells without bold and backticks): header, rows."""
    rows = make_charts.read_tables(path)[heading]
    return rows[0], rows[1:]


def _value(cell: str) -> str:
    """A result cell without what only some files carry: the "Elo" label and a "(low to high)"
    interval. `Elo 1602 (1521 to 1684)` and `Elo 1602` are the same result."""
    cell = re.sub(r"\s*\(\d[\d,.]* to \d[\d,.]*\)", "", cell)
    return re.sub(r"^Elo\s+", "", cell).strip()


def _benchmark(label: str) -> str:
    label = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", label)  # a link's text
    return next(name for name in BENCHMARKS if name in label)


def _summary(path: Path, heading: str, result_column: str) -> dict[str, list[str]]:
    """Benchmark → [result, place, TabPFN-3.5, best entry, source] of a summary table."""
    header, rows = _table(path, heading)
    columns = [
        header.index(c) for c in (result_column, "Place", "TabPFN-3.5", "Best entry", "Source")
    ]
    return {_benchmark(row[0]): [_value(row[i]) for i in columns] for row in rows}


def test_other_benchmark_summaries_agree():
    doc = _summary(DOC, "Results on other tabular benchmarks", "TabSil 1.5")
    readme = _summary(README, "Other benchmarks", "TabSil 1.5")
    card = _summary(CARD, "Other benchmarks", "This model")
    assert set(doc) == set(readme) == set(BENCHMARKS)
    assert readme == doc
    # the card has BeyondArena in its own section (below) and the other five here
    assert card == {name: row for name, row in doc.items() if name != "BeyondArena"}


def test_beyondarena_tables_agree():
    _, doc_rows = _table(DOC, "BeyondArena (Core2K)")
    _, card_rows = _table(CARD, "BeyondArena")
    doc = {row[0]: [_value(c) for c in row[1:]] for row in doc_rows}
    card = {row[0]: [_value(c) for c in row[1:]] for row in card_rows}
    assert set(card) <= set(doc) and "All 2,000 splits" in card
    for subset, row in card.items():
        assert row == doc[subset], subset
    # the summary rows are the same result (the summary has a source column besides)
    summary = _summary(DOC, "Results on other tabular benchmarks", "TabSil 1.5")["BeyondArena"]
    assert doc["All 2,000 splits"] == summary[:4]


def test_tabarena_tables_agree():
    """The every-split TabArena harness rows of the README and the card: Elo with its interval,
    classification and regression, per weights (1.5, v1.2, v1)."""

    def rows(path: Path, heading: str) -> dict[str, list[str]]:
        header, body = _table(path, heading)
        columns = [header.index(c) for c in ("Classification", "Regression")]
        return {
            row[0].split()[0]: [row[1].partition(",")[0].strip(), *(row[i] for i in columns)]
            for row in body
        }

    readme, card = rows(README, "Repository harness"), rows(CARD, "Repository harness")
    assert set(readme) == set(card) == {"1.5", "v1.2", "v1"}
    assert readme == card


def _official() -> dict[str, tuple[str, str, str]]:
    """Entry → (Elo, Elo with its interval, place) from the README's official TabArena table, for
    the two TabSil entries; the pool size comes from the sentence the chart reads too."""
    _, rows = _table(README, "TabArena")
    pool = re.search(r"is \d+\w+ of the (\d+) models", README.read_text())[1]
    by_name = {row[0]: row for row in rows}
    return {
        entry: (
            by_name[name][2].split()[0],
            by_name[name][2],
            f"{make_charts.ordinal(int(by_name[name][1]))} of {pool}",
        )
        for entry, name in (("1.5", "TabSil 1.5"), ("v1", "TabSil (v1)"))
    }


def test_tabarena_official_results_agree():
    """The maintainers' every-split run as the README's official table gives it, in the card's
    slice table, in both harness tables' "Official run" column and in docs/pypi.md."""
    official = _official()
    (new_elo, new_cell, new_place), (old_elo, old_cell, old_place) = official["1.5"], official["v1"]

    header, rows = _table(CARD, "TabArena (every split)")
    every = next(row for row in rows if row[0].startswith("All 816 splits"))
    assert every[1:] == [new_cell, new_place, old_cell, old_place]

    for path in (README, CARD):
        header, rows = _table(path, "Repository harness")
        column = header.index("Official run, 816 splits")
        cells = {row[0].split()[0]: row[column] for row in rows}
        assert cells["1.5"].startswith(f"{new_elo}, {new_place}"), path.name
        assert cells["v1"].endswith(f"{old_elo}, {old_place}"), path.name

    pypi = PYPI.read_text()
    assert f"{new_elo} Elo, {new_place.replace(' of ', ' of the ')} models" in pypi
    assert f"{old_elo} ({old_place.split()[0]})" in pypi


def test_tabarena_lite_official_results_agree():
    """The Lite reading of the maintainers' run: the same place, Elo and interval in the README and
    the card, and the same Elo in docs/pypi.md."""
    phrase = re.compile(r"(\d+\w+ of \d+) models with (\d+) Elo (\(\+\d+/−\d+\)), and (\d+) when")
    readme = phrase.findall(README.read_text())
    card = phrase.findall(CARD.read_text())
    assert len(readme) == len(card) == 1
    assert readme == card
    assert f"On TabArena-Lite the same run gives {readme[0][1]}." in PYPI.read_text()
