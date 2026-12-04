"""The result tables that are written in more than one place agree: the README, the model card
(training/hub/tabsil-1-5/README.md) and docs/benchmark-results.md. A new measurement is edited in
every file that carries it, or this fails."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOC = ROOT / "docs" / "benchmark-results.md"
CARD = ROOT / "training" / "hub" / "tabsil-1-5" / "README.md"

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
    """Benchmark → [result, place, TabPFN-3.5, best entry] of a summary table."""
    header, rows = _table(path, heading)
    columns = [header.index(c) for c in (result_column, "Place", "TabPFN-3.5", "Best entry")]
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
    # the summary rows are the same result
    summary = _summary(DOC, "Results on other tabular benchmarks", "TabSil 1.5")["BeyondArena"]
    assert doc["All 2,000 splits"] == summary


def test_tabarena_tables_agree():
    """The every-split TabArena rows of the README and the card: Elo with its interval,
    classification and regression, per weights (1.5, v1.2, v1)."""

    def rows(path: Path, heading: str) -> dict[str, list[str]]:
        header, body = _table(path, heading)
        columns = [header.index(c) for c in ("Classification", "Regression")]
        return {
            row[0].split()[0]: [row[1].partition(",")[0].strip(), *(row[i] for i in columns)]
            for row in body
        }

    readme, card = rows(README, "TabArena"), rows(CARD, "TabArena (every split)")
    assert set(readme) == set(card) == {"1.5", "v1.2", "v1"}
    assert readme == card
