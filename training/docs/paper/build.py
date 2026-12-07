"""The technical report as LaTeX and PDF, generated from its Markdown.

`training/docs/tabsil-technical-report.md` is the source. This script turns it into
`tabsil-technical-report.tex` (one self-contained file) and compiles that to
`tabsil-technical-report.pdf`, both next to this script. Nothing is edited by hand in the two
outputs: change the Markdown and run this again.

    uv run --no-project python training/docs/paper/build.py

Needs `pandoc` (3.x) and `tectonic` on the PATH; tectonic downloads the LaTeX packages it needs
on its first run. What the script does:

- the title, the date line and the abstract become the title block and the `abstract`
  environment;
- the numbered Markdown headings become `\\section` and `\\subsection`, numbered by LaTeX, in
  the main body ("6.4") and in the appendices ("E.7"), and the script checks after the
  compilation that LaTeX's numbers are the Markdown's, because the text refers to sections by
  number;
- "section 6.4" and "appendices B.3 and D.2" in the text become links to those sections, and
  "[4]" becomes `\\cite`;
- every table becomes a numbered table with a caption (`CAPTIONS`, in the order of the tables):
  a float in the main body, a table that may break across pages in the appendices
  (`tables.lua`);
- the reference list becomes a `thebibliography`, the appendices an `appendices` environment
  that starts on a new page;
- the main body, from the title to the end of the conclusion, must fit `BODY_PAGES` pages: the
  script reads from the compilation how much of them it fills and fails beyond that.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "tabsil-technical-report.md"
NAME = "tabsil-technical-report"
# the author of TabSil as the model card's citation gives it (training/hub/tabsil-1-5/README.md)
AUTHOR = "Jongseob Jeon"
# the main body (title, abstract, sections 1 to 8) may take this many pages
BODY_PAGES = 10
# the tables of the main body, which come first in CAPTIONS and are not broken across pages
BODY_TABLES = 7

# One caption per table, in the order of the tables in the Markdown (LaTeX).
CAPTIONS = [
    # ---- main body
    # 4. Training and inference
    r"The curriculum of the 1.5 weights.",
    # 5. Results
    r"TabSil 1.5 in the repository's harness: Elo on TabArena and on BeyondArena, by subset.",
    r"Training length: paired error ratios on TabArena.",
    r"Context length on the 22 large BeyondArena datasets: error against a 200,000-row "
    r"context.",
    # 6. The context length and the attention temperature
    r"The first experiments: error over the 200,000-row control of the 1.5 weights, as \(G\) "
    r"over the five large regression datasets, over the four with ungrouped splits, and on the "
    r"grouped one.",
    r"The probe: median over heads of \(n_{\text{eff}}/n\) by layers of the row ICL, on "
    r"\code{rossmann\_store\_sales}.",
    r"The further experiments.",
    # ---- appendix A. Model details
    r"Notation, and the values in TabSil 1.5.",
    r"Learned attention temperatures \(a_h\) of the 1.5 weights, read from the weight file.",
    r"The code of a regression target in the 1.5 weights: its centre \(y_0\), its scale \(\rho\), "
    r"and the chord between the codes of two targets.",
    r"Parameters by stage.",
    # ---- appendix B. Prior, training, inference and cost
    r"Curriculum of the 1.5 weights, in full.",
    r"Time and memory per ensemble member, by part of the model.",
    r"Cost of one ensemble member at five context sizes, from the measured constants.",
    # ---- appendix C. Experiments in full
    r"TabArena, every split, in the repository's harness.",
    r"BeyondArena (2,000 splits) in the repository's harness, by subset.",
    r"Other tabular benchmarks.",
    r"Other tasks with the same weights, zero-shot.",
    r"Training length: paired error ratios of the changes that led to the 1.5 weights.",
    r"Error of the stage-1 weights over that of the 1.5 weights on TabArena, by table size.",
    r"Context length on the 22 large BeyondArena datasets, with the intervals.",
    # ---- appendix D. Comparison with other tabular foundation models
    r"Cell tokens.",
    r"The layout before the row ICL, and what each report says about large tables.",
    r"Ways to compute the column summaries of \(B\) interleaved block pairs.",
    r"Time and host memory for the context rows of one member, by way.",
    r"How the attention logits are scaled with the number of keys.",
    r"Regression outputs.",
    r"What the priors cover.",
    r"Curricula and compute.",
    r"Ensemble members and their contexts.",
    r"Tasks per model, and the precision of training.",
    r"TabSil's forecaster and the current TabPFN-TS wrapper.",
    r"The comparison in one table.",
    # ---- appendix E. The context-length study in full
    r"The cosine gap above which a head keeps a fixed set of relevant keys as the context grows.",
    r"Context lengths against the trained range of three sets of weights.",
    r"The reference contexts of the 1.5 weights on the five datasets.",
    r"The arms of the first experiments, and what each hypothesis predicts.",
    r"Error over the 200,000-row control of the 1.5 weights, by arm and dataset.",
    r"The cap at three key counts (both temperatures capped, 200,000 rows): error over the "
    r"control.",
    r"The probe: median over heads of \(n_{\text{eff}}/n\) by layers of the row ICL, on "
    r"\code{rossmann\_store\_sales} / \code{climate\_model\_weather\_forecasting\_1m}.",
    r"The 1.5 weights with the cap at 50,000 keys at longer contexts: error against the same "
    r"setting at 200,000 rows.",
    r"Both remedies on six large classification datasets at 200,000 rows: error against the "
    r"control.",
    r"The cap at 8,293 keys on the 17 TabArena datasets with more training rows than that: "
    r"error against the uncapped run.",
]

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,margin=25mm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{fontspec}
\setmonofont{Inconsolatazi4-Regular.otf}[BoldFont=Inconsolatazi4-Bold.otf,Scale=MatchLowercase]
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{booktabs,array,longtable,tabularx,xltabular}
\usepackage{ragged2e}
\usepackage{needspace}
\usepackage{enumitem}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\captionsetup[table]{position=top}
% the floating tables of the main body stay in their section (one at the top of a page may
% stand above the next section's heading)
\usepackage[section,above]{placeins}
\usepackage{zref-savepos}
\setlength{\textfloatsep}{12pt plus 2pt minus 2pt}
\setlength{\intextsep}{10pt plus 2pt minus 2pt}
\setlength{\floatsep}{10pt plus 2pt minus 2pt}
\usepackage[title]{appendix}
\usepackage{etoolbox}
\definecolor{linkblue}{RGB}{0,51,128}
\usepackage[colorlinks=true,allcolors=linkblue,pdfusetitle]{hyperref}

\newcommand{\code}[1]{{\ttfamily #1}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\setlist[itemize]{leftmargin=1.5em,itemsep=2pt,topsep=3pt,parsep=0pt}
\setlist[enumerate]{leftmargin=1.8em,itemsep=2pt,topsep=3pt,parsep=0pt}
\setlength{\LTcapwidth}{\linewidth}
\setlength{\LTpre}{8pt}
\setlength{\LTpost}{8pt}
\renewcommand{\arraystretch}{1.12}
% long code paths need room to break
\tolerance=2000
\setlength{\emergencystretch}{3em}
\hyphenation{Beyond-Arena Tab-Arena Tab-Sil Real-MLP Light-GBM Cat-Boost Scoring-Bench Raman-Bench}
% the reference list gets its heading from the text
\patchcmd{\thebibliography}{\section*{\refname}}{}{}{}
"""

READER = "gfm+tex_math_dollars+smart+attributes"
# "section 6.4", "sections 3 to 5", "sections 3 and 6.2": the word and the numbers after it
SECTION_REFERENCE = re.compile(
    r"\b([Ss]ections?) (\d+(?:\.\d+)?(?:(?:, | and | to )\d+(?:\.\d+)?)*)(?![\d.]*\d)"
)
# "appendix E.7", "appendices B.3 and D.2", "appendices A.6 to A.8": the word and the labels
# ("App. C.2.3" of another paper is not written with the word)
APPENDIX_LABEL = r"[A-Z](?:\.\d+)?(?!\w|\.\d)"
APPENDIX_REFERENCE = re.compile(
    rf"\b([Aa]ppendi(?:x|ces)) ({APPENDIX_LABEL}(?:(?:, | and | to ){APPENDIX_LABEL})*)"
)


# After the last paragraph of the conclusion: a label for the page, and the position on it
BODY_END = "\\par\\zsaveposy{bodyend}\\label{body-end}"
# A4 with margins of 25 mm (PREAMBLE), in points: the top of the text block, and its height
TEXT_TOP = (297 - 25) * 72.27 / 25.4
TEXT_HEIGHT = (297 - 50) * 72.27 / 25.4


def pandoc(markdown: str, captions_file: Path) -> str:
    """The LaTeX of a piece of the report's Markdown."""
    env = {**os.environ, "TABSIL_PAPER_CAPTIONS": str(captions_file)}
    env["TABSIL_PAPER_WHOLE_TABLES"] = str(BODY_TABLES)
    command = ["pandoc", "-f", READER, "-t", "latex", "--wrap=none"]
    command += ["--lua-filter", str(HERE / "tables.lua")]
    out = subprocess.run(
        command, input=markdown, capture_output=True, text=True, env=env, check=False
    )
    if out.returncode:
        raise SystemExit(f"pandoc failed:\n{out.stderr}")
    return out.stdout


def split_source(text: str) -> dict[str, str]:
    """The parts of the Markdown: title, date line, abstract, body, references, appendices."""
    lines = text.split("\n")
    assert lines[0].startswith("# "), lines[0]

    def index(prefix: str) -> int:
        hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        assert len(hits) == 1, (prefix, hits)
        return hits[0]

    abstract, intro = index("## Abstract"), index("## 1. ")
    refs, appendix = index("## References"), index("## Appendix A.")
    date = [line for line in lines[1:abstract] if line.strip()]
    assert len(date) == 1, date
    return {
        "title": lines[0][2:].strip(),
        "date": date[0].strip().rstrip("."),
        "abstract": "\n".join(lines[abstract + 1 : intro]).strip(),
        "body": "\n".join(lines[intro:refs]),
        "references": "\n".join(lines[refs + 1 : appendix]).strip(),
        "appendices": "\n".join(lines[appendix:]),
    }


def number_headings(markdown: str) -> tuple[str, dict[str, str]]:
    """Headings without their numbers and with an id that says the number (`sec-6-4`,
    `app-E`, `app-E-7`), one level up (`##` becomes a section). Returns the ids with their
    numbers."""
    labels: dict[str, str] = {}
    out = []
    for line in markdown.split("\n"):
        if m := re.fullmatch(r"## (\d+)\. (.+)", line):
            labels[f"sec-{m[1]}"] = m[1]
            line = f"# {m[2]} {{#sec-{m[1]}}}"
        elif m := re.fullmatch(r"### (\d+)\.(\d+) (.+)", line):
            labels[f"sec-{m[1]}-{m[2]}"] = f"{m[1]}.{m[2]}"
            line = f"## {m[3]} {{#sec-{m[1]}-{m[2]}}}"
        elif m := re.fullmatch(r"## Appendix ([A-Z])\. (.+)", line):
            labels[f"app-{m[1]}"] = m[1]
            line = f"# {m[2]} {{#app-{m[1]}}}"
        elif m := re.fullmatch(r"### ([A-Z])\.(\d+) (.+)", line):
            labels[f"app-{m[1]}-{m[2]}"] = f"{m[1]}.{m[2]}"
            line = f"## {m[3]} {{#app-{m[1]}-{m[2]}}}"
        else:
            assert not line.startswith("#"), line
        out.append(line)
    return "\n".join(out), labels


def join_displays(latex: str) -> str:
    """A display equation belongs to the paragraph before it, and text after it that starts in
    lower case continues that paragraph. The Markdown has a blank line on both sides."""
    latex = re.sub(r"\n\n([ \t]*)\\\[", r"\n\1\\[", latex)
    return re.sub(r"\\\]\n\n(?=[ \t]*[a-z])", r"\\]\n", latex)


def keep_headings(latex: str) -> str:
    """A heading that is followed at once by a table moves to the next page with the table's
    beginning (`tables.lua` writes how many points that beginning needs)."""

    def one(m: re.Match) -> str:
        # points for the heading with the space around it
        heading = 40 if m[1].startswith("\\subsection") else 56
        return f"\\Needspace{{{int(m[2]) + heading}pt}}\n{m[1]}"

    return re.sub(r"(\\(?:sub)?section\{[^\n]*\n\n)(?=%NEED (\d+)\n)", one, latex)


def cite(latex: str) -> str:
    """`[4]` and `[1, 2, 3]` of the Markdown as `\\cite`."""

    def one(m: re.Match) -> str:
        return "\\cite{" + ",".join(f"r{n.strip()}" for n in m[1].split(",")) + "}"

    latex = re.sub(r"\{\[\}(\d{1,2}(?:, ?\d{1,2})*)\{\]\}", one, latex)
    return re.sub(r"(?<![\\\w{])\[(\d{1,2}(?:, ?\d{1,2})*)\](?!\{)", one, latex)


def link_sections(latex: str, labels: dict[str, str]) -> str:
    """ "section 6.4", "sections 3 to 5" and "appendices B.3 and D.2" as links to those sections."""
    by_number = {number: label for label, number in labels.items()}

    def numbers(m: re.Match) -> str:
        def one(n: re.Match) -> str:
            label = by_number.get(n[0])
            return f"\\hyperref[{label}]{{{n[0]}}}" if label else n[0]

        first = re.match(r"\d+(?:\.\d+)?", m[2])
        label = by_number.get(first[0])
        head = f"\\hyperref[{label}]{{{m[1]} {first[0]}}}" if label else f"{m[1]} {first[0]}"
        return head + re.sub(r"\d+(?:\.\d+)?", one, m[2][first.end() :])

    def appendix(m: re.Match) -> str:
        def one(n: re.Match) -> str:
            label = by_number.get(n[0])
            return f"\\hyperref[{label}]{{{n[0]}}}" if label else n[0]

        first = re.match(APPENDIX_LABEL, m[2])
        label = by_number.get(first[0])
        head = f"\\hyperref[{label}]{{{m[1]} {first[0]}}}" if label else f"{m[1]} {first[0]}"
        return head + re.sub(APPENDIX_LABEL, one, m[2][first.end() :])

    out = []
    for line in latex.split("\n"):
        if not line.startswith(("\\section", "\\subsection")):
            line = SECTION_REFERENCE.sub(numbers, line)
            line = APPENDIX_REFERENCE.sub(appendix, line)
        out.append(line)
    return "\n".join(out)


def bibliography(markdown: str, captions_file: Path) -> str:
    """The numbered list of the References section as a `thebibliography`, with the notes
    before and after it."""
    blocks = [b for b in re.split(r"\n\s*\n", markdown) if b.strip()]
    items = [b for b in blocks if re.match(r"\d+\. ", b)]
    assert len(items) == 1, len(items)
    before = blocks[: blocks.index(items[0])]
    after = blocks[blocks.index(items[0]) + 1 :]
    entries = re.findall(r"^(\d+)\. (.+)$", items[0], flags=re.M)
    assert [int(n) for n, _ in entries] == list(range(1, len(entries) + 1))
    out = ["\\section*{References}", "\\addcontentsline{toc}{section}{References}", ""]
    for block in before:
        out += [pandoc(block, captions_file).strip(), ""]
    out.append("\\begin{thebibliography}{99}")
    out.append("\\RaggedRight\\setlength{\\itemsep}{2pt}")
    for number, text in entries:
        link = r"\\href{https://arxiv.org/abs/\1}{arXiv:\1}"
        entry = re.sub(r"arXiv:(\d{4}\.\d{5})", link, pandoc(text, captions_file).strip())
        out.append(f"\\bibitem{{r{number}}} {entry}")
    out += ["\\end{thebibliography}", ""]
    for block in after:
        out += ["\\noindent " + pandoc(block, captions_file).strip(), ""]
    return "\n".join(out)


def build_tex() -> tuple[str, dict[str, str]]:
    parts = split_source(SOURCE.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        captions_file = Path(tmp) / "captions.lua"
        quoted = ",\n".join("[==[" + c + "]==]" for c in CAPTIONS)
        captions_file.write_text("return {\n" + quoted + "\n}\n")
        abstract = pandoc(parts["abstract"], captions_file).strip()
        body_md, labels = number_headings(parts["body"])
        appendix_md, appendix_labels = number_headings(parts["appendices"])
        labels |= appendix_labels
        # one pandoc run for the body and the appendices, so that the tables are counted once
        mark = "TABSILAPPENDIXMARK"
        main = pandoc(body_md + f"\n\n{mark}\n\n" + appendix_md, captions_file)
        body, appendices = main.split(mark)
        references = bibliography(parts["references"], captions_file)
    tables = main.count("\\caption{")
    assert tables == len(CAPTIONS), (tables, len(CAPTIONS))
    assert body.count("\\caption{") == BODY_TABLES, body.count("\\caption{")
    title = pandoc_inline_title(parts["title"])
    front = "\n".join([
        PREAMBLE,
        f"\\title{{{title}}}",
        f"\\author{{{AUTHOR}}}",
        f"\\date{{{parts['date']}}}",
        "",
        "\\begin{document}",
        "\\maketitle",
        "",
        "\\begin{abstract}",
        "\\noindent " + abstract,
        "\\end{abstract}",
        "",
    ])  # fmt: skip
    text = "\n".join([
        front,
        link_sections(cite(keep_headings(join_displays(body.strip()))), labels),
        "",
        BODY_END,
        "",
        link_sections(cite(references), labels),
        "",
        "\\clearpage",
        "\\begin{appendices}",
        link_sections(cite(keep_headings(join_displays(appendices.strip()))), labels),
        "\\end{appendices}",
        "",
        "\\end{document}",
        "",
    ])  # fmt: skip
    return text, labels


def pandoc_inline_title(title: str) -> str:
    """The title needs no filter: escape what LaTeX reads as a command character."""
    return re.sub(r"([&%$#_])", r"\\\1", title)


def compile_pdf(tex: Path) -> tuple[Path, str, str]:
    """Compile with tectonic into a temporary folder; returns the PDF, the log and the aux."""
    out = Path(tempfile.mkdtemp(prefix="tabsil-paper-"))
    command = ["tectonic", "-X", "compile", "--keep-logs", "--keep-intermediates"]
    run = subprocess.run(
        [*command, "--outdir", str(out), str(tex)], capture_output=True, text=True, check=False
    )
    if run.returncode:
        raise SystemExit(f"tectonic failed:\n{run.stdout[-3000:]}\n{run.stderr[-6000:]}")
    log = (out / f"{NAME}.log").read_text(errors="replace")
    aux = (out / f"{NAME}.aux").read_text(errors="replace")
    return out / f"{NAME}.pdf", log, aux


def check_numbers(aux: str, labels: dict[str, str]) -> None:
    """LaTeX's number of every section is the number the Markdown gives it."""
    found = dict(re.findall(r"\\newlabel\{((?:sec|app)-[\w-]+)\}\{\{([^}]*)\}", aux))
    wrong = {k: (v, found.get(k)) for k, v in labels.items() if found.get(k) != v}
    assert not wrong, f"section numbers differ from the Markdown's: {wrong}"


def body_pages(aux: str) -> float:
    """The pages that the main body fills: the full pages before its last one, and the share
    of the last one down to the end of the conclusion."""
    page = re.search(r"\\newlabel\{body-end\}\{\{[^}]*\}\{(\d+)\}", aux)
    y = re.search(r"\\zref@newlabel\{bodyend\}\{\\posy\{(\d+)\}\}", aux)
    assert page and y, "the end of the main body was not found in the compilation"
    share = (TEXT_TOP - int(y[1]) / 65536) / TEXT_HEIGHT
    return int(page[1]) - 1 + min(max(share, 0.0), 1.0)


def section_pages(aux: str) -> str:
    """Where each section and appendix starts, for the log of the build."""
    found = re.findall(r"\\newlabel\{((?:sec|app)-[\w]+)\}\{\{([^}]*)\}\{(\d+)\}", aux)
    return ", ".join(f"{number} p.{page}" for label, number, page in found)


def report(log: str) -> None:
    overfull = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)]
    missing = sorted(set(re.findall(r"Missing character: There is no (.) ", log)))
    undefined = re.findall(r"Reference `([^']+)' on page", log)
    undefined = sorted(set(undefined + re.findall(r"Citation `([^']+)'", log)))
    worst = f" (worst {max(overfull):.1f}pt)" if overfull else ""
    print(f"overfull boxes: {len(overfull)}{worst}")
    print(f"missing characters: {missing or 'none'}")
    print(f"undefined references: {undefined or 'none'}")
    assert not missing and not undefined


def main() -> None:
    for tool in ("pandoc", "tectonic"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} is not on the PATH")
    text, labels = build_tex()
    tex = HERE / f"{NAME}.tex"
    tex.write_text(text)
    print(f"{tex.relative_to(HERE.parents[2])}: {len(text.splitlines())} lines")
    if "--tex-only" in sys.argv:
        return
    pdf, log, aux = compile_pdf(tex)
    check_numbers(aux, labels)
    report(log)
    print(f"sections start at: {section_pages(aux)}")
    used = body_pages(aux)
    print(f"main body: {used:.2f} pages of {BODY_PAGES}")
    target = HERE / f"{NAME}.pdf"
    shutil.copyfile(pdf, target)
    assert used <= BODY_PAGES or "--draft" in sys.argv, "the main body is too long"
    if "--keep-build" in sys.argv:
        print(f"build folder: {pdf.parent}")
    else:
        shutil.rmtree(pdf.parent)
    print(f"{target.relative_to(HERE.parents[2])}: {target.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
