"""Rule 1 lint: no number typed into ``paper/main.tex`` or ``paper/sections/*.tex``.

Every result reaches the manuscript through a macro of ``paper/tables/macros.tex`` or an
``\\input{tables/...}`` file, both generated from ``results/registry.jsonl`` (project rule 1). This
script scans the prose for numerals that arrive any other way and classifies each one.

Removed before scanning (allowed by construction): comments; macro names; the arguments of ``\\ref``,
``\\label``, the ``\\cite`` family, ``\\input``, ``\\includegraphics``, ``\\begin``/``\\end``, box and
length commands, ``\\texttt`` (identifiers such as ``L2_P2_gap``) and ``\\blocked[...]`` markers;
LaTeX lengths (``600pt``, ``0.8\\textheight``); identifiers with a digit attached to a letter
(``E1``, ``P-1``, ``D-047``, ``S7.5``, ``T3``); four-digit years.

Each remaining numeral is classified:

* ``LIT``    -- a literature figure: a citation on the same or an adjacent line, or a ``% LIT`` marker in
  the same paragraph (10_SECTION_PLAN 0.3 item 3). Allowed; listed for the authors.
* ``CONST``  -- a design constant or pre-declared threshold on a line marked ``% CONST``; or any integer
  or one-decimal value (sampling rates, durations, fold counts, ``95\\%``). Allowed; listed for review.
* ``METRIC`` -- a metric-like literal with no citation: a decimal with two or more fractional digits
  (``0.525``, ``0.05``) or a decimal percentage (``91.2\\%``). **Fails the lint**: generate it as a
  macro, cite it, or mark a genuine pre-declared constant ``% CONST: <source>``.

    python -m scripts.paper.lint_numbers            # main.tex + sections; exit 1 on METRIC
    python -m scripts.paper.lint_numbers --strict   # also fail on unmarked CONST numerals
    python -m scripts.paper.lint_numbers --json     # machine-readable (BUILD_REPORT)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FILES = [REPO_ROOT / "paper" / "main.tex", *sorted((REPO_ROOT / "paper" / "sections").glob("*.tex")),
                 *[f for f in [REPO_ROOT / "paper" / "supplement.tex"] if f.exists()],
                 *sorted((REPO_ROOT / "paper" / "supplement").glob("*.tex")),
                 *[f for f in [REPO_ROOT / "paper" / "report.tex"] if f.exists()],
                 *sorted((REPO_ROOT / "paper" / "report").glob("*.tex"))]

_COMMENT = re.compile(r"(?<!\\)%.*$")
_LIT_MARK = re.compile(r"(?<!\\)%\s*LIT\b")
_CONST_MARK = re.compile(r"(?<!\\)%\s*CONST\b")
_CITE = re.compile(r"\\cite[a-zA-Z]*\*?")
_UNITS = r"(?:pt|em|ex|cm|mm|in|bp|sp|pc|mu|dd|cc)\b"
_LENGTH_CMDS = r"\\(?:textwidth|linewidth|textheight|columnwidth|paperwidth|paperheight|baselineskip|tabcolsep|hsize|vsize)"

# Commands whose (brace / bracket) arguments are dropped entirely before scanning.
_DROP_ARGS = ("ref", "eqref", "pageref", "autoref", "label", "input", "include", "includegraphics", "begin",
              "end", "texttt", "url", "href", "resizebox", "fitBox", "resFitTable", "hspace", "vspace",
              "setlength", "addtolength", "rule", "raisebox", "parbox", "makebox", "scalebox", "bibliography",
              "bibliographystyle", "usepackage", "documentclass", "newcommand", "providecommand",
              "renewcommand", "cite", "citep", "citet", "citealp", "citealt", "citeauthor", "citeyear",
              "citeyearpar", "nocite", "orcid", "email", "blocked", "minipage", "multicolumn", "multirow",
              "cmidrule", "arraystretch", "fontsize", "selectfont", "doi")
_IDENT = re.compile(r"(?<![\w])[A-Za-z]+-?\d+(?:[.:-]\d+)*[A-Za-z]*")   # E1, P-1, D-047, S7.5, T3, R11
_YEAR = re.compile(r"(?<![\d.])(?:19|20)\d\d(?!\d|\.\d)")
_NUM = re.compile(r"(?<![\w.\\])[-+]?\d+(?:\{,\}\d{3}|,\d{3})*(?:\.\d+)?(?:\\%|\\,?%)?")


@dataclass
class Hit:
    file: str
    line: int
    token: str
    cls: str        # LIT | CONST | METRIC
    context: str


def _drop_command_args(s: str) -> str:
    """Remove ``\\cmd[opt]{arg}{arg}`` for the commands in _DROP_ARGS (nested braces handled)."""
    out, i, n = [], 0, len(s)
    rx = re.compile(r"\\(" + "|".join(sorted(_DROP_ARGS, key=len, reverse=True)) + r")\*?(?![A-Za-z])")
    while i < n:
        m = rx.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        j = m.end()
        while j < n:
            k = j
            while k < n and s[k] in " \t":
                k += 1
            if k < n and s[k] in "[{":
                close = "]" if s[k] == "[" else "}"
                depth, k2 = 0, k
                while k2 < n:
                    c = s[k2]
                    if c == "\\":
                        k2 += 2
                        continue
                    if c == s[k]:
                        depth += 1
                    elif c == close:
                        depth -= 1
                        if depth == 0:
                            break
                    k2 += 1
                j = k2 + 1
            else:
                break
        out.append(" " + "\n" * s.count("\n", m.start(), j))   # keep line numbers
        i = j
    return "".join(out)


def scrub(text: str) -> str:
    """The prose with every allowed construct removed (comments, arguments, lengths, identifiers, years)."""
    s = _drop_command_args(text)
    s = re.sub(r"[-+]?\d*\.?\d+[ \t]*" + _UNITS, " ", s)
    s = re.sub(r"[-+]?\d*\.?\d+[ \t]*" + _LENGTH_CMDS, " ", s)
    s = re.sub(r"\\[A-Za-z]+", " ", s)                        # macro names (letters only)
    s = _IDENT.sub(" ", s)
    s = _YEAR.sub(" ", s)
    return s


def classify(token: str) -> str:
    t = token.replace("\\%", "%").replace("\\,", "")
    if re.fullmatch(r"[-+]?\d*\.\d{2,}%?", t) or re.fullmatch(r"[-+]?\d+\.\d+%", t):
        return "METRIC"
    return "CONST"


def lint_text(text: str, name: str = "<text>") -> list[Hit]:
    """Classify every typed numeral of one LaTeX source."""
    raw = text.splitlines()
    hits: list[Hit] = []
    # Strip comments per line, then scrub the whole file at once (arguments may span lines); the scrub keeps
    # every newline, so line numbers survive.
    no_comments = [_COMMENT.sub("", ln) for ln in raw]
    para, k = [], 0
    for ln in raw:                       # paragraph index of each line (blank lines separate paragraphs)
        k += not ln.strip()
        para.append(k)
    lit_paras = {para[i] for i, ln in enumerate(raw) if _LIT_MARK.search(ln)}
    scrubbed = scrub("\n".join(no_comments)).split("\n")
    assert len(scrubbed) == len(raw), "scrub must preserve line numbers"
    for i, ln in enumerate(scrubbed):
        for m in _NUM.finditer(ln):
            tok = m.group(0).strip()
            if not re.search(r"\d", tok):
                continue
            window = no_comments[max(0, i - 1): i + 2]
            lit = any(_CITE.search(w) for w in window) or para[i] in lit_paras
            const_mark = bool(_CONST_MARK.search(raw[i]))
            cls = "LIT" if lit else ("CONST" if (const_mark or classify(tok) == "CONST") else "METRIC")
            hits.append(Hit(name, i + 1, tok, cls, raw[i].strip()[:160]))
    return hits


def lint_files(files: list[Path]) -> list[Hit]:
    hits: list[Hit] = []
    for f in files:
        rel = str(f.relative_to(REPO_ROOT)) if f.is_absolute() and REPO_ROOT in f.parents else str(f)
        hits += lint_text(f.read_text(encoding="utf-8"), rel)
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="default: paper/main.tex and paper/sections/*.tex")
    ap.add_argument("--strict", action="store_true", help="also fail on unmarked CONST numerals")
    ap.add_argument("--json", action="store_true", help="print every hit as JSON")
    ap.add_argument("--quiet", action="store_true", help="print only the summary and failures")
    a = ap.parse_args(argv)
    files = [f.resolve() for f in a.files] if a.files else DEFAULT_FILES
    hits = lint_files(files)
    if a.json:
        print(json.dumps([asdict(h) for h in hits], indent=1))
    fails = [h for h in hits if h.cls == "METRIC" or (a.strict and h.cls == "CONST")]
    counts = {c: sum(1 for h in hits if h.cls == c) for c in ("METRIC", "LIT", "CONST")}
    if not a.json:
        if not a.quiet:
            for c in ("LIT", "CONST"):
                for h in (x for x in hits if x.cls == c):
                    print(f"  {c:6s} {h.file}:{h.line}: {h.token}")
        for h in fails:
            print(f"  FAIL   {h.file}:{h.line}: {h.token}    | {h.context}")
        print(f"lint_numbers: {len(files)} file(s); METRIC {counts['METRIC']} (fail), LIT {counts['LIT']}, "
              f"CONST {counts['CONST']}" + (" [strict]" if a.strict else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
