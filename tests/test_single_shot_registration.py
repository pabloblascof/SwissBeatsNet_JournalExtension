"""The manuscript's registration text must match REGISTRATION_v2.md section 7 word for word.

Since the 2026-11-13 cut to the journal's length (docs/paper_handoff/11_PAPER_STRATEGY.md section 2), the
verbatim restatement lives in the supplement's Registrations section (``paper/supplement.tex``,
``sup:registrations``); Methods (``sec:single-shot``) keeps a short summary that points to it. The registration is
the authority: if a bullet is added or a number corrected there, the paper must follow. This test expands the
generated macros (``paper/tables/macros.tex``), strips LaTeX and Markdown markup, drops the decision-log
pointers the paper deliberately omits (``D-074``, ``(§3)``), and requires every bullet of section 7 -- each
top-level prediction with its sub-bullets, flattened -- to appear as a contiguous token run in the subsection.
Punctuation and case are ignored; words, numbers and their signs are not.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REGISTRATION = REPO / "docs" / "registrations" / "REGISTRATION_v2.md"
SUPPLEMENT = REPO / "paper" / "supplement.tex"
MACROS = REPO / "paper" / "tables" / "macros.tex"

_TOKEN = re.compile(r"[+\-]?\d+(?:\.\d+)?|[a-z]+")


def _tokens(text: str) -> str:
    text = text.replace("\u2212", "-").replace("\u2013", "-").lower()
    return " ".join(_TOKEN.findall(text))


def _macros() -> dict[str, str]:
    out = {}
    for line in MACROS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", line)
        if m:
            out[m.group(1)] = re.sub(r"\\ensuremath\{([^{}]*)\}", r"\1", m.group(2))
    return out


def _latex_plain(tex: str, macros: dict[str, str]) -> str:
    tex = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())
    tex = re.sub(r"\(section~\\ref\{[^}]*\}\)", "", tex)
    tex = tex.replace("\\pm", "\u00b1").replace("\\times", "\u00d7")
    tex = re.sub(r"\\([A-Za-z]+)(?:\{\})?", lambda m: macros.get(m.group(1), "\\" + m.group(1)), tex)
    tex = tex.replace("\\allowbreak", "").replace("\\_", "_").replace("\\%", "%").replace("~", " ")
    tex = re.sub(r"\\(?:texttt|textbf|emph)\{([^{}]*)\}", r"\1", tex)
    return tex


def _single_shot_text() -> str:
    tex = SUPPLEMENT.read_text(encoding="utf-8")
    start = tex.index("\\label{sup:registrations}")
    end = tex.find("\\section", start)
    return _latex_plain(tex[start:end if end > 0 else None], _macros())


def _registration_bullets() -> list[str]:
    md = REGISTRATION.read_text(encoding="utf-8")
    sec = md.split("\n## 7.", 1)[1].split("\n## ", 1)[0]
    bullets, cur = [], None
    for line in sec.splitlines():
        if line.startswith("- "):
            if cur is not None:
                bullets.append(cur)
            cur = line[2:]
        elif cur is not None and line.startswith("  "):
            cur += " " + re.sub(r"^\s*-\s+", "", line)
        elif cur is not None:
            bullets.append(cur)
            cur = None
    if cur is not None:
        bullets.append(cur)
    clean = []
    for b in bullets:
        b = b.replace("**", "").replace("`", "")
        b = re.sub(r"\s*\(D-\d+\)", "", b)
        b = re.sub(r",\s*D-\d+,", ",", b)
        b = re.sub(r"\s*\(§\d+\)", "", b)
        clean.append(b)
    return clean


def test_registration_section7_has_the_three_predictions():
    bullets = _registration_bullets()
    assert [b.split(" ", 1)[0] for b in bullets] == ["P-1", "P-2", "P-3"]


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_each_registered_prediction_appears_word_for_word(idx):
    bullet = _registration_bullets()[idx]
    paper = _tokens(_single_shot_text())
    want = _tokens(bullet)
    assert want in paper, (
        f"REGISTRATION_v2.md section 7 bullet {bullet.split(' ', 1)[0]} is not restated word for word in "
        f"sec:single-shot.\nregistration: {want}\npaper:        {paper}")


def test_closing_rule_is_restated():
    assert _tokens("Each prediction is reported as held or not held, whichever way it falls.") in _tokens(
        _single_shot_text())
