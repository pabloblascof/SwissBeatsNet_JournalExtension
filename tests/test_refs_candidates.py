"""Consistency checks for the candidate bibliography and the R10 literature note.

No network access: the checks are structural. Each entry of paper/refs_candidates.bib must carry a
resolvable identifier (DOI, arXiv eprint or URL), a title and a year, and keys must be unique. Every
citation key used in docs/journal/research/R10_sota_landscape.md must exist in the bibliography, except
the legacy keys that the note mentions only to say they are superseded.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "paper" / "refs_candidates.bib"
NOTE = ROOT / "docs" / "journal" / "research" / "R10_sota_landscape.md"

# keys of the untracked root refs.bib / paper/refs.bib that R10 names only as superseded, and dataset names
LEGACY_OR_NOT_KEYS = {
    "BiomarkerPretraining2026", "ReliabilityAware2026", "jidling2023chagas", "marin2015benefit",
    "na2024stmem", "CPSC2018",
}

ENTRY_RE = re.compile(r"^@(\w+)\{([^,\s]+),\n(.*?)\n\}", re.M | re.S)
KEYLIKE_RE = re.compile(r"\b([A-Za-z][A-Za-z]+(?:19|20)\d\d[A-Za-z]*)\b")


def _entries():
    text = BIB.read_text(encoding="utf-8")
    return [(m.group(1).lower(), m.group(2), m.group(3)) for m in ENTRY_RE.finditer(text)]


def _field(body, name):
    m = re.search(rf"^\s*{name}\s*=\s*(.+?),?\s*$", body, re.M | re.I)
    return m.group(1) if m else None


@pytest.fixture(scope="module")
def entries():
    assert BIB.exists(), BIB
    out = _entries()
    assert out, "no entries parsed"
    return out


def test_entry_count_matches_at_signs(entries):
    text = BIB.read_text(encoding="utf-8")
    n_at = len(re.findall(r"^@\w+\{", text, re.M))
    assert n_at == len(entries)


def test_keys_unique(entries):
    keys = [k for _, k, _ in entries]
    dups = sorted({k for k in keys if keys.count(k) > 1})
    assert not dups, dups


def test_every_entry_has_title_year_and_identifier(entries):
    bad = []
    for etype, key, body in entries:
        title = _field(body, "title")
        year = _field(body, "year")
        ident = _field(body, "doi") or _field(body, "eprint") or _field(body, "url")
        if not (title and year and ident):
            bad.append(key)
        elif not re.search(r"(19|20)\d\d", year):
            bad.append(key)
    assert not bad, bad


def test_every_entry_says_how_it_was_verified():
    text = BIB.read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=@\w+\{)", text)
    unverified = []
    for prev, block in zip(blocks[:-1], blocks[1:]):
        key = re.match(r"@\w+\{([^,]+),", block).group(1)
        tail = prev.strip().splitlines()[-4:]
        if not any(line.startswith("% verified:") for line in tail):
            unverified.append(key)
    assert not unverified, unverified


def test_braces_balanced(entries):
    bad = [key for _, key, body in entries if body.count("{") != body.count("}")]
    assert not bad, bad


def test_note_cites_only_known_keys(entries):
    keys = {k for _, k, _ in entries}
    note = NOTE.read_text(encoding="utf-8")
    cited = set(KEYLIKE_RE.findall(note))
    unknown = sorted(c for c in cited if c not in keys and c not in LEGACY_OR_NOT_KEYS)
    assert not unknown, unknown


