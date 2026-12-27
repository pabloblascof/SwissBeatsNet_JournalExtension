"""Display names of the 2026-12-26 revision, applied to every generated table.

The registry, configs and selection records keep their internal model codes (E1, arm C, arm M, anchor); the
manuscript names the models SwissBeatsNet, SwissBeatsNet (original), SwissBeatsNet (in-domain only) and
SwissBeatsNet (MIMIC-IV-ECG only). :func:`relabel_file` rewrites the printed text of a generated table (never its
``%`` comment lines and never a number) so that every table uses those names, and American spelling.

Selection-program tables keep their candidate codes (E1, E1r, X1, W3, ...): a code names a candidate in the
selection record, not a model of the paper. Only the arms they compare against are renamed there.
"""
from __future__ import annotations

import re
from pathlib import Path

#: Tables whose E-codes are selection candidates, not the paper's model (2026-12-26 revision: keep the codes).
CANDIDATE_TABLES = frozenset({"tab_selection", "battery"})

#: (pattern, replacement), applied in order to every non-comment line. Specific phrases come first.
COMMON: tuple[tuple[str, str], ...] = (
    (r"CinC encoder \(entry 2813; fixed input\)", "SwissBeatsNet (original; fixed input)"),
    (r"CinC encoder \(entry 2813\)", "SwissBeatsNet (original)"),
    (r"CinC enc\.", "SwissBeatsNet (original)"),
    (r"CinC encoder", "SwissBeatsNet (original)"),
    (r"CinC head \(anchor recipe; reference\)", "Original head (reference)"),
    (r"CinC head", "Original head"),
    (r"CinC recipe", "original recipe"),
    (r"SwissBeatsNet \(entry 2813, CinC\)", "SwissBeatsNet (original)"),
    (r"arm M \(MIMIC-IV-ECG\)", "MIMIC-IV-ECG only"),
    (r"\barm C pilot\b", "in-domain-only pilot"),
    (r"\barm C\b", "in-domain only"),
    (r"\barm M\b", "MIMIC-IV-ECG only"),
    (r"\bAnchor\b", "Original"),
    # "held-out" now means the hidden-cohort evaluation; a fold or corpus is "left out"
    (r"\bheld out\b", "left out"), (r"\bHeld out\b", "Left out"),
    (r"registered recipe", "SwissBeatsNet recipe"),
    # American spelling (the manuscript's)
    (r"Optimiser", "Optimizer"), (r"optimiser", "optimizer"),
    (r"Synthesised", "Synthesized"), (r"synthesised", "synthesized"),
    (r"Centred", "Centered"), (r"centred", "centered"),
    (r"Normalised", "Normalized"), (r"normalised", "normalized"),
    (r"Regulariser", "Regularizer"), (r"regulariser", "regularizer"),
    (r"initialis", "initializ"), (r"Initialis", "Initializ"),
    (r"organis", "organiz"), (r"Organis", "Organiz"),
)

#: Model names; not applied to :data:`CANDIDATE_TABLES`.
MODELS: tuple[tuple[str, str], ...] = (
    (r"Registered recipe \(E1\)", "SwissBeatsNet"),
    (r"E1, registered model \(every training record\)", "SwissBeatsNet (every training record)"),
    (r"E1 stage 2 \(M continued on our corpora\)", "SwissBeatsNet, stage 2 (stage 1 continued on our corpora)"),
    (r"M = E1 stage 1 \(MIMIC-IV-ECG only\)", "SwissBeatsNet (MIMIC-IV-ECG only), stage 1"),
    (r"MIMIC-only encoder \(M\)", "SwissBeatsNet (MIMIC-IV-ECG only)"),
    (r"Arm C \(our corpora\)", "SwissBeatsNet (in-domain only)"),
    (r"\bArm C\b", "SwissBeatsNet (in-domain only)"),
    (r"\bE1\b(?!r)", "SwissBeatsNet"),
)


def relabel_text(text: str, table: str) -> str:
    rules = COMMON + (() if table in CANDIDATE_TABLES else MODELS)
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("%"):
            out.append(line)
            continue
        for pat, rep in rules:
            line = re.sub(pat, rep, line)
        out.append(line)
    return "\n".join(out)


def relabel_file(path: Path) -> None:
    path = Path(path)
    if path.name == "macros.tex" or not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    new = relabel_text(text, path.stem)
    if new != text:
        path.write_text(new, encoding="utf-8")
