"""Schematic diagrams of the journal paper, drawn in TikZ and compiled reproducibly.

Five diagrams, each a standalone TikZ source in ``scripts/paper/diagrams/<name>.tex``
sharing ``sbn_diagram_style.tex`` (``paper/figures/`` holds only the build outputs):

``model_schematic``      the registered model ``model_v2c``: two-stage
                         self-supervised pretraining, the per-lead MAE objective,
                         and inference (input guard, preprocessing, frozen
                         encoder, 12 per-lead heads, mean logit, sigmoid).
``cohort_map``           the training corpora, MIMIC-IV-ECG (pretraining only) and
                         the three hidden test cohorts, side by side (full report only;
                         the paper uses ``fig_design`` and Table 1 instead).
``evaluation_protocol``  the frozen patient-disjoint 5 x 4 folds, which data each
                         stage reads, and the path to the single shot.
``s4c_flow``             the S4C programme as a decision flow (waves A-D).
``diagnosis_argument``   the paper's argument (not included in any document at present).

IOP figure rules, applied as :mod:`scripts.paper.figstyle` applies them to the matplotlib figures: every diagram is
drawn at its final width (:data:`WIDTHS_CM`: 15 cm double column, 8.5 cm single), all text is 8-12 pt at that size,
and the only face is TeX Gyre Heros (Helvetica family), embedded. :func:`check_pdf` verifies the three on every
compiled PDF and :func:`build` refuses a diagram that breaks one. The figure texts use the display names of
figstyle (``Registered model``, ``CinC entry 2813``, ``In-domain pretraining``, ``MIMIC-IV-ECG only``), never the
internal labels; :func:`display_numbers` rewrites the few generated values that carry maths or an internal
abbreviation (a learning rate as a power of ten, ``an.`` for analogue) into plain text before they reach TeX.

``build(out_dir)`` copies its sources (the five diagrams and the style file; other
diagrams in the same directory, e.g. ``label_dag.tex``, belong to other generators)
to a temporary directory, writes
``sbn_colours.tex`` (from :mod:`scripts.paper.figstyle`) and ``sbn_numbers.tex``
(:mod:`scripts.paper.figs._diagram_numbers`: registry rows, cited papers,
configs and committed read-outs), compiles every diagram with
``scripts/paper/tex.sh`` (tectonic) into ``out_dir/<name>.pdf`` plus a 300-dpi
PNG preview, and writes ``out_dir/<name>.caption.md`` listing the source of
every number the diagram prints. Nothing is written into the source directory.
A number that cannot be resolved prints as ``n.r.`` and is named in the
caption's notes.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import sys
import tempfile
import zlib
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper.figs import _diagram_numbers as N  # noqa: E402

SRC_DIR = REPO_ROOT / "scripts" / "paper" / "diagrams"
STYLE = "sbn_diagram_style.tex"
GENERATED = ("sbn_colours.tex", "sbn_numbers.tex")
#: Fixed timestamp for the PDF metadata (tectonic honours SOURCE_DATE_EPOCH): a rebuild is byte-stable.
SOURCE_DATE_EPOCH = "1767225600"  # 2026-01-01T00:00:00Z

_NUMBER_KEY = re.compile(r"\\sbn[nv]\{([a-z0-9\-]+)\}")

#: IOP final figure widths (cm), as in :data:`scripts.paper.figstyle.WIDTHS_CM`.
WIDTHS_CM = dict(fs.WIDTHS_CM)
#: Smallest text a diagram may print, in PostScript points (bp), as :data:`scripts.paper.figstyle.MIN_TEXT_PT`.
MIN_TEXT_BP = float(fs.MIN_TEXT_PT)
#: Tallest diagram (cm): a supplementary figure plus its caption must fit the text block.
MAX_HEIGHT_CM = float(fs.MAX_HEIGHT_CM)
#: Embedded faces allowed in a diagram: the Helvetica family only (TeX Gyre Heros, Nimbus Sans, Helvetica).
ALLOWED_FONT = re.compile(r"^(?:[A-Z]{6}\+)?(?:TeXGyreHeros|NimbusSans|Helvetica)[-A-Za-z]*$")

#: Display wording of generated texts that carry an internal abbreviation (S4C guard labels of
#: ``_diagram_numbers.GUARD_LABELS``): the figure spells the cohort analogue out.
DISPLAY_REWRITES = (
    ("ELSA an.", "ELSA-Brasil analogue"),
    ("REDS-II an.", "REDS-II analogue"),
    ("SaMi-Trop\\,3 an.", "SaMi-Trop\\,3 analogue"),
)
_POW10 = re.compile(r"^\$(?:(?P<m>[0-9.]+)\{\\times\})?10\^\{(?P<e>-?\d+)\}\$$")


@dataclass(frozen=True)
class Diagram:
    name: str
    caption: str
    sources: tuple[str, ...]
    notes: Optional[str] = None
    #: number keys printed through a macro argument (e.g. ``\\cand{..}{wa-e1}``) are found by prefix
    key_prefixes: tuple[str, ...] = ()


DIAGRAMS: tuple[Diagram, ...] = (
    Diagram(
        "model_schematic",
        "The registered model (`model_v2c`). (a) Self-supervised pretraining in two stages with one "
        "objective: a ViT-Base masked autoencoder encodes each of the 12 leads separately with shared weights "
        "(45 patches of 0.2 s per lead, 90% masked), a 4-block decoder reconstructs the masked patches "
        "(reconstruction term), and an alignment term pulls the 12 per-lead embeddings together; the loss is "
        "reconstruction plus beta times alignment. Stage 1 trains from random initialization on MIMIC-IV-ECG only; stage 2 continues "
        "on every training record of CODE-15%, SaMi-Trop and PTB-XL, without labels. (b) Inference: the input "
        "guard makes non-standard records scoreable, the preprocessing is the CinC entry's, the frozen encoder "
        "reads each lead's CLS (left SEP) token, 12 per-lead MLP heads give 12 logits, and their mean is the "
        "score. Badges mark what differs from the CinC entry 2813, whose encoder has the same architecture and "
        "objective but an unresolved pretraining corpus (D-047). Corpora carry their fixed markers.",
        ("docs/registrations/REGISTRATION_v2.md section 2 (manifest of model_v2c)",
         "configs/own_encoder/m_mse.yaml, configs/own_encoder/final_mc_mse.yaml, configs/anchor_rebaseline.yaml",
         "src/container/journal_model.py (ANCHOR_ENCODER_ARCH, ANCHOR_PREPROC, encode, EnsembleHead), "
         "src/container/input_guard.py, team/data.py (load_and_process_signal, team_process)",
         "docs/paper_handoff/03_MODEL_AND_ARCHITECTURE.md sections 1-5 (objective, CLS token, head)",
         "DECISIONS D-010 (probability = sigmoid of the logit), D-025 (any-positive labels), D-047 (good_disco "
         "corpus unresolved), D-048 (MIMIC-IV-ECG for pretraining only), D-074 (input guard), D-092 (one registered "
         "model, no stack)"),
        notes="Every hyperparameter is read from the config files at build time; the record counts are "
              "S9.diagrams registry rows. 2813 wrote the raw ensemble logit as its probability (D-010) and was "
              "trained on per-exam labels; model_v2c outputs sigmoid(logit) and labels the top 5% of its "
              "training-pool scores positive (REGISTRATION_v2.md section 2).",
    ),
    Diagram(
        "cohort_map",
        "Data used for development and evaluation. Left: the three training corpora (held), and MIMIC-IV-ECG, "
        "used only without labels for stage-1 pretraining. Right: the three hidden test cohorts, never released; "
        "only the organisers' description and published scores are available. Cohorts carry their fixed markers. "
        "The bars show the share of Chagas-positive records (dark fill) on a linear scale (for CODE-15%, records of a patient with any positive "
        "self-report, D-025; scored prevalence for the hidden cohorts). The negative class outside CODE-15% is "
        "entirely European (PTB-XL) and the confirmed positives are entirely SaMi-Trop: sampling rate and "
        "duration single out PTB-XL and so predict a negative label, while they cannot separate SaMi-Trop from "
        "CODE-15%. No training corpus is recorded at 300 Hz, the source rate of REDS-II and ELSA-Brasil and one "
        "of the rates of SaMi-Trop 3. In REDS-II and SaMi-Trop 3 the organisers replicated the negatives to a "
        "prevalence of about 2% and perturbed every record, positive and negative, with noise, device filters "
        "and resampling to various rates; ELSA-Brasil was not replicated or perturbed.",
        ("docs/paper_handoff/02_DATA.md sections 2-3, 7, 10.1 (acquisition parameters are label-informative), 11",
         "DECISIONS D-004 (SaMi-Trop recorded at 400 Hz; no converter resamples), D-035 (record duration is a "
         "label shortcut inside CODE-15%)",
         "DECISIONS D-025 (any-positive), D-048/D-049 (MIMIC-IV-ECG admitted for pretraining only)",
         N.CITATIONS["Reyna2025"], N.CITATIONS["Sabino2013"], N.CITATIONS["Schmidt2015"], N.CITATIONS["Cardoso2016"],
         "data/manifests/mimic_iv_ecg.json (MIMIC-IV-ECG v1.0, US Beth Israel Deaconess records)"),
        notes="Hidden-cohort counts, rates and prevalences are quoted from the organisers' paper, not from data "
              "we hold. The rates are those the organisers state for each cohort ('the sampling frequency is "
              "300 Hz' for REDS-II and ELSA-Brasil; for SaMi-Trop 3 it 'varies, including 300 Hz, 500 Hz, 600 Hz, "
              "and 1000 Hz'). 'For both Chagas-positive and Chagas-negative records' of REDS-II and SaMi-Trop 3 "
              "the organisers in addition 'added small amounts of various forms of noise, applied filters that "
              "are representative of different ECG devices, and resampled the data to different sampling "
              "frequencies', so the scored REDS-II records are not all at 300 Hz. The "
              "identity of SaMi-Trop 3 beyond that description awaits the authors' confirmation (12 section 2.1; "
              "R8 section 1.1), so the figure states nothing more about its population. Population descriptions: "
              "REDS-II from Sabino et al. 2013, ELSA-Brasil from Schmidt et al. 2015, SaMi-Trop from Cardoso et al. "
              "2016, CODE-15% as a telehealth corpus [S]. CODE-15% positives use the any-positive policy (D-025): every "
              "record of a patient with at least one self-reported positive exam is positive. Per exam, 6,559 of "
              "the 342,755 CODE-15% records are self-reported positive (registry S9.biases:n_records_label_pos_code15 "
              "/ count, n_total; run analysis_biases_labels), against the 10,223 any-positive records drawn.",
    ),
    Diagram(
        "evaluation_protocol",
        "Evaluation protocol. (a) The frozen patient-disjoint split: five outer folds (stratified by source, "
        "ever-positive, age band and sex) and one global four-way inner assignment. For reporting fold $k$ the "
        "other four outer folds form the training pool; inner fold 3 of that pool is held out of the fold's "
        "encoder pretraining and is the selection set. (b) Which data each stage reads: selection never reads a "
        "reporting fold, and reporting folds were read only after each pre-declared decision. (c) From "
        "pre-declared rules to the single containerized run on the hidden cohorts.",
        ("configs/splits/frozen_splits.json (immutable; D-016, D-018); src/data/splits.py",
         "src/run.py (plan_rows, inner_eval_fold, assert_no_leakage); src/objectives/pretrain_full.py "
         "(plan_signal_cache_rows: val_inner_fold 3)",
         "docs/journal/S4C_IMPROVE.md section 3 and amendments A2, C1, D1; docs/paper_handoff/04 section 2",
         "docs/registrations/REGISTRATION_v2.md sections 1, 5, 6 (mode (c), C1/C2); DECISIONS D-011, D-021, D-059, "
         "D-067, D-084, D-087, D-091, D-092, D-094"),
        notes="Fold-k encoders (in-domain pretraining and the registered model's fold-wise encoders) are "
              "pretrained on the pool minus inner fold 3 (run.json n_train_rows equals the registered "
              "n_records_pretrain_f<k>). The CinC head recipe has no selection and is fitted on the whole pool for "
              "reporting runs. The registered model's all-data fit and its head saw every training record; "
              "their only held-out evaluation is the single run, which is a human action "
              "(docs/registrations/REGISTRATION_v2.md section 5; docs/journal/AUTHOR_ACTIONS.md).",
    ),
    Diagram(
        "s4c_flow",
        "The S4C programme as a decision flow. Every wave was declared before its results existed and was "
        "judged on inner fold 3 only, paired by (outer fold, head seed) and clustered by fold. Each row gives "
        "the candidate, the mean paired gain on the primary composite (T3 for waves A and B, the demographically "
        "matched T3m for waves C and D), the folds with a positive gain, and the outcome under the declared "
        "rule. Every candidate read is shown; one encoder change (candidate E1: MIMIC-IV-ECG pretraining continued "
        "on the pool) passed at tier 1, and after the authors dropped stacking (D-092) it became the registered "
        "model (blue circle). The start, in-domain pretraining, is the CinC recipe pretrained on each fold's pool.",
        ("docs/journal/S4C_IMPROVE.md (rules, amendments A1-A3, B1-B4, C1, D1)",
         "docs/paper_handoff/12_S4C_PROGRAMME_AND_FINAL_MODEL.md section 5",
         "DECISIONS D-084, D-085, D-087, D-091, D-092, D-094"),
        notes="The candidate gains are read from the committed read-out files; each is the fold-clustered mean of "
              "paired differences of registry rows on inner fold 3 (E1-containing candidates on folds 1-4, fold 0 "
              "having been the E1 pilot). The registered-model box quotes the reporting-fold confirmation "
              "(5 folds x 3 head seeds, t interval over folds), read only after the decisions. Tier 2 licenses "
              "the container choice only, never a claim (S4C_IMPROVE.md A2 item 4). Guard labels name the "
              "internal analogue of a hidden cohort in full (read-outs: 'an.'). Figure texts use display names: "
              "in-domain pretraining (arm C), MIMIC-IV-ECG-only encoder (arm M); candidate codes are the "
              "programme's row identifiers.",
        key_prefixes=("wa-", "wb-", "wc-", "wd-", "conf-", "s4c-"),
    ),
    Diagram(
        "diagnosis_argument",
        "The argument of the paper. (a) The training positives are enriched for cardiac damage: inside "
        "CODE-15%, positive records carry RBBB far more often than negative ones and are less often free of "
        "the six labelled conduction abnormalities (dark fill: positive records; light: negative). Evaluated "
        "through the registered model's fold-specific encoders on the reporting folds, the detection rate is "
        "higher for positives with one of the six labelled conduction abnormalities than for near-normal "
        "positives. On the screening-like "
        "cohort, ELSA-Brasil, the CinC entry 2813 (orange squares; ink circles: the winning entry) falls to "
        "chance AUROC while holding up on the two other cohorts. "
        "That this fall follows from the disease spectrum of the training positives is the paper's hypothesis, "
        "not an established cause: the organisers also note different ECG machines and collection practices in "
        "ELSA-Brasil. (b) The end of the disease spectrum that detectors find more often is where a randomised "
        "trial showed no cardiac benefit of treatment.",
        (N.CITATIONS["Morillo2015"], N.CITATIONS["Villar2014"], N.CITATIONS["Nunes2018"],
         "wording of the clinical premise as allowed in docs/paper_handoff/01_STORY_AND_CLAIMS.md section 2",
         N.CITATIONS["Reyna2025"] + ": quotes 'a more asymptomatic patient population and different ECG machines "
         "and collection practices' and 'best mirrors the potential data for a national ECG-based screening "
         "campaign'",
         N.CITATIONS["Cardoso2016"],
         "docs/paper_handoff/01_STORY_AND_CLAIMS.md sections 1-3"),
        notes="The internal frames are the duration-aware S1.8 frames L2_P2_abnormal and L2_P2_near_normal "
              "(records of at least 8 s at 2% prevalence; CODE-15% negatives and CODE-15% positives of the "
              "six-label stratum, SaMi-Trop excluded; 04 section 3.8), which the paper requires for any claim "
              "about near-normal detection. The two rates come from the registered model's five fold-specific "
              "encoders (own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<seed>, 5 folds x 3 head seeds). The "
              "registered model's all-data fit saw every fold and has no internal held-out number (12 section "
              "6.2). The rates are per phenotype, not shares of the detected positives: near-normal positives "
              "are the larger group in these frames (n_pos per reporting fold 121-147 near-normal against 39-76 "
              "with an abnormality, on the same registry rows), so the figure does not say that most detected "
              "positives are abnormal. The disease spectrum is drawn schematically: no position on it is a "
              "measurement.",
    ),
)


def diagram_names() -> list[str]:
    return [d.name for d in DIAGRAMS]


def source_files() -> list[str]:
    """The TikZ files this module owns in :data:`SRC_DIR`: the shared style and one source per diagram."""
    return [STYLE] + [f"{d.name}.tex" for d in DIAGRAMS]


def keys_used(tex_path: Path) -> list[str]:
    """Number keys a TikZ source prints or draws (``\\sbnn{key}``, ``\\sbnv{key}``), in order of first use."""
    return list(dict.fromkeys(_NUMBER_KEY.findall(Path(tex_path).read_text(encoding="utf-8"))))


def diagram_keys(d: Diagram, nums: "N.Numbers") -> list[str]:
    """Every number key diagram ``d`` uses: literal ``\\sbnn``/``\\sbnv`` keys plus keys matching its prefixes."""
    keys = keys_used(SRC_DIR / f"{d.name}.tex")
    if d.key_prefixes:
        known = sorted(set(nums.values) | set(nums.missing))
        keys += [k for k in known if k.startswith(d.key_prefixes) and k not in keys]
    return keys


def display_text(text: str) -> str:
    """The printed form of one generated value: maths as plain text, internal abbreviations spelled out.

    ``$4{\\times}10^{-4}$`` becomes ``0.0004`` (exact decimal; the diagrams load no maths font and print no
    superscript below 8 pt). Raises ``ValueError`` for any other maths, which the diagrams cannot typeset.
    """
    m = _POW10.match(text)
    if m:
        value = Decimal(m.group("m") or "1").scaleb(int(m.group("e")))
        text = format(value.normalize(), "f")
    for old, new in DISPLAY_REWRITES:
        text = text.replace(old, new)
    if "$" in text:
        raise ValueError(f"generated value {text!r} needs maths; the diagrams print text glyphs only")
    return text


def display_numbers(nums: "N.Numbers") -> "N.Numbers":
    """A copy of ``nums`` with every value in its printed form (:func:`display_text`); sources unchanged."""
    out = N.Numbers(missing=dict(nums.missing))
    out.values = {k: dataclasses.replace(v, text=display_text(v.text)) for k, v in nums.values.items()}
    return out


def write_generated(build_dir: Path, nums: Optional["N.Numbers"] = None) -> None:
    """Write ``sbn_colours.tex`` (figstyle's palette) and ``sbn_numbers.tex`` (``nums`` in printed form)."""
    N.write_colours_tex(Path(build_dir) / GENERATED[0])
    N.write_numbers_tex(display_numbers(nums if nums is not None else N.Numbers()), Path(build_dir) / GENERATED[1])


def prepare_build_dir(build_dir: Path, nums: "N.Numbers", extra: Iterable[str] = ()) -> Path:
    """Copy the TikZ sources (plus ``extra`` file names from :data:`SRC_DIR`) into ``build_dir`` and write the
    two generated include files there."""
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    for name in list(source_files()) + list(extra):
        shutil.copy2(SRC_DIR / name, build_dir / name)
    write_generated(build_dir, nums)
    return build_dir


# --------------------------------------------------------------------------
# PDF checks (IOP: final width, text 8-12 pt, standard embedded faces)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PdfReport:
    width_cm: float
    height_cm: float
    min_text_bp: float
    max_text_bp: float
    fonts: tuple[str, ...]


def _pdf_chunks(data: bytes) -> list[bytes]:
    """The raw file plus every Flate stream decompressed (content streams and object streams)."""
    chunks = [data]
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            continue
        try:
            chunks.append(zlib.decompress(data[start:end]))
        except zlib.error:
            try:
                chunks.append(zlib.decompressobj().decompress(data[start:end]))
            except zlib.error:
                continue
    return chunks


def check_pdf(pdf: Path) -> PdfReport:
    """Page size, the smallest and largest text size set (``Tf`` operands, bp) and the embedded font names.

    The diagrams never scale text (no ``scale`` with ``transform shape``), so the ``Tf`` size is the printed size.
    """
    data = Path(pdf).read_bytes()
    chunks = _pdf_chunks(data)
    box = None
    sizes: list[float] = []
    fonts: set[str] = set()
    for c in chunks:
        if box is None:
            mb = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", c)
            if mb:
                box = [float(x) for x in mb.groups()]
        sizes += [float(x) for x in re.findall(rb"/[A-Za-z0-9_.+-]+\s+([\d.]+)\s+Tf\b", c)]
        fonts |= {x.decode("latin-1") for x in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+_.-]+)", c)}
    if box is None:
        raise ValueError(f"{pdf}: no MediaBox")
    bp_per_cm = 72.0 / 2.54
    return PdfReport(width_cm=(box[2] - box[0]) / bp_per_cm, height_cm=(box[3] - box[1]) / bp_per_cm,
                     min_text_bp=min(sizes) if sizes else float("nan"),
                     max_text_bp=max(sizes) if sizes else float("nan"), fonts=tuple(sorted(fonts)))


def pdf_problems(pdf: Path) -> list[str]:
    """Every IOP rule a compiled diagram breaks (empty when it complies)."""
    r = check_pdf(pdf)
    out = []
    if not any(abs(r.width_cm - w) < 0.01 for w in WIDTHS_CM.values()):
        out.append(f"width {r.width_cm:.2f} cm is not a final width {sorted(WIDTHS_CM.values())}")
    if r.height_cm > MAX_HEIGHT_CM + 1e-6:
        out.append(f"height {r.height_cm:.2f} cm above {MAX_HEIGHT_CM:g} cm")
    if not r.min_text_bp >= MIN_TEXT_BP - 0.01:
        out.append(f"text set at {r.min_text_bp:.2f} bp, below {MIN_TEXT_BP:g} pt")
    if r.max_text_bp > 12.0 + 0.01:
        out.append(f"text set at {r.max_text_bp:.2f} bp, above 12 pt")
    bad = [f for f in r.fonts if not ALLOWED_FONT.match(f)]
    if bad or not r.fonts:
        out.append(f"fonts outside the Helvetica family: {bad or 'none embedded'}")
    return out


def compile_diagram(tex: Path, out_dir: Path) -> list[Path]:
    """Compile one prepared TikZ source into ``out_dir`` (PDF + 300-dpi PNG) with a fixed PDF timestamp, and
    refuse it (``ValueError``) if it breaks an IOP rule (:func:`pdf_problems`)."""
    from scripts.paper.make_figures import compile_tex

    prev = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    try:
        paths = compile_tex(tex, out_dir, png=True, quiet=True)
    finally:
        if prev is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = prev
    pdf = next(p for p in paths if p.suffix == ".pdf")
    problems = pdf_problems(pdf)
    if problems:
        raise ValueError(f"{pdf.name}: " + "; ".join(problems))
    return paths


_compile = compile_diagram  # former private name


def caption_sources(d: Diagram, nums: "N.Numbers", keys: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(list(d.sources) + nums.sources(keys)))


def build(out_dir: Path, *, only: Optional[Iterable[str]] = None, registry_path: Optional[Path] = None) -> list[Path]:
    """Compile the diagrams into ``out_dir``; return the PDFs, PNG previews and caption files written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = [d for d in DIAGRAMS if only is None or d.name in set(only)]
    unknown = set(only or ()) - {d.name for d in DIAGRAMS}
    if unknown:
        raise ValueError(f"unknown diagram(s) {sorted(unknown)}; known: {diagram_names()}")
    nums = N.collect(registry_path)
    written: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="sbn_diagrams_") as tmp:
        build_dir = prepare_build_dir(Path(tmp), nums)
        for d in chosen:
            src = SRC_DIR / f"{d.name}.tex"
            if not src.exists():
                raise FileNotFoundError(f"TikZ source missing: {src}")
            written += compile_diagram(build_dir / src.name, out_dir)
            keys = diagram_keys(d, nums)
            missing = [k for k in keys if k not in nums.values]
            notes = d.notes or ""
            if missing:
                notes += ("\n\n" if notes else "") + "**Not resolved at build time (printed as n.r.):** " + \
                    ", ".join(f"`{k}`" for k in missing)
            written.append(fs.write_caption(d.name, d.caption, sources=caption_sources(d, nums, keys),
                                            out_dir=out_dir, notes=notes or None))
    return written


if __name__ == "__main__":  # python -m scripts.paper.figs.fig_diagrams [name ...]
    names = sys.argv[1:] or None
    for p in build(fs.FIG_DIR, only=names):
        print(p)
