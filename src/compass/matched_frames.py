"""R8 -- demographically matched analogues of the three hidden test cohorts, and their composite ``T3m``.

Why (``docs/journal/research/R8_single_model_levers.md`` Part 1; R7 §3.8). The
S4C analogues (:mod:`src.compass.cohort_frames`) put >= 8 s positives against
>= 8 s CODE-15% negatives at 2%. Their age and sex contrasts are CODE-15%'s, not
the hidden cohorts' (R8 §1.1 transcribes and checks the sources):

=============  ======================================  ==================================
cohort         published / derived contrast            S4C analogue's contrast
=============  ======================================  ==================================
REDS-II        controls "matched by year of index      positives 61.9 y vs negatives
               donation, site, age, and sex"; at the   52.8 y; 37% vs 41% male
               scored visit 56.1 vs 58.2 y, 49% male
SaMi-Trop 3    the 2023-24 AI-ECG screening study      positives 60.9 y vs 52.8 y;
               (Ribeiro et al. 2026); from the         35% vs 41% male
               organisers' before/after-augmentation
               tables (negatives copied exactly 19x):
               positives ~63.8 y vs negatives ~56.2 y,
               ~36% vs ~37% male; ~64% of the tested
               seronegatives had screened AI-positive
ELSA-Brasil    positives 57.4 y (SD 9.1) vs 52.1 y     near-normal positives 55.6 y vs
               (SD 9.2); 59.6% vs 45.2% male           52.8 y (SD 19.8); 29% vs 41% male
=============  ======================================  ==================================

So the REDS-II analogue rewards an age lean that REDS-II's matched controls would
not, the ELSA analogue rewards a female lean that ELSA-Brasil would punish, and
the SaMi-Trop 3 analogue's contrast is about right. This module rebuilds the
three analogues with the hidden cohorts' contrasts. Every frame still holds
>= 8 s records only, CODE-15% negatives only, exactly 49 negative slots per
positive slot (2%), and is scored with the organisers' scorer.

How the matching is realised
    Each class pool gets record weights ``w`` (summing to one) and a frame is
    drawn by **randomised systematic sampling** (:func:`draw_weighted`):
    record ``i`` appears ``floor(n w_i)`` or ``ceil(n w_i)`` times, its
    expected multiplicity is exactly ``n w_i``, and the frame size is exactly
    ``n``. Uniform weights over a pool of size ``n`` return every record once,
    so a positive class that is not reweighted is the pool itself. A negative
    drawn more than once is a copy, as in the organisers' oversampled
    negatives; copies of a negative never tie with a positive, so the scorer
    needs no extra permutations for them.

    *Frequency matching* (``match``): the negatives' weights put on every cell
    (sex x age band: < 25, 5-year bands, >= 85 y) the share of positive slots
    the positives put there, uniform within the cell. A positive cell with no
    negative at all borrows the nearest non-empty band of the same sex (counted
    in ``attrs``). *Moment matching* (``moments`` / ``contrast``): entropy
    balancing (Hainmueller 2012; :func:`balance_weights`) gives the weights
    closest to the base weights in KL divergence whose mean age, age SD and male
    share equal the target. A ``contrast`` target is relative to the positives'
    own weighted moments: mean age lower by ``d_age``, age SD ``age_sd``, male
    odds divided by ``male_or`` (the sex contrast is transported on the
    odds-ratio scale, which keeps it inside (0, 1) whatever the positives' male
    share). The base weights are uniform, or -- with ``neg_abnormal_share`` --
    a mixture that puts that share of the mass uniformly on the negatives whose
    ECG is not flagged normal (SaMi-Trop 3's screen-enriched negatives).
    *Record-level matching* (``individual``): every positive takes its own 49
    nearest-age negatives of its sex, without replacement across positives
    (:func:`individual_match`).

The composite and its frames (``T3m``)
    ``L2m_reds`` -- REDS-II analogue. Every >= 8 s CODE-15% positive,
        unweighted, against negatives frequency-matched to them on sex x age
        band: no age or sex contrast, the design of REDS-II's matched donors.
    ``L2m_sami`` -- SaMi-Trop 3 analogue. Every >= 8 s SaMi-Trop positive,
        unweighted, against negatives under the SaMi-Trop 3 contrast derived
        from the organisers' tables (:data:`PROFILES` ``sami3_*``): positives
        7.6 y older, negative age SD 17.0 y (from the published quartiles),
        male odds ratio 0.95.
    ``L2m_elsa`` -- ELSA-Brasil analogue. The >= 8 s CODE-15% positives with
        ``normal_ecg`` aged 35-74 (ELSA-Brasil's enrolment range), unweighted,
        against >= 8 s CODE-15% negatives aged 35-74 under ELSA-Brasil's
        contrast: positives 5.3 y older, negative age SD 9.2 y, male odds ratio
        from 59.6% vs 45.2% male.
    ``T3m_test_composite`` -- the unweighted mean of the three ``tpr_at_5``
        points, with a joint bootstrap as ``T3_test_composite``'s: CODE-15%
        positives resampled within normal-ECG strata, SaMi-Trop positives and
        the shared CODE-15% negative pool once per replicate; every component's
        weights are recomputed on the replicate's pools and its frames redrawn.

Sensitivity frames (reported, never in the composite)
    REDS-II: ``L2m_reds_individual`` (record-level matching),
    ``L2m_reds_copies`` (REDS-II test's oversampling: about one distinct
    negative per positive, each copied 48 times), ``L2m_reds_absolute`` (both
    classes moment-matched to Jidling's REDS-II profiles), ``L2m_reds_test``
    (the contrast derived for the scored REDS-II test negatives).
    SaMi-Trop 3: ``L2m_sami_zero`` (frequency-matched, no contrast),
    ``L2m_sami_seroneg`` (the contrast of SaMi-Trop's own seronegatives: older,
    more often male), ``L2m_sami_screen`` (the ``L2m_sami`` contrast with 64% of
    the negative mass on abnormal-ECG negatives, standing in for the screen's
    AI-positive seronegatives), ``L2m_sami_pheno`` (the same contrast, abnormal-ECG
    negatives only), ``L2m_sami_copies`` (SaMi-Trop 3's oversampling: about 2.6
    distinct negatives per positive, each copied 19 times).
    ELSA-Brasil: ``L2m_elsa_absolute`` (both classes moment-matched to
    ELSA-Brasil's absolute profiles; unreachable on pools with too few men) and
    ``L2m_elsa_window`` (the 35-74 window alone, both classes unweighted: it
    separates the window's effect from the reweighting's).

Point estimates average ``n_frames`` frames seeded by
``duration.set_seed(seed, name)``; intervals bootstrap the whole construction
(pools resampled, weights recomputed, frames redrawn), 1000x by default
(project rule 5). Metrics come from :mod:`src.eval.metrics` only
(:func:`~src.eval.metrics.challenge_score_fast`, the organisers' scorer, and
:func:`~src.eval.metrics.auroc`). Nothing is written to disk and nothing is
registered here: these frames are exploratory until the authors pre-declare
them (R8 §1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.compass import duration as D
from src.compass import provenance_frames as PF
from src.compass.p3_hard_negatives import n_negatives_for
from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

TASK = "R8.match"
CODE, SAMI = D.CODE, "SaMi-Trop"
MALE = "Male"
COMPOSITE = "T3m_test_composite"
#: ``(hidden test cohort, matched analogue)`` in the organisers' column order.
COHORT_ANALOGUES = (("REDS-II", "L2m_reds"), ("SaMi-Trop 3", "L2m_sami"), ("ELSA-Brasil", "L2m_elsa"))
COMPONENTS = tuple(name for _, name in COHORT_ANALOGUES)
#: The unmatched S4C analogue each matched frame replaces (``src.compass.cohort_frames``).
UNMATCHED = {"L2m_reds": "L2_code_hard", "L2m_sami": "L2_sami_hard", "L2m_elsa": "L2_P2n_code_near_normal"}
METRICS = ("tpr_at_5", "auroc")
#: Age-band edges of the matching cells, in years: ``[-inf, 25), [25, 30), ..., [80, 85), [85, inf)``.
AGE_EDGES = (25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0)
#: ELSA-Brasil enrolled 35-74-year-olds; its frames keep ages in ``[35, 75)``.
ELSA_WINDOW = (35.0, 75.0)
#: Point frames per eval set (the S1.8 frames use 5; copies need more, because a copied frame holds few
#: distinct negatives).
N_FRAMES = 5
N_FRAMES_COPIES = 50


@dataclass(frozen=True)
class Profile:
    """A published age / sex profile of one class of one cohort (age in years)."""

    age_mean: float
    age_sd: float
    male: float
    source: str


#: Published (and derived) profiles; ``docs/journal/research/R8_single_model_levers.md`` §1.1 gives the
#: transcription and its checks.
#:
#: * ``reds_*``, ``elsa_*``: Jidling et al., PLoS NTD 2023, Table 2 (REDS-II at the 2018-19 visit). ELSA's sex
#:   row is printed shifted one column; seropositives are 167/280 = 59.6% male, and 6,256 men over all 13,739
#:   patients leave 6,089/13,459 = 45.2% of the seronegatives male.
#: * ``sami_*``: SaMi-Trop seropositives and seronegatives, Jidling 2023 Table 1 (the seronegatives reported
#:   Chagas and had an abnormal index ECG; they are not population controls).
#: * ``sami3_*``: derived from Reyna et al., Physiol Meas 2026, Tables 1-2 (SaMi-Trop 3 before augmentation:
#:   3,854 recordings, 28.50% positive, 58.4 y, 62.9% female; test after augmentation: 53,444, 2.06%, 56.4 y
#:   (Q1-Q3 45.0-68.0), 62.6% female; 52,343 / 2,756 = 19.0 copies per negative). Solving the two mixtures
#:   gives positives 63.8 y, 36.3% male and negatives 56.2 y, 37.4% male; the negatives' SD is the
#:   after-augmentation IQR / 1.349 = 17.0 y. The positives' SD is not identified (``nan``; unused).
#: * ``reds3_neg``: the REDS-II test after augmentation (13,720 = 280 positives + 280 negatives x 48): 58.0 y
#:   (Q1-Q3 51.0-66.0, SD ~ 11.1), 43.4% female, i.e. the negatives ~56.8% male; ``reds3_pos`` is REDS-II's
#:   positives before augmentation (validation + test pooled, derived the same way): 56.0 y, 48.8% male.
PROFILES: dict[str, Profile] = {
    "elsa_pos": Profile(57.4, 9.1, 0.596, "ELSA-Brasil seropositives (Jidling 2023 Table 2)"),
    "elsa_neg": Profile(52.1, 9.2, 0.452, "ELSA-Brasil seronegatives (Jidling 2023 Table 2; sex row re-aligned)"),
    "reds_pos": Profile(56.1, 9.8, 0.491, "REDS-II seropositive donors, 2018-19 (Jidling 2023 Table 2)"),
    "reds_neg": Profile(58.2, 9.6, 0.495, "REDS-II seronegative donors, 2018-19 (Jidling 2023 Table 2)"),
    "sami_pos": Profile(59.2, 12.9, 0.329, "SaMi-Trop seropositives (Jidling 2023 Table 1)"),
    "sami_neg": Profile(64.0, 14.7, 0.417, "SaMi-Trop seronegatives (Jidling 2023 Table 1)"),
    "sami3_pos": Profile(63.8, float("nan"), 0.363, "SaMi-Trop 3 positives, derived (Reyna 2026 Tables 1-2)"),
    "sami3_neg": Profile(56.2, 17.0, 0.374, "SaMi-Trop 3 negatives, derived (Reyna 2026 Tables 1-2)"),
    "reds3_pos": Profile(56.0, float("nan"), 0.488, "REDS-II positives, derived (Reyna 2026 Table 1)"),
    "reds3_neg": Profile(58.0, 11.1, 0.568, "REDS-II test negatives, derived (Reyna 2026 Table 2)"),
}
#: SaMi-Trop 3's seronegatives: ~64% had screened AI-positive (Ribeiro et al., Circulation 2026, abstract:
#: 2,517 AI-positive tested, 36.8% seropositive; 992 AI-negative tested, 9.3% seropositive).
SAMI3_SCREENED_SHARE = 0.64


def odds(p: float) -> float:
    return float(p) / (1.0 - float(p))


def from_odds(o: float) -> float:
    return float(o) / (1.0 + float(o))


# ---------------------------------------------------------------------------
# Targets and specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """How one class pool is weighted.

    ``kind``:
      * ``own``: uniform over the pool;
      * ``match``: frequency matching to the positives' sex x age-band shares (negatives only);
      * ``moments``: entropy balancing to ``age_mean``, ``age_sd``, ``male``;
      * ``contrast``: entropy balancing to the positives' weighted moments, shifted: mean age lower by
        ``d_age``, age SD ``age_sd``, male odds divided by ``male_or`` (negatives only);
      * ``individual``: record-level nearest-age same-sex matching, ``per_positive`` per positive
        (negatives only; the frame is drawn by :func:`individual_match`, not by weights).
    """

    kind: str
    age_mean: Optional[float] = None
    age_sd: Optional[float] = None
    male: Optional[float] = None
    d_age: Optional[float] = None
    male_or: Optional[float] = None

    def describe(self) -> str:
        if self.kind in ("own", "match", "individual"):
            return self.kind
        if self.kind == "moments":
            return f"moments(age {self.age_mean:g} SD {self.age_sd:g}, male {self.male:.3f})"
        return f"contrast(positives older by {self.d_age:g} y, negative age SD {self.age_sd:g}, male OR {self.male_or:.3f})"


OWN, MATCH, INDIVIDUAL = Target("own"), Target("match"), Target("individual")
TARGET_KINDS = ("own", "match", "moments", "contrast", "individual")


def moments_target(p: Profile) -> Target:
    return Target("moments", age_mean=p.age_mean, age_sd=p.age_sd, male=p.male)


def contrast_target(pos: Profile, neg: Profile) -> Target:
    """The ``pos`` - ``neg`` contrast of a published cohort: age gap, the negatives' age SD, male odds ratio."""
    return Target("contrast", d_age=pos.age_mean - neg.age_mean, age_sd=neg.age_sd,
                  male_or=odds(pos.male) / odds(neg.male))


@dataclass(frozen=True)
class FrameSpec:
    """One matched frame: which positives and negatives, in which age window, weighted how, copied how."""

    positives: str                 # "code", "code_normal_ecg", "sami"
    negatives: str                 # "code", "code_abnormal_ecg"
    pos_target: Target
    neg_target: Target
    window: Optional[tuple[float, float]] = None
    #: Copies per distinct negative; with ``copies > 1`` a frame holds ``ceil(49 n_pos / copies)`` distinct
    #: negatives (drawn under the weights), each repeated ``copies`` times.
    copies: int = 1
    #: Base weights of the negatives before balancing: this share of the mass uniformly on the negatives whose
    #: ECG is not flagged normal, the rest uniformly on all of them (``None``: uniform).
    neg_abnormal_share: Optional[float] = None
    what: str = ""

    def __post_init__(self) -> None:
        for t in (self.pos_target, self.neg_target):
            if t.kind not in TARGET_KINDS:
                raise ValueError(f"unknown target kind {t.kind!r}")
        if self.pos_target.kind not in ("own", "moments"):
            raise ValueError("positives take an 'own' or 'moments' target")
        if int(self.copies) != self.copies or self.copies < 1:
            raise ValueError("copies must be an integer >= 1")
        if self.copies > 1 and self.neg_target.kind == "individual":
            raise ValueError("record-level matching does not combine with copies")
        if self.neg_abnormal_share is not None:
            if not 0.0 < self.neg_abnormal_share <= 1.0:
                raise ValueError("neg_abnormal_share must lie in (0, 1]")
            if self.neg_target.kind not in ("moments", "contrast"):
                raise ValueError("neg_abnormal_share sets the base of an entropy-balancing target")


#: The contrasts the frames carry.
ELSA_CONTRAST = contrast_target(PROFILES["elsa_pos"], PROFILES["elsa_neg"])
SAMI3_CONTRAST = contrast_target(PROFILES["sami3_pos"], PROFILES["sami3_neg"])
SAMI_SERONEG = contrast_target(PROFILES["sami_pos"], PROFILES["sami_neg"])
REDS3_CONTRAST = contrast_target(PROFILES["reds3_pos"], PROFILES["reds3_neg"])

#: Every frame this module can build, by eval-set name.
SPECS: dict[str, FrameSpec] = {
    "L2m_reds": FrameSpec("code", "code", OWN, MATCH, what="REDS-II analogue: negatives frequency-matched"),
    "L2m_sami": FrameSpec("sami", "code", OWN, SAMI3_CONTRAST, what="SaMi-Trop 3 analogue: the derived contrast"),
    "L2m_elsa": FrameSpec("code_normal_ecg", "code", OWN, ELSA_CONTRAST, window=ELSA_WINDOW,
                          what="ELSA-Brasil analogue: ELSA-Brasil's contrast"),
    "L2m_reds_individual": FrameSpec("code", "code", OWN, INDIVIDUAL, what="REDS-II, record-level matching"),
    "L2m_reds_copies": FrameSpec("code", "code", OWN, MATCH, copies=48,
                                 what="REDS-II test oversampling (~1 distinct negative per positive x 48)"),
    "L2m_reds_absolute": FrameSpec("code", "code", moments_target(PROFILES["reds_pos"]),
                                   moments_target(PROFILES["reds_neg"]), what="REDS-II absolute profiles"),
    "L2m_reds_test": FrameSpec("code", "code", OWN, REDS3_CONTRAST, what="REDS-II test contrast, derived"),
    "L2m_sami_zero": FrameSpec("sami", "code", OWN, MATCH, what="SaMi-Trop 3, no contrast (frequency-matched)"),
    "L2m_sami_seroneg": FrameSpec("sami", "code", OWN, SAMI_SERONEG,
                                  what="SaMi-Trop seronegatives' contrast (older, more male)"),
    "L2m_sami_screen": FrameSpec("sami", "code", OWN, SAMI3_CONTRAST, neg_abnormal_share=SAMI3_SCREENED_SHARE,
                                 what="SaMi-Trop 3 contrast, 64% of negative mass on abnormal-ECG negatives"),
    "L2m_sami_pheno": FrameSpec("sami", "code_abnormal_ecg", OWN, SAMI3_CONTRAST,
                                what="SaMi-Trop 3 contrast, abnormal-ECG negatives only"),
    "L2m_sami_copies": FrameSpec("sami", "code", OWN, SAMI3_CONTRAST, copies=19,
                                 what="SaMi-Trop 3 oversampling (~2.6 distinct negatives per positive x 19)"),
    "L2m_elsa_absolute": FrameSpec("code_normal_ecg", "code", moments_target(PROFILES["elsa_pos"]),
                                   moments_target(PROFILES["elsa_neg"]), window=ELSA_WINDOW,
                                   what="ELSA-Brasil absolute profiles"),
    "L2m_elsa_window": FrameSpec("code_normal_ecg", "code", OWN, OWN, window=ELSA_WINDOW,
                                 what="ELSA-Brasil age window only, negatives unweighted"),
}
#: Alternative composites (point estimates only, :func:`point_estimates`): ``T3m_abs`` swaps the REDS-II
#: component for the absolute-profile frame, which also imposes REDS-II's age range (R8 §1.4).
ALT_COMPOSITES = {"T3m_abs_test_composite": ("L2m_reds_absolute", "L2m_sami", "L2m_elsa")}
SENSITIVITY = tuple(n for n in SPECS if n not in COMPONENTS)
EVAL_SETS = (*SPECS, COMPOSITE)


def is_matched_set(eval_set: str) -> bool:
    return eval_set in EVAL_SETS


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------


def age_cells(age: np.ndarray, male: np.ndarray, edges: Sequence[float] = AGE_EDGES) -> np.ndarray:
    """Cell code ``2 * band + male`` of every record (band 0 is below the first edge)."""
    band = np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(age, dtype=np.float64), side="right")
    return (2 * band + np.asarray(male, dtype=np.int64)).astype(np.int64)


def match_weights(pos_cells: np.ndarray, pos_w: np.ndarray, neg_cells: np.ndarray) -> tuple[np.ndarray, int]:
    """Negative weights that reproduce the positives' cell shares, uniform within a cell.

    A positive cell with no negative borrows the nearest band of the same sex that has negatives (ties go
    to the younger band). Returns ``(weights, n_positive_cells_borrowed)``.
    """
    pos_share = pd.Series(np.asarray(pos_w, dtype=np.float64)).groupby(np.asarray(pos_cells)).sum()
    uniq, inv, cnt = np.unique(np.asarray(neg_cells), return_inverse=True, return_counts=True)
    have = [int(c) for c in uniq]
    share: dict[int, float] = {}
    borrowed = 0
    for cell, s in pos_share.items():
        cell = int(cell)
        if cell not in have:
            same_sex = [c for c in have if c % 2 == cell % 2]
            if not same_sex:
                raise ValueError(f"no negative of the positives' sex for cell {cell}")
            cell = min(same_sex, key=lambda c: (abs(c - cell), c))
            borrowed += 1
        share[cell] = share.get(cell, 0.0) + float(s)
    per_cell = np.array([share.get(c, 0.0) for c in have], dtype=np.float64) / cnt
    w = per_cell[inv]
    return w / w.sum(), borrowed


def balance_weights(
    age: np.ndarray,
    male: np.ndarray,
    *,
    age_mean: float,
    age_sd: float,
    male_share: float,
    base: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> np.ndarray:
    """Entropy-balancing weights (Hainmueller, Polit Anal 2012).

    The weights closest to ``base`` (uniform by default) in KL divergence whose weighted mean age is
    ``age_mean``, weighted age SD ``age_sd`` and weighted male share ``male_share``. Solved by damped Newton
    steps on the convex dual ``log sum_i b_i exp(lambda . x_i)`` with ``x_i`` the centred moment features.
    Raises ``ValueError`` when the targets lie outside what the pool can reach.
    """
    age = np.asarray(age, dtype=np.float64)
    male = np.asarray(male, dtype=np.float64)
    if not (0.0 < male_share < 1.0) or age_sd <= 0:
        raise ValueError("targets need 0 < male_share < 1 and age_sd > 0")
    if male.min() == male.max():
        raise ValueError("the pool holds one sex only; the male share cannot be balanced")
    b = np.full(len(age), 1.0 / len(age)) if base is None else np.asarray(base, dtype=np.float64) / np.sum(base)
    z = (age - age_mean) / age_sd
    x = np.column_stack([z, z * z - 1.0, male - male_share])     # all three target moments are 0
    lam = np.zeros(3)

    def dual(lam_: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        s = x @ lam_
        smax = float(s.max())
        e = b * np.exp(s - smax)
        tot = float(e.sum())
        w = e / tot
        return math.log(tot) + smax, w, x.T @ w

    val, w, g = dual(lam)
    for _ in range(max_iter):
        if float(np.max(np.abs(g))) < tol:
            break
        xc = x - g
        h = (xc * w[:, None]).T @ xc + 1e-12 * np.eye(3)
        step = np.linalg.solve(h, g)
        t = 1.0
        while True:
            new = lam - t * step
            nval, nw, ng = dual(new)
            if nval <= val - 1e-4 * t * float(g @ step) or t < 1e-10:
                break
            t *= 0.5
        lam, val, w, g = new, nval, nw, ng
    if float(np.max(np.abs(g))) > 1e-6:
        raise ValueError(f"entropy balancing did not reach the targets (max moment error {np.max(np.abs(g)):.2e}): "
                         f"age {age_mean:g} SD {age_sd:g}, male {male_share:.3f} may lie outside the pool's reach")
    return w


def weighted_profile(age: np.ndarray, male: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Weighted mean age, age SD, male share and Kish effective sample size."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    mu = float(w @ age)
    return {"age_mean": mu, "age_sd": float(np.sqrt(w @ (age - mu) ** 2)), "male": float(w @ male),
            "ess": float(1.0 / np.sum(w * w))}


def class_weights(age: np.ndarray, male: np.ndarray, target: Target, *, pos_age: Optional[np.ndarray] = None,
                  pos_male: Optional[np.ndarray] = None, pos_w: Optional[np.ndarray] = None,
                  base: Optional[np.ndarray] = None,
                  edges: Sequence[float] = AGE_EDGES) -> tuple[np.ndarray, dict[str, Any]]:
    """Weights of one class pool under ``target`` (the positives' ``pos_*`` are needed by ``match`` and
    ``contrast``; ``base`` is the balancing base of ``moments`` / ``contrast``). Returns ``(weights, info)``."""
    n = len(age)
    if n == 0:
        raise ValueError("empty pool")
    info: dict[str, Any] = {}
    if target.kind == "own":
        w = np.full(n, 1.0 / n)
    elif target.kind == "match":
        w, info["borrowed_cells"] = match_weights(age_cells(pos_age, pos_male, edges), pos_w,
                                                  age_cells(age, male, edges))
    elif target.kind == "moments":
        w = balance_weights(age, male, age_mean=target.age_mean, age_sd=target.age_sd, male_share=target.male,
                            base=base)
    elif target.kind == "contrast":
        p = weighted_profile(pos_age, pos_male, pos_w)
        goal = dict(age_mean=p["age_mean"] - target.d_age, age_sd=target.age_sd,
                    male_share=from_odds(odds(p["male"]) / target.male_or))
        info["goal"] = goal
        w = balance_weights(age, male, base=base, **goal)
    else:
        raise ValueError(f"target {target.kind!r} has no weights")
    if base is not None and target.kind not in ("moments", "contrast"):
        raise ValueError(f"a base applies to entropy balancing only, not to {target.kind!r}")
    info.update(weighted_profile(age, male, w))
    return w, info


# ---------------------------------------------------------------------------
# Drawing frames
# ---------------------------------------------------------------------------


def draw_weighted(pool: np.ndarray, weights: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` entries of ``pool`` by randomised systematic sampling (Hartley & Rao 1962), sorted.

    Entry ``i`` appears ``floor(n w_i)`` or ``ceil(n w_i)`` times and ``n w_i`` times in expectation; the
    total is exactly ``n``. The pool is shuffled first, so joint inclusions carry no order effect.
    """
    pool = np.asarray(pool, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    if n == len(pool) and np.all(w == w[0]):
        return np.sort(pool)  # uniform weights over a pool of size n: every entry once, exactly
    order = rng.permutation(len(pool))
    cum = np.cumsum(w[order] / w.sum()) * n
    cum[-1] = n
    points = rng.random() + np.arange(n)
    hit = np.searchsorted(cum, points, side="right")
    return np.sort(pool[order][np.minimum(hit, len(pool) - 1)])


def individual_match(pos_age: np.ndarray, pos_male: np.ndarray, neg_pool: np.ndarray, neg_age: np.ndarray,
                     neg_male: np.ndarray, per_positive: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Record-level matching: in random order, every positive takes the ``per_positive`` available negatives of
    its sex nearest in age (ties at random), without replacement across positives. When a sex runs out, its
    negatives are reused (counted as copies). Returns ``(sorted negative entries, mean |age difference|)``."""
    out, gaps = [], []
    avail = {s: np.ones(int(np.sum(neg_male == s)), dtype=bool) for s in (0, 1)}
    idx_by = {s: np.flatnonzero(neg_male == s) for s in (0, 1)}
    for i in rng.permutation(len(pos_age)):
        s = int(pos_male[i])
        cand = idx_by[s]
        if len(cand) == 0:
            raise ValueError("no negative of the positive's sex")
        if avail[s].sum() < per_positive:
            avail[s][:] = True
        live = np.flatnonzero(avail[s])
        d = np.abs(neg_age[cand[live]] - pos_age[i]) + rng.random(len(live)) * 1e-6
        take = live[np.argpartition(d, per_positive - 1)[:per_positive]]
        avail[s][take] = False
        out.append(neg_pool[cand[take]])
        gaps.append(float(np.mean(np.abs(neg_age[cand[take]] - pos_age[i]))))
    return np.sort(np.concatenate(out)), float(np.mean(gaps))


# ---------------------------------------------------------------------------
# Constructions
# ---------------------------------------------------------------------------


@dataclass
class MatchedConstruction:
    """One matched frame family on the >= 8 s rows of a fold: pools, weights and how a frame is drawn.

    ``pos_pool`` / ``neg_pool`` are row positions; ``pos_w`` / ``neg_w`` their weights for the point
    frames. :meth:`weights` recomputes both on bootstrap pools.
    """

    name: str
    spec: FrameSpec
    pos_pool: np.ndarray
    neg_pool: np.ndarray
    age: np.ndarray
    male: np.ndarray
    n_frames: int
    prevalence: float
    abnormal: Optional[np.ndarray] = None
    pos_w: np.ndarray = field(default=None)
    neg_w: np.ndarray = field(default=None)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pos_w is None or self.neg_w is None:
            self.pos_w, self.neg_w, info = self.weights(self.pos_pool, self.neg_pool)
            self.attrs.update(info)

    @property
    def n_pos(self) -> int:
        return len(self.pos_pool)

    def sizes(self, n_pos: int) -> tuple[int, int, int]:
        """``(negative slots, distinct negatives, copies)`` for ``n_pos`` positive slots."""
        n_neg = n_negatives_for(n_pos, self.prevalence)
        k = int(self.spec.copies)
        distinct = n_neg if k == 1 else int(math.ceil(n_neg / k))
        return distinct * k, distinct, k

    def weights(self, pos_pool: np.ndarray, neg_pool: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        sp = self.spec
        pa, pm = self.age[pos_pool], self.male[pos_pool]
        pw, pinfo = class_weights(pa, pm, sp.pos_target)
        base = None
        if sp.neg_abnormal_share is not None:
            if self.abnormal is None:
                raise ValueError("neg_abnormal_share needs the normal_ecg flags")
            abn = self.abnormal[neg_pool].astype(np.float64)
            if abn.sum() == 0:
                raise ValueError("no abnormal-ECG negative to enrich")
            q = float(sp.neg_abnormal_share)
            base = (1.0 - q) / len(neg_pool) + q * abn / abn.sum()
        if sp.neg_target.kind == "individual":
            nw, ninfo = np.full(len(neg_pool), 1.0 / len(neg_pool)), {}
        else:
            nw, ninfo = class_weights(self.age[neg_pool], self.male[neg_pool], sp.neg_target,
                                      pos_age=pa, pos_male=pm, pos_w=pw, base=base)
            if self.abnormal is not None:
                ninfo["abnormal_share"] = float(nw @ self.abnormal[neg_pool])
        info = {f"pos_{k}": v for k, v in pinfo.items()}
        info.update({f"neg_{k}": v for k, v in ninfo.items()})
        return pw, nw, info

    def draw(self, rng: np.random.Generator, pools: Optional[tuple] = None) -> np.ndarray:
        """Row positions of one frame (with multiplicity), from ``pools`` = ``(pos, neg, pos_w, neg_w)`` or the
        original pools."""
        pos, neg, pw, nw = pools if pools is not None else (self.pos_pool, self.neg_pool, self.pos_w, self.neg_w)
        n_pos = len(pos)
        p_idx = draw_weighted(pos, pw, n_pos, rng)
        n_neg, distinct, k = self.sizes(n_pos)
        if self.spec.neg_target.kind == "individual":
            per = n_negatives_for(1, self.prevalence)
            n_idx, _ = individual_match(self.age[p_idx], self.male[p_idx], neg, self.age[neg], self.male[neg], per,
                                        rng)
        else:
            n_idx = draw_weighted(neg, nw, distinct, rng)
            if k > 1:
                n_idx = np.repeat(n_idx, k)
        return np.concatenate([p_idx, n_idx])

    def resample(self, rng: np.random.Generator, pos: Optional[np.ndarray] = None,
                 neg: Optional[np.ndarray] = None) -> tuple:
        """Bootstrap pools (given, or resampled here) with their weights recomputed."""
        pos = rng.choice(self.pos_pool, size=len(self.pos_pool), replace=True) if pos is None else pos
        neg = rng.choice(self.neg_pool, size=len(self.neg_pool), replace=True) if neg is None else neg
        pw, nw, _ = self.weights(pos, neg)
        return pos, neg, pw, nw

    def point_frames(self, seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        return [self.draw(rng) for _ in range(self.n_frames)]


def _masks(long: pd.DataFrame) -> dict[str, np.ndarray]:
    lab = long["label"].to_numpy(dtype=np.float64)
    src = long["source"].to_numpy()
    nor = long["normal_ecg"].to_numpy(dtype=np.float64) if "normal_ecg" in long.columns else np.full(len(long), np.nan)
    ok = np.isfinite(long["age"].to_numpy(dtype=np.float64)) & long["sex"].isin(["Male", "Female"]).to_numpy()
    code_neg = (lab == 0.0) & (src == CODE) & ok
    return {"code": (lab == 1.0) & (src == CODE) & ok, "code_normal_ecg": (lab == 1.0) & (src == CODE) & (nor == 1.0) & ok,
            "sami": (lab == 1.0) & (src == SAMI) & ok, "neg_code": code_neg,
            "neg_code_abnormal_ecg": code_neg & (nor == 0.0)}


def _note(name: str, cons: MatchedConstruction) -> str:
    a, sp = cons.attrs, cons.spec
    n_neg, distinct, k = cons.sizes(cons.n_pos)
    win = f"; ages in [{sp.window[0]:g}, {sp.window[1]:g})" if sp.window else ""
    s = (f"{name}: {sp.what}; duration_s >= {D.LONG_SECONDS:g} s; positives={sp.positives} "
         f"({sp.pos_target.describe()}), negatives={CODE} {sp.negatives} ({sp.neg_target.describe()}){win}; "
         f"n_pos={cons.n_pos} slots, n_neg={n_neg} slots ({distinct} drawn x {k}) at prevalence "
         f"{cons.n_pos / (cons.n_pos + n_neg):.4f}; positives weighted age {a.get('pos_age_mean', float('nan')):.1f} "
         f"SD {a.get('pos_age_sd', float('nan')):.1f} male {a.get('pos_male', float('nan')):.3f} "
         f"(ESS {a.get('pos_ess', float('nan')):.0f}); negatives weighted age {a.get('neg_age_mean', float('nan')):.1f} "
         f"SD {a.get('neg_age_sd', float('nan')):.1f} male {a.get('neg_male', float('nan')):.3f} "
         f"(ESS {a.get('neg_ess', float('nan')):.0f}); mean over {cons.n_frames} frame(s) drawn by randomised "
         f"systematic sampling")
    if a.get("neg_borrowed_cells"):
        s += f"; {a['neg_borrowed_cells']} positive cell(s) borrowed the nearest band"
    if sp.neg_abnormal_share is not None:
        s += (f"; negatives balanced from a base with {sp.neg_abnormal_share:.0%} of the mass on abnormal-ECG "
              f"negatives (weighted abnormal share {a.get('neg_abnormal_share', float('nan')):.3f})")
    return s + "; interval: bootstrap of the whole construction (pools resampled, weights recomputed, frames redrawn)"


def constructions(
    long: pd.DataFrame,
    *,
    names: Sequence[str] = tuple(SPECS),
    prevalence: float = D.PREVALENCE,
    n_frames: Optional[int] = None,
    min_positives: int = 5,
) -> dict[str, tuple[MatchedConstruction, str]]:
    """``name -> (construction, note)`` for each frame of ``names`` that can be built on the >= 8 s rows ``long``.

    ``long`` needs ``label``, ``source``, ``score``, ``age``, ``sex`` and (for the near-normal and phenotype
    frames) ``normal_ecg``. Records with a missing age or sex are left out of every matched frame. A frame
    with fewer than ``min_positives`` positives, or whose targets cannot be met, is left out with a log line.
    ``n_frames=None`` uses :data:`N_FRAMES` (:data:`N_FRAMES_COPIES` for copied frames).
    """
    if "age" not in long.columns or "sex" not in long.columns:
        raise ValueError("matched frames need 'age' and 'sex' columns (see with_age)")
    masks = _masks(long)
    age = long["age"].to_numpy(dtype=np.float64)
    male = (long["sex"].to_numpy() == MALE).astype(np.int64)
    abnormal = ((long["normal_ecg"].to_numpy(dtype=np.float64) == 0.0) if "normal_ecg" in long.columns
                else None)
    out: dict[str, tuple[MatchedConstruction, str]] = {}
    for name in names:
        sp = SPECS[name]
        pos, neg = masks[sp.positives].copy(), masks[f"neg_{sp.negatives}"].copy()
        if sp.window is not None:
            inside = (age >= sp.window[0]) & (age < sp.window[1])
            pos &= inside
            neg &= inside
        if pos.sum() < min_positives or neg.sum() == 0:
            print(f"[matched] {name}: {int(pos.sum())} positive(s), {int(neg.sum())} negative(s); not reported")
            continue
        nf = n_frames if n_frames is not None else (N_FRAMES_COPIES if sp.copies > 1 else N_FRAMES)
        try:
            cons = MatchedConstruction(name, sp, np.flatnonzero(pos), np.flatnonzero(neg), age, male, int(nf),
                                       float(prevalence), abnormal)
        except ValueError as e:
            print(f"[matched] {name}: {e}; not reported")
            continue
        out[name] = cons, _note(name, cons)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _fns(metric: str, point_permutations: int, ci_permutations: int) -> tuple[Callable, Callable]:
    if metric == "tpr_at_5":
        return (lambda y, s: M.challenge_score_fast(y, s, num_permutations=int(point_permutations)),
                lambda y, s: M.challenge_score_fast(y, s, num_permutations=int(ci_permutations)))
    if metric == "auroc":
        return M.auroc, M.auroc
    raise ValueError(f"unsupported metric {metric!r}")


def point_value(long: pd.DataFrame, cons: MatchedConstruction, frame_seed: int, fn: Callable) -> float:
    labels = long["label"].to_numpy(dtype=np.float64)
    scores = long["score"].to_numpy(dtype=np.float64)
    return float(np.mean([fn(labels[i], scores[i]) for i in cons.point_frames(frame_seed)]))


def summarise(
    long: pd.DataFrame,
    cons: MatchedConstruction,
    note: str,
    *,
    frame_seed: int,
    seed: int,
    metrics: Sequence[str] = METRICS,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> list[ScalarResult]:
    """Point (mean over ``cons.n_frames`` frames) and bootstrap interval of each metric for one frame family."""
    labels = long["label"].to_numpy(dtype=np.float64)
    scores = long["score"].to_numpy(dtype=np.float64)
    fns = [_fns(m, point_permutations, ci_permutations) for m in metrics]
    frames = cons.point_frames(frame_seed)
    points = [float(np.mean([full(labels[i], scores[i]) for i in frames])) for full, _ in fns]

    def replicate(_b: int, rng: np.random.Generator) -> list[float]:
        try:
            pools = cons.resample(rng)
        except ValueError:
            return [float("nan")] * len(fns)
        idxs = [cons.draw(rng, pools) for _ in range(cons.n_frames)]
        return [float(np.mean([PF._safe(cheap, labels[i], scores[i]) for i in idxs])) for _, cheap in fns]

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float)
    reps = reps.reshape(-1, len(metrics))
    n_neg, _, _ = cons.sizes(cons.n_pos)
    out = []
    for j, metric in enumerate(metrics):
        lo, hi, ext = D._interval(reps[:, j], points[j])
        perm = f"; {PF._perm_note(point_permutations, ci_permutations)}" if metric == "tpr_at_5" else ""
        out.append(ScalarResult(metric=metric, value=points[j], ci_low=lo, ci_high=hi, n_pos=cons.n_pos,
                                n_total=cons.n_pos + n_neg,
                                notes="; ".join(x for x in (note + perm, PF.FAST_NOTE, ext) if x),
                                extra={k: v for k, v in cons.attrs.items() if isinstance(v, (int, float))}))
    return out


def composite(
    long: pd.DataFrame,
    built: dict[str, tuple[MatchedConstruction, str]],
    *,
    seed: int,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
) -> Optional[ScalarResult]:
    """``T3m_test_composite``: the mean of the three matched analogues' ``tpr_at_5``, joint-bootstrap interval.

    Each replicate resamples the >= 8 s CODE-15% positives within normal-ECG strata, the SaMi-Trop positives
    and the shared CODE-15% negative pool once; each component keeps the resampled records inside its own
    selection (age window), recomputes its weights and redraws its frames. ``None`` unless all three
    components were built.
    """
    if not set(COMPONENTS) <= set(built):
        print(f"[matched] {COMPOSITE}: component(s) {sorted(set(COMPONENTS) - set(built))} missing; not reported")
        return None
    labels = long["label"].to_numpy(dtype=np.float64)
    scores = long["score"].to_numpy(dtype=np.float64)
    cons = {name: built[name][0] for name in COMPONENTS}
    masks = _masks(long)
    code_pos = np.flatnonzero(masks["code"])
    nn_mask = masks["code_normal_ecg"]
    nn_pos, rest_pos = code_pos[nn_mask[code_pos]], code_pos[~nn_mask[code_pos]]
    sami_pos = np.flatnonzero(masks["sami"])
    neg = np.flatnonzero(masks["neg_code"])
    for name, c in cons.items():
        if not np.isin(c.neg_pool, neg).all():
            raise AssertionError(f"{name}: negatives are not a subset of the shared {CODE} pool")
    full = _fns("tpr_at_5", point_permutations, ci_permutations)[0]
    points = {name: point_value(long, c, D.set_seed(seed, name), full) for name, c in cons.items()}
    value = float(np.mean([points[n] for n in COMPONENTS]))
    cheap = _fns("tpr_at_5", point_permutations, ci_permutations)[1]

    def keep(c: MatchedConstruction, idx: np.ndarray) -> np.ndarray:
        return idx[np.isin(idx, c.pos_pool)] if len(idx) else idx

    def replicate(_b: int, rng: np.random.Generator) -> float:
        r_nn = rng.choice(nn_pos, size=len(nn_pos), replace=True)
        r_rest = rng.choice(rest_pos, size=len(rest_pos), replace=True) if len(rest_pos) else rest_pos
        r_sami = rng.choice(sami_pos, size=len(sami_pos), replace=True)
        r_neg = rng.choice(neg, size=len(neg), replace=True)
        pos_for = {"L2m_reds": np.concatenate([r_nn, r_rest]), "L2m_sami": r_sami, "L2m_elsa": r_nn}
        vals = []
        for name in COMPONENTS:
            c = cons[name]
            p = keep(c, pos_for[name])
            nset = r_neg[np.isin(r_neg, c.neg_pool)]
            if len(p) == 0 or len(nset) == 0:
                return float("nan")
            try:
                pools = c.resample(rng, pos=p, neg=nset)
            except ValueError:
                return float("nan")
            idxs = [c.draw(rng, pools) for _ in range(c.n_frames)]
            vals.append(np.mean([PF._safe(cheap, labels[i], scores[i]) for i in idxs]))
        return float(np.mean(vals))

    reps = np.asarray(parallel_replicates(replicate, n_bootstrap, seed, n_jobs=n_jobs), dtype=float).reshape(-1)
    lo, hi, ext = D._interval(reps, value)
    comp = ", ".join(f"{cohort}~{name}={points[name]:.5f} (n_pos={cons[name].n_pos})"
                     for cohort, name in COHORT_ANALOGUES)
    note = (f"{COMPOSITE}: unweighted mean of the tpr_at_5 of the three demographically matched test-cohort "
            f"analogues (R8 Part 1); components {comp}; >= 8 s records at 2% against >= 8 s {CODE} negatives "
            f"drawn under matching weights; interval: joint bootstrap (CODE-15% positives resampled within "
            f"normal-ECG strata, SaMi-Trop positives and the shared negatives once per replicate, weights "
            f"recomputed and every component's frames redrawn); {PF._perm_note(point_permutations, ci_permutations)}")
    n_pos = int(cons["L2m_reds"].n_pos + cons["L2m_sami"].n_pos)
    n_total = int(n_pos + max(c.sizes(c.n_pos)[0] for c in cons.values()))
    return ScalarResult(metric="tpr_at_5", value=value, ci_low=lo, ci_high=hi, n_pos=n_pos, n_total=n_total,
                        notes="; ".join(x for x in (note, PF.FAST_NOTE, ext) if x),
                        extra={name: points[name] for name in COMPONENTS})


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def with_age(fold: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """``fold`` with ``age`` (and ``sex``, if missing) joined from the metadata on ``record``."""
    cols = ["record", "age"] + ([] if "sex" in fold.columns else ["sex"])
    meta = metadata[cols].drop_duplicates("record")
    out = fold.drop(columns=[c for c in ("age",) if c in fold.columns]).merge(meta, on="record", how="left",
                                                                              validate="many_to_one")
    if len(out) != len(fold):
        raise AssertionError("joining age changed the row count")
    return out


def matched_sets(
    fold: pd.DataFrame,
    *,
    names: Sequence[str] = tuple(SPECS),
    prevalence: float = D.PREVALENCE,
    n_frames: Optional[int] = None,
    seed: int = 0,
    min_positives: int = 5,
    n_bootstrap: int = M.N_BOOTSTRAP,
    ci_permutations: int = 16,
    point_permutations: int = 10**3,
    n_jobs: int = 1,
    long_seconds: float = D.LONG_SECONDS,
) -> dict[str, list[ScalarResult]]:
    """Every frame of ``names`` and, when its three components are among them, ``T3m_test_composite``."""
    long = PF._long(fold, long_seconds)
    if long.empty:
        return {}
    built = constructions(long, names=names, prevalence=prevalence, n_frames=n_frames, min_positives=min_positives)
    kw = dict(n_bootstrap=n_bootstrap, ci_permutations=ci_permutations, point_permutations=point_permutations,
              n_jobs=n_jobs)
    out: dict[str, list[ScalarResult]] = {}
    for name, (cons, note) in built.items():
        out[name] = summarise(long, cons, note, frame_seed=D.set_seed(seed, name), seed=seed, **kw)
    if set(COMPONENTS) <= set(names):
        comp = composite(long, built, seed=seed, **kw)
        if comp is not None:
            out[COMPOSITE] = [comp]
    return out


def point_estimates(
    fold: pd.DataFrame,
    *,
    names: Sequence[str] = tuple(SPECS),
    prevalence: float = D.PREVALENCE,
    n_frames: Optional[int] = None,
    seed: int = 0,
    point_permutations: int = 10**3,
    long_seconds: float = D.LONG_SECONDS,
    metrics: Sequence[str] = ("tpr_at_5",),
) -> dict[str, float]:
    """``{name[:metric]: point}`` without intervals: the exploratory read of R8 (and the composites of
    :data:`COMPOSITE` and :data:`ALT_COMPOSITES` whose components are built). The points equal
    :func:`matched_sets`' for the same arguments."""
    long = PF._long(fold, long_seconds)
    built = constructions(long, names=names, prevalence=prevalence, n_frames=n_frames)
    out: dict[str, float] = {}
    for name, (cons, _) in built.items():
        for metric in metrics:
            key = name if metric == "tpr_at_5" else f"{name}:{metric}"
            out[key] = point_value(long, cons, D.set_seed(seed, name), _fns(metric, point_permutations, 1)[0])
    if all(n in out for n in COMPONENTS):
        out[COMPOSITE] = float(np.mean([out[n] for n in COMPONENTS]))
    for alt, parts in ALT_COMPOSITES.items():
        if all(n in out for n in parts):
            out[alt] = float(np.mean([out[n] for n in parts]))
    return out


__all__ = ["AGE_EDGES", "ALT_COMPOSITES", "COHORT_ANALOGUES", "COMPONENTS", "COMPOSITE", "ELSA_CONTRAST", "ELSA_WINDOW", "EVAL_SETS",
           "FrameSpec", "REDS3_CONTRAST", "SAMI3_CONTRAST", "SAMI3_SCREENED_SHARE", "SAMI_SERONEG",
           "MatchedConstruction", "PROFILES", "Profile", "SENSITIVITY", "SPECS", "TASK", "Target", "UNMATCHED",
           "age_cells", "balance_weights", "class_weights", "composite", "constructions", "contrast_target",
           "draw_weighted", "individual_match", "is_matched_set", "match_weights", "matched_sets",
           "moments_target", "point_estimates", "summarise", "weighted_profile", "with_age"]
