"""S9.residual -- where the residual near-normal signal lives: single limb leads, the band above the
inherited low-pass, and rhythm. Registers the three exploratory findings the Discussion cites
(``paper/sections/discussion.tex`` "Rhythm features, single limb leads and detail above the inherited
low-pass band ...") as stream ``residual`` through :mod:`scripts.experiments.register_analysis`.

The exploratory originals (R4 facts 2 and 3, ``docs/journal/research/R4_infodecomp.md``; R5 finding F5,
``docs/journal/research/R5_sota_ecg.md``; handoff E14, L-C7, L-I2) were computed by scripts that were
lost and never registered. This file re-implements them. **Everything below was fixed before any result
of this file was looked at**; a change to it changes ``config_sha`` and appends a new row set.

Common to all three: reporting folds k = 0..4, head seeds s = 0..2 (15 runs per family), label policy
``any_positive`` (the runs' own), metrics only from :mod:`src.eval.metrics`, 1000x bootstrap intervals,
rows appended only through ``register_analysis.Analysis``. CPU only. Bulky intermediates (per-lead
logits, per-record band powers) go to ``data/scratch/s9_residual/``; the statistics files the
notes cite go to ``results/experiments/s9_residual/``.

(1) Single leads -- ``analysis_residual_single_lead`` (R4 fact 3)
------------------------------------------------------------------
Runs. Family ``in_CinC``: ``anchor_rebaseline_f<k>_s<s>`` (the CinC encoder ``anchor_good_disco``,
the anchor's in-domain head). Family ``in_E1``: ``own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<s>``
(encoder ``own_mc_mse_per_lead_b1_f<k>_s0``).

Per-lead logits. The run's saved head (``results/runs/<run_id>/head.pt``, an
:class:`src.models.heads.EnsembleHead` whose score is the unweighted mean of twelve per-lead logits) is
applied to the cached CLS features (``data/cache/features/<encoder>/cls.f32``) of the run's reporting-fold
rows (the row order of ``preds_outer_fold_all.parquet``), in the contiguous 4096-row blocks of
:func:`src.train.head.predict_head`; :meth:`EnsembleHead.per_lead_logits` gives the twelve logits and
their ``torch`` mean the 12-lead score. **Gate A:** the 12-lead mean must reproduce the registered
``score`` of ``preds_outer_fold_all.parquet`` to max |diff| <= 1e-5 (target 1e-6), or the run is
abandoned.

Frames. Primary ``P2n_near_normal``: the run's registered frame
(``preds_P2n_near_normal.parquet``, :mod:`src.compass.p2_near_normal` ``definition="normal_ecg"``: every
reporting-fold negative plus the ``normal_ecg == 1`` positives), in its registered row order. Secondary
``P2n_code_near_normal``: the same frame restricted to CODE-15% records (CODE-15% normal-ECG positives
against CODE-15% negatives; L-D8: the primary frame's positives include SaMi-Trop, a 100%-positive
cohort, against CODE-15% and PTB-XL negatives, so a lead could separate them by provenance).

Metric. TPR@5% of each of the 13 score vectors (12 single-lead logits, the 12-lead mean ``mean12``)
with exactly the registered construction: point = the organisers' scorer at 1000 permutations
(``interior_point_permutations``), interval = 1000x label-stratified record bootstrap with replicate
streams ``SeedSequence(<head seed>)`` (:func:`src.eval.report.bootstrap_replicates`), 16 permutations
per replicate, 2.5/97.5 percentiles, extended minimally to contain the point (as
:func:`src.eval.report.metric_with_ci`). :func:`src.eval.metrics.challenge_score_fast` is used, which
is the official scorer bit for bit (it runs the permutations only when a tie at the cut mixes classes).
**Gate B:** ``mean12`` on ``P2n_near_normal`` must reproduce the run's registered ``P2n_near_normal``
``tpr_at_5`` row (value and interval, |diff| <= 1e-9), or the run is abandoned.

Registered. Per run and frame, 13 ``tpr_at_5`` rows ``S9.residual:lead.<frame>.<lead>`` (lead in I, II,
III, aVR, aVL, aVF, V1..V6, mean12; model = encoder, split = ``outer_fold_<k>``, seed = head seed):
780 rows. Per family, frame and lead, one ``count`` row ``lead.<frame>.<lead>.folds_above_mean12``: the
number of reporting folds (of 5) in which the lead's head-seed-mean TPR@5% is strictly above
``mean12``'s (model ``family_<family>``, split ``outer_folds``): 48 rows. All twelve leads are
registered alike: lead III was singled out in R4 as the best of twelve *post hoc*, and nothing here
names it. Under a fair-coin null one given lead beats the mean in 5/5 folds with probability 1/32, so
"some lead in 5/5" has probability up to 12/32 for each (family, frame); a single lead is read as
carrying evidence the 12-lead average dilutes only if it is above ``mean12`` in 5/5 folds on the
primary frame in **both** families **and** in >= 4/5 folds on the CODE-only frame in both. The mean over
the 15 runs and the fold-clustered paired difference (lead - mean12: mean over head seeds per fold,
t interval over the 5 folds, ``scripts/experiments/s4c_readout.py`` ``clustered``) are computed from
the registered rows in the summary (not registered; the paper's macros recompute them the same way).

(2) Above the low-pass band -- ``analysis_residual_band_fraction`` (R4 fact 2)
-------------------------------------------------------------------------------
Population. CODE-15% records of reporting folds 0..4 with a label under ``any_positive``, in the two
canonical formats: ``10.2s`` (400 Hz, 4096 samples: the CODE-15% records of >= 8 s; primary) and
``7.3s`` (400 Hz, 2934 samples; secondary). Non-canonical lengths are excluded. Each format is
analysed on its own (format is label-informative: 4.6% vs 0.7% positive).

Sample. Every positive. Negatives: per (format, outer fold), ``min(R * n_pos, n_neg)`` drawn without
replacement by ``numpy.random.default_rng([20261022, k, f])`` (f = 0 for 10.2s, 1 for 7.3s), with
R = 20 for 10.2s and R = 5 for 7.3s (at R = 20 the 7.3s draw would be ~97% of the negatives; AUROC is
prevalence-free and its precision there is set by the 9,246 positives).

Features, from the raw WFDB record at its native 400 Hz, through :mod:`src.compass.dataset_shift` (the
S9.shift fingerprint code): the first 7.0 s (``RAW_WINDOW_S``), non-finite samples set to 0, flat leads
(SD < 1 uV) dropped, the lead-averaged Welch PSD (``welch_psd``: 4 s Hann segments, 3 s overlap,
0.25 Hz bins). ``share_40_100`` = power in [40, 100) Hz over power in [0.5, 100) Hz
(``_spectral_block``; primary). ``share_16_40`` = the same for [16, 40) Hz (secondary: the part of the
band a 0.5-40 Hz input would restore). ``share_40_100_hf`` = ``share_40_100`` with +/- 2 Hz around the
mains lines (``_harmonic_free``: 50, 60 and 100 Hz in this range) removed from numerator and
denominator (secondary: a broadband floor, not mains interference). ``pl120_ratio_db``
(``line_ratio_db`` on the same PSD, i.e. ``line_features``): the strong 120 Hz line flag of S9.shift is
``pl120_ratio_db >= 30 dB`` (``dataset_shift.LINE120_DB``); for 10.2s records it is cross-checked
against ``line_scan_10s.parquet``.

Subsets and frames. Subset ``all`` and subset ``noline`` (records with the strong 120 Hz line removed
from both classes). Frame ``all_pos`` (every positive vs the sampled negatives) and frame
``normal_ecg`` (``normal_ecg == 1`` positives vs ``normal_ecg == 1`` sampled negatives; R4's frame).

Metric. AUROC (:func:`src.eval.metrics.auroc`) of the feature as the score for positive (1) vs
negative (0), 1000x label-stratified **patient-cluster** bootstrap
(:func:`src.compass.label_bias.cluster_bootstrap`, seed 0; labels are patient-constant under
``any_positive``). Registered: ``auroc`` rows ``band.<feature>.<format>.<subset>.<frame>`` (2 formats x
2 subsets x 2 frames x 3 features = 24; model ``dataset``, split ``all``), the medians of
``share_40_100`` by class (patient-cluster interval), and census counts (records read, unreadable).
Reading: AUROC > 0.5 means more relative 40-100 Hz power in positives. Within a format and without
the 120 Hz sub-chain, a value well above 0.5 is a within-CODE acquisition difference the anchor's
16 Hz low-pass removes. Whether it is a noise floor rather than QRS fragmentation (R4's baseline vs QRS
windows) is **not** re-tested here.

(3) Rhythm -- ``analysis_residual_rhythm_stack`` (R5 F5)
--------------------------------------------------------
Runs. Family ``in_CinC`` only (the CinC encoder's score): ``anchor_rebaseline_f<k>_s<s>``.

Frames (evaluation = reporting fold k). Primary ``P2n_near_normal`` (the registered frame, as in (1)).
Secondary ``P2n_code_near_normal`` (CODE-15% only) and ``P2n_code_7.3s_near_normal`` (CODE-15% 7.3s
records only: one acquisition format, so no descriptor can stand in for record length). Training =
the same definition applied to the run's training pool, ``preds_train_pool_f<k>.parquet`` (the head's
in-sample scores on the records it was fitted to; this favours the score over any added block, i.e.
it is conservative for the rhythm gain).

Models. ``base`` = [logit, age, sex]; ``plus_rhythm`` = base + the ten rhythm-view descriptors
(:data:`src.models.heads.RHYTHM_VIEW_NAMES`: hr_mean, hr_std, rr_sdnn_ms, rr_rmssd_ms, rr_pnn50,
rr_cv and the four dwt interval proxies; the S3.3 classical cache read by
:func:`src.data.rhythm_view.open_cache` with the record-order check and :func:`from_cache`). Age is
clipped to [0, 90] (``AGE_CLIP``: PTB-XL codes > 89 y as 300), sex is +1 male / -1 female. Missing
descriptors take the training frame's median plus one missingness indicator each. Every column is
standardised on the training frame (``StandardScaler``); rhythm z-scores are clipped at +/- 5
(``RHYTHM_Z_CLIP``, as the head's rhythm view). ``LogisticRegression`` (sklearn defaults: L2, C = 1,
lbfgs; ``max_iter`` 5000), unweighted. Score = ``decision_function`` on the evaluation frame. ``score``
= the run's raw logit, for reference.

Metric. AUROC (:func:`src.eval.metrics.auroc`), 1000x label-stratified record bootstrap
(:func:`src.eval.report.metric_with_ci`, seed 0: the same resamples for the three arms of a frame, so
the arms are paired). Registered: ``auroc`` rows ``rhythm.<frame>.<arm>`` per run (3 frames x 3 arms x
15 runs = 135; model ``anchor_good_disco``, split ``outer_fold_<k>``, seed = head seed). The gain
``plus_rhythm - base`` is a fold-clustered paired difference computed from those rows (mean over head
seeds per fold, t interval over the 5 folds; summary). Reading: rhythm "adds" only if the gain's
fold-clustered interval excludes 0 on the CODE-only frames, not just on the provenance-mixed primary.
**Confound, untestable here (R5):** CODE-15% positives are self-reported, i.e. patients who know their
diagnosis and may be treated (rate-controlling drugs lower heart rate), so an HR/HRV gain may reflect
"known Chagas patient under care" rather than infection, and would not transfer to serology-screened
cohorts.

Stages and use::

    PY=.venv/bin/python; export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OPENBLAS_NUM_THREADS=4
    $PY -m scripts.experiments.s9_residual --stage logits  --workers 6    # per-lead logits (torch, CPU; NFS-bound)
    $PY -m scripts.experiments.s9_residual --stage leads   --workers 24   # (1) TPR@5% per lead, register
    $PY -m scripts.experiments.s9_residual --stage rhythm  --workers 24   # (3) stacked logistic models, register
    $PY -m scripts.experiments.s9_residual --stage band    --workers 24   # (2) raw band powers, register
    $PY -m scripts.experiments.s9_residual --stage summary                # registry-backed summary.{json,md}
    $PY -m scripts.experiments.s9_residual --stage all --workers 24
    ... --dry-run   # compute everything, append nothing

Task S9.residual (stream ``residual``).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import dataset_shift as DS  # noqa: E402
from src.eval import metrics as M  # noqa: E402

STREAM = "residual"
TASK = "S9.residual"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
FEATURES_ROOT = REPO_ROOT / "data" / "cache" / "features"
RHYTHM_CACHE = FEATURES_ROOT / "classical"
WFDB_ROOT = REPO_ROOT / "data" / "wfdb"
RUNS_ROOT = REPO_ROOT / "results" / "runs"
OUT_REPO = REPO_ROOT / "results" / "experiments" / "s9_residual"
SCRATCH = Path("data/scratch/s9_residual")
LINE_SCAN_10S = Path("data/derived/swissbeatsnet_250hz/analysis/dataset_shift/"
                     "line_scan_10s.parquet")

FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
#: family -> (run_id template, encoder template)
FAMILIES = {
    "in_CinC": ("anchor_rebaseline_f{k}_s{s}", "anchor_good_disco"),
    "in_E1": ("own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{s}", "own_mc_mse_per_lead_b1_f{k}_s0"),
}
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
MEAN_KEY = "mean12"

#: (1) the registered construction of the interior proxy frames (configs/anchor_rebaseline.yaml ``eval``)
N_BOOTSTRAP = M.N_BOOTSTRAP
CI_PERMUTATIONS = 16
POINT_PERMUTATIONS = 10**3
PREDICT_BLOCK = 4096  # src.train.head.predict_head batch_size
GATE_A_TOL = 1e-5
GATE_B_TOL = 1e-9
LEAD_FRAMES = ("P2n_near_normal", "P2n_code_near_normal")

#: (2)
BAND_SEED = 20261022
BAND_FORMATS = {"10.2s": (400, 4096, 20), "7.3s": (400, 2934, 5)}  # fmt -> (fs, n_samples, negatives per positive)
BAND_FEATURES = ("share_40_100", "share_16_40", "share_40_100_hf")
BAND_SUBSETS = ("all", "noline")
BAND_FRAMES = ("all_pos", "normal_ecg")
LINE120_DB = 30.0  # scripts/experiments/dataset_shift.py LINE120_DB (asserted equal at run time)

#: (3)
RHYTHM_FRAMES = ("P2n_near_normal", "P2n_code_near_normal", "P2n_code_7.3s_near_normal")
RHYTHM_ARMS = ("score", "base", "plus_rhythm")
LR_MAX_ITER = 5000

R5_CONFOUND = ("confound (R5 F5, untestable here): CODE-15% positives are self-reported and may be treated "
               "(rate-controlling drugs lower heart rate), so a rhythm gain may reflect known, treated patients "
               "rather than infection")


def _env() -> None:
    os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{os.environ.get('USER', 'user')}")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except Exception:  # noqa: BLE001 - best effort
        pass


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _analysis(name: str, params: dict, *, dry_run: bool, **kw):
    from scripts.experiments.register_analysis import Analysis

    return Analysis(STREAM, name, script=__file__, params=params, dry_run=dry_run, **kw)


def run_ids(family: str) -> dict[tuple[int, int], str]:
    tmpl = FAMILIES[family][0]
    return {(k, s): tmpl.format(k=k, s=s) for k in FOLDS for s in SEEDS}


def encoder_of(family: str, k: int) -> str:
    return FAMILIES[family][1].format(k=k)


# ===========================================================================
# Pure pieces (tested in tests/test_s9_residual.py)
# ===========================================================================


def load_head(run_dir: Path):
    """The run's fitted head from ``head.pt`` (``src.run.save_head`` format), rebuilt by ``build_head``.

    Heads saved before ``spec`` was added (the September anchor runs) carry only ``kind``, ``n_leads`` and
    ``emb_dim``; they are :class:`EnsembleHead` (as ``src.compass.p1_runner.load_head`` rebuilds them).
    """
    import torch

    from src.models.heads import build_head

    payload = torch.load(Path(run_dir) / "head.pt", map_location="cpu", weights_only=True)
    spec = payload.get("spec") or {"kind": str(payload.get("kind", "non_linear")),
                                   "n_leads": int(payload.get("n_leads", 12)), "emb_dim": int(payload["emb_dim"])}
    head = build_head(**spec)
    head.load_state_dict(payload["state_dict"], strict=True)
    if not hasattr(head, "per_lead_logits"):
        raise TypeError(f"{run_dir}: head kind {payload.get('kind')!r} has no per-lead logits")
    return head.eval()


def per_lead_logits(head, feats, batch_size: int = PREDICT_BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """``([N, n_leads] per-lead logits, [N] their mean)`` in float32, in ``predict_head``'s contiguous blocks.

    The mean is ``torch``'s ``mean(dim=1)`` of the per-lead block, i.e. exactly what
    :meth:`EnsembleHead.forward` returns, so it equals :func:`src.train.head.predict_head`'s output.
    ``feats`` is anything with ``shape`` and slice indexing (``np.ndarray``, memmap, ``_RowView``).
    """
    import torch

    n = int(feats.shape[0])
    n_leads = int(getattr(head, "n_leads", feats.shape[1]))
    leads = np.empty((n, n_leads), dtype=np.float32)
    mean = np.empty(n, dtype=np.float32)
    head.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            x = torch.from_numpy(np.array(feats[start:stop], dtype=np.float32, copy=True))
            pl = head.per_lead_logits(x).float()
            leads[start:stop] = pl.cpu().numpy()
            mean[start:stop] = pl.mean(dim=1).cpu().numpy()
    return leads, mean


def tpr_with_ci(labels: np.ndarray, scores: np.ndarray, seed: int, *, n_bootstrap: int = N_BOOTSTRAP,
                point_permutations: int = POINT_PERMUTATIONS,
                ci_permutations: int = CI_PERMUTATIONS) -> tuple[float, float, float, Optional[str]]:
    """TPR@5% with the registered construction of the interior proxy frames (module docstring (1)).

    Point: the organisers' scorer at ``point_permutations``; interval: label-stratified bootstrap
    replicates of :func:`src.eval.report.bootstrap_replicates` (streams ``SeedSequence(seed)``) at
    ``ci_permutations``, percentile 2.5/97.5, extended minimally to contain the point. Uses
    :func:`src.eval.metrics.challenge_score_fast`, bit-identical to the official scorer.
    """
    from src.eval.report import bootstrap_replicates

    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    point = float(M.challenge_score_fast(y, s, num_permutations=point_permutations))
    fn = partial(M.challenge_score_fast, num_permutations=ci_permutations)
    reps = bootstrap_replicates(fn, y, s, n_bootstrap=n_bootstrap, seed=seed, n_jobs=1)
    finite = reps[np.isfinite(reps)]
    if finite.size == 0:
        return point, float("nan"), float("nan"), None
    lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    note = None
    if not (lo <= point <= hi):
        note = (f"percentile interval [{lo:.5f}, {hi:.5f}] did not contain the point estimate (bootstrap bias); "
                "extended to include it")
        lo, hi = min(lo, point), max(hi, point)
    return point, lo, hi, note


def band_fractions(x: np.ndarray, fs: float, *, window_s: float = DS.RAW_WINDOW_S) -> dict[str, float]:
    """Relative band powers of a raw record ``x [T, L]`` (mV) at its native ``fs`` (module docstring (2)).

    The first ``window_s`` s, non-finite samples set to 0, flat leads (SD < 1 uV) dropped, lead-averaged
    Welch PSD (:func:`src.compass.dataset_shift.welch_psd`). Returns ``share_40_100``, ``share_16_40``
    (:func:`_spectral_block`: power in the band over 0.5-100 Hz power), ``share_40_100_hf`` (the same with
    +/- 2 Hz around every mains harmonic removed from numerator and denominator), the line ratios
    ``pl50/60/100/120_ratio_db`` and ``n_live`` (leads used).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    w = x[: int(round(window_s * fs))].copy()
    w[~np.isfinite(w)] = 0.0
    sd = (w - w.mean(axis=0, keepdims=True)).std(axis=0)
    live = sd >= 1e-3
    f, p = DS.welch_psd(w[:, live] if live.any() else w, fs)
    pm = p.mean(axis=1)
    blk = DS._spectral_block(f, pm, fs)
    clean = (pm * DS._harmonic_free(f))[:, None]
    total_hf = float(DS.band_power(f, clean, *DS.TOTAL_BAND)[0])
    hf = float(DS.band_power(f, clean, 40.0, 100.0)[0]) / total_hf if total_hf > 0 else float("nan")
    out = {"share_40_100": float(blk["share_40_100"]), "share_16_40": float(blk["share_16_40"]),
           "share_40_100_hf": hf, "n_live": int(live.sum())}
    for f0 in DS.LINES:
        out[f"pl{int(f0)}_ratio_db"] = float(blk[f"pl{int(f0)}_ratio_db"])
    return out


def rhythm_design(raw: np.ndarray, medians: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Raw descriptors ``[N, d]`` (NaN = missing) -> ``([N, 2d] imputed values + missingness flags, medians)``.

    ``medians`` (per column) are the training frame's; computed from ``raw`` when ``None`` (an all-missing
    column gets 0).
    """
    raw = np.asarray(raw, dtype=np.float64)
    miss = ~np.isfinite(raw)
    if medians is None:
        with np.errstate(all="ignore"):
            medians = np.array([np.nanmedian(c) if np.isfinite(c).any() else 0.0 for c in raw.T], dtype=np.float64)
    filled = np.where(miss, medians[None, :], raw)
    return np.concatenate([filled, miss.astype(np.float64)], axis=1), medians


def demographic_columns(age, sex) -> np.ndarray:
    """``[N, 2]``: age clipped to ``AGE_CLIP`` (PTB-XL's 300 code -> 90), sex +1 male / -1 female / 0 other."""
    from src.models.heads import AGE_CLIP, _sex_pm1, _to_float

    a = np.array([_to_float(v) for v in np.asarray(age, dtype=object)], dtype=np.float64)
    a = np.clip(a, *AGE_CLIP)
    sx = np.array([_sex_pm1(v) for v in np.asarray(sex, dtype=object)], dtype=np.float64)
    return np.stack([a, sx], axis=1)


def fit_stack(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, *,
              clip_cols: Optional[Sequence[int]] = None, clip: Optional[float] = None,
              max_iter: int = LR_MAX_ITER) -> tuple[np.ndarray, dict[str, Any]]:
    """Standardise on the training rows, optionally clip some z-scored columns at +/- ``clip``, fit an
    L2 logistic regression (sklearn defaults) and return ``decision_function`` on ``X_eval`` plus a
    small fit record. Training rows with a non-finite base column are an error (impute first)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_train = np.asarray(X_train, dtype=np.float64)
    X_eval = np.asarray(X_eval, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int64)
    if not (np.isfinite(X_train).all() and np.isfinite(X_eval).all()):
        raise ValueError("fit_stack needs finite design matrices; impute missing values first")
    sc = StandardScaler().fit(X_train)
    Zt, Ze = sc.transform(X_train), sc.transform(X_eval)
    if clip is not None and clip_cols is not None and len(clip_cols):
        cols = np.asarray(list(clip_cols), dtype=np.int64)
        Zt[:, cols] = np.clip(Zt[:, cols], -clip, clip)
        Ze[:, cols] = np.clip(Ze[:, cols], -clip, clip)
    lr = LogisticRegression(max_iter=max_iter).fit(Zt, y)
    info = {"n_iter": int(np.max(lr.n_iter_)), "converged": bool(np.max(lr.n_iter_) < max_iter),
            "coef": [float(v) for v in lr.coef_.ravel()], "intercept": float(lr.intercept_[0]),
            "n_train": int(len(y)), "n_train_pos": int(y.sum())}
    return lr.decision_function(Ze), info


def fold_clustered(values: dict[tuple[int, int], float], ref: Optional[dict[tuple[int, int], float]] = None
                   ) -> Optional[dict[str, Any]]:
    """``values - ref`` (or ``values``) paired by (fold, head seed): mean over the 3 head seeds per fold,
    t interval over the 5 folds (``s4c_readout.clustered``); ``None`` unless all 15 pairs exist."""
    from scripts.experiments.s4c_readout import clustered

    per_fold = {}
    for k in FOLDS:
        v = [values[(k, s)] - (ref[(k, s)] if ref is not None else 0.0)
             for s in SEEDS if (k, s) in values and (ref is None or (k, s) in ref)]
        if len(v) != len(SEEDS):
            return None
        per_fold[k] = float(np.mean(v))
    return clustered(per_fold)


def seed_means(values: dict[tuple[int, int], float]) -> dict[int, float]:
    return {k: float(np.mean([values[(k, s)] for s in SEEDS])) for k in FOLDS}


# ===========================================================================
# Shared loaders
# ===========================================================================


def load_meta() -> pd.DataFrame:
    return DS.annotate(pd.read_parquet(METADATA))


def _registered_rows(run_ids_: set[str], eval_sets: set[str], metric: str) -> dict[tuple[str, str], dict]:
    """Newest registry row per (run_id, eval_set) for the given runs (fast scan of the registry file)."""
    from src.eval import registry as R

    out: dict[tuple[str, str], dict] = {}
    with open(R.REGISTRY_PATH, encoding="utf-8") as fh:
        for line in fh:
            if not any(e in line for e in eval_sets):
                continue
            r = json.loads(line)
            if r.get("run_id") in run_ids_ and r.get("eval_set") in eval_sets and r.get("metric") == metric:
                key = (r["run_id"], r["eval_set"])
                if key not in out or str(r["timestamp"]) >= str(out[key]["timestamp"]):
                    out[key] = r
    return out


def logits_path(run_id: str) -> Path:
    return SCRATCH / "perlead" / f"{run_id}.npz"


# ===========================================================================
# Stage logits: per-lead logits of every (1) run, one sequential pass per feature cache
# ===========================================================================


def _logits_job(job: tuple[str, list[tuple[int, list[tuple[int, str]]]]]) -> dict[str, Any]:
    """One feature cache: stream it once in file order, hand each reporting fold's rows to its heads in
    ``predict_head``'s 4096-row blocks, save per-run logits and check Gate A."""
    _env()
    import torch

    torch.set_num_threads(4)
    from src.run import open_features

    encoder, fold_runs = job
    feats = open_features(FEATURES_ROOT, encoder, "cls")
    n_rows = int(feats.shape[0])
    plan = {}
    for k, runs in fold_runs:
        ref = pd.read_parquet(RUNS_ROOT / runs[0][1] / "preds_outer_fold_all.parquet", columns=["record", "row", "score"])
        rows = ref["row"].to_numpy(dtype=np.int64)
        if not np.all(np.diff(rows) > 0):
            raise ValueError(f"{runs[0][1]}: preds_outer_fold_all rows are not in cache order")
        heads = {rid: load_head(RUNS_ROOT / rid) for _s, rid in runs}
        refs = {}
        for _s, rid in runs:
            r = pd.read_parquet(RUNS_ROOT / rid / "preds_outer_fold_all.parquet", columns=["row", "score"])
            if not np.array_equal(r["row"].to_numpy(dtype=np.int64), rows):
                raise ValueError(f"{rid}: reporting-fold rows differ from {runs[0][1]}")
            refs[rid] = r["score"].to_numpy(dtype=np.float64)
        plan[k] = {"rows": rows, "heads": heads, "refs": refs, "buf": [], "nbuf": 0, "done": 0,
                   "leads": {rid: np.empty((len(rows), 12), np.float32) for rid in heads},
                   "mean": {rid: np.empty(len(rows), np.float32) for rid in heads}}
    need = np.zeros(n_rows, dtype=np.int8)
    which = np.full(n_rows, -1, dtype=np.int64)
    for k, p in plan.items():
        need[p["rows"]] = 1
        which[p["rows"]] = k

    def flush(p, final: bool = False) -> None:
        while p["nbuf"] >= PREDICT_BLOCK or (final and p["nbuf"] > 0):
            block = np.concatenate(p["buf"], axis=0) if len(p["buf"]) > 1 else p["buf"][0]
            take, rest = block[:PREDICT_BLOCK], block[PREDICT_BLOCK:]
            a, b = p["done"], p["done"] + len(take)
            for rid, head in p["heads"].items():
                lg, mn = per_lead_logits(head, take, batch_size=PREDICT_BLOCK)
                p["leads"][rid][a:b] = lg
                p["mean"][rid][a:b] = mn
            p["done"] = b
            p["buf"] = [rest] if len(rest) else []
            p["nbuf"] = len(rest)

    t0 = time.time()
    chunk = 8192
    first, last = int(np.flatnonzero(need)[0]), int(np.flatnonzero(need)[-1]) + 1
    for start in range(first - first % chunk, last, chunk):
        stop = min(start + chunk, n_rows)
        sel = np.flatnonzero(need[start:stop])
        if sel.size == 0:
            continue
        block = np.array(feats[start:stop], dtype=np.float32)
        wk = which[start:stop][sel]
        for k in np.unique(wk):
            p = plan[int(k)]
            p["buf"].append(block[sel[wk == k]])
            p["nbuf"] += int((wk == k).sum())
            flush(p)
    out: dict[str, Any] = {"encoder": encoder, "seconds": None, "runs": {}}
    for k, p in plan.items():
        flush(p, final=True)
        if p["done"] != len(p["rows"]):
            raise RuntimeError(f"{encoder} fold {k}: {p['done']} of {len(p['rows'])} rows scored")
        for rid in p["heads"]:
            diff = np.abs(p["mean"][rid].astype(np.float64) - p["refs"][rid])
            gate = float(diff.max())
            path = logits_path(rid)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, rows=p["rows"], leads=p["leads"][rid], mean=p["mean"][rid])
            out["runs"][rid] = {"fold": int(k), "n": int(len(p["rows"])), "gate_a_max_abs_diff": gate,
                                "gate_a_n_exact": int((diff == 0).sum()), "path": str(path)}
    out["seconds"] = time.time() - t0
    return out


def stage_logits(workers: int) -> dict[str, Any]:
    jobs: dict[str, list] = {}
    for fam in FAMILIES:
        ids = run_ids(fam)
        for k in FOLDS:
            jobs.setdefault(encoder_of(fam, k), []).append((k, [(s, ids[(k, s)]) for s in SEEDS]))
    todo = [(enc, fr) for enc, fr in jobs.items()
            if not all(logits_path(rid).exists() for _k, runs in fr for _s, rid in runs)]
    print(f"[logits] {len(todo)} feature cache(s) to stream ({len(jobs) - len(todo)} done)", flush=True)
    results = {}
    if todo:
        with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for res in pool.imap_unordered(_logits_job, todo):
                print(f"[logits] {res['encoder']}: {len(res['runs'])} runs in {res['seconds']:.0f}s; gate A max "
                      f"{max(v['gate_a_max_abs_diff'] for v in res['runs'].values()):.2e}", flush=True)
                results.update(res["runs"])
    gate_file = SCRATCH / "perlead" / "gate_a.json"
    prev = json.loads(gate_file.read_text()) if gate_file.exists() else {}
    prev.update(results)
    gate_file.write_text(json.dumps(prev, indent=1) + "\n")
    bad = {r: v["gate_a_max_abs_diff"] for r, v in prev.items() if v["gate_a_max_abs_diff"] > GATE_A_TOL}
    if bad:
        raise RuntimeError(f"Gate A failed (mean of per-lead logits vs registered score): {bad}")
    return prev


# ===========================================================================
# Stage leads: (1) TPR@5% per lead on the P2n frames
# ===========================================================================


def lead_frames(run_id: str, rows: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    """``frame -> (labels, positions into the run's reporting-fold rows, frame table)`` for :data:`LEAD_FRAMES`."""
    f = pd.read_parquet(RUNS_ROOT / run_id / "preds_P2n_near_normal.parquet")
    pos = np.searchsorted(rows, f["row"].to_numpy(dtype=np.int64))
    if not np.array_equal(rows[pos], f["row"].to_numpy(dtype=np.int64)):
        raise ValueError(f"{run_id}: P2n frame rows outside the reporting fold")
    out = {"P2n_near_normal": (f["label"].to_numpy(np.float64), pos, f)}
    code = (f["source"] == "CODE-15%").to_numpy()
    fc = f[code].reset_index(drop=True)
    out["P2n_code_near_normal"] = (fc["label"].to_numpy(np.float64), pos[code], fc)
    return out


def _lead_job(job: tuple[str, str, int, str]) -> dict[str, Any]:
    _env()
    run_id, frame, seed, key = job
    d = np.load(logits_path(run_id))
    y, pos, _f = lead_frames(run_id, d["rows"])[frame]
    s = (d["mean"] if key == MEAN_KEY else d["leads"][:, LEAD_NAMES.index(key)])[pos]
    v, lo, hi, note = tpr_with_ci(y, s, seed)
    return {"run_id": run_id, "frame": frame, "key": key, "value": v, "ci_low": lo, "ci_high": hi, "note": note,
            "n_pos": int(y.sum()), "n_total": int(len(y))}


def _lead_params() -> dict[str, Any]:
    return {"task": TASK, "families": FAMILIES, "folds": FOLDS, "seeds": SEEDS, "leads": LEAD_NAMES,
            "frames": {"P2n_near_normal": "registered preds_P2n_near_normal.parquet (all negatives + normal_ecg "
                                          "positives of the reporting fold)",
                       "P2n_code_near_normal": "P2n_near_normal restricted to CODE-15% records"},
            "per_lead": "EnsembleHead.per_lead_logits on cached CLS, predict_head blocks of 4096; mean12 = torch mean",
            "metric": "tpr_at_5", "n_bootstrap": N_BOOTSTRAP, "ci_permutations": CI_PERMUTATIONS,
            "point_permutations": POINT_PERMUTATIONS, "bootstrap_seed": "head seed",
            "gate_a_tol": GATE_A_TOL, "gate_b_tol": GATE_B_TOL,
            "folds_above_mean12": "count of folds whose head-seed-mean TPR@5% of the lead is strictly above mean12's"}


def stage_leads(workers: int, dry_run: bool) -> dict[str, Any]:
    gate_a = json.loads((SCRATCH / "perlead" / "gate_a.json").read_text())
    jobs = []
    fam_of: dict[str, tuple[str, int, int]] = {}
    for fam in FAMILIES:
        for (k, s), rid in run_ids(fam).items():
            if rid not in gate_a or gate_a[rid]["gate_a_max_abs_diff"] > GATE_A_TOL:
                raise RuntimeError(f"{rid}: no per-lead logits passing gate A; run --stage logits")
            fam_of[rid] = (fam, k, s)
            for frame in LEAD_FRAMES:
                for key in (MEAN_KEY, *LEAD_NAMES):
                    jobs.append((rid, frame, s, key))
    print(f"[leads] {len(jobs)} bootstrap jobs (1000x each) on {workers} workers", flush=True)
    t0 = time.time()
    res: dict[tuple[str, str, str], dict] = {}
    with mp.get_context("fork").Pool(workers, initializer=_env) as pool:
        for i, r in enumerate(pool.imap_unordered(_lead_job, jobs, chunksize=1)):
            res[(r["run_id"], r["frame"], r["key"])] = r
            if (i + 1) % 100 == 0:
                print(f"[leads] {i + 1}/{len(jobs)} in {time.time() - t0:.0f}s", flush=True)
    # Gate B: mean12 on P2n_near_normal reproduces the registered P2n_near_normal tpr_at_5 row
    reg = _registered_rows(set(fam_of), {"P2n_near_normal"}, "tpr_at_5")
    gate_b = {}
    for rid in fam_of:
        mine = res[(rid, "P2n_near_normal", MEAN_KEY)]
        row = reg.get((rid, "P2n_near_normal"))
        if row is None:
            raise RuntimeError(f"{rid}: no registered P2n_near_normal tpr_at_5 row")
        d = max(abs(mine["value"] - row["value"]), abs(mine["ci_low"] - row["ci_low"]),
                abs(mine["ci_high"] - row["ci_high"]))
        gate_b[rid] = {"max_abs_diff": d, "registered": [row["value"], row["ci_low"], row["ci_high"]],
                       "recomputed": [mine["value"], mine["ci_low"], mine["ci_high"]],
                       "n_pos": [row["n_pos"], mine["n_pos"]], "n_total": [row["n_total"], mine["n_total"]]}
    (OUT_REPO).mkdir(parents=True, exist_ok=True)
    (OUT_REPO / "single_lead_gate_b.json").write_text(json.dumps(gate_b, indent=1) + "\n")
    bad = {r: g["max_abs_diff"] for r, g in gate_b.items() if not g["max_abs_diff"] <= GATE_B_TOL}
    if bad:
        raise RuntimeError(f"Gate B failed (mean12 vs registered P2n_near_normal tpr_at_5): {bad}")
    print(f"[leads] gate B passed on {len(gate_b)} runs (max |diff| "
          f"{max(g['max_abs_diff'] for g in gate_b.values()):.1e})", flush=True)

    an = _analysis("single_lead", _lead_params(), dry_run=dry_run)
    for rid, (fam, k, s) in sorted(fam_of.items(), key=lambda t: (t[1][0], t[1][1], t[1][2])):
        enc = encoder_of(fam, k)
        for frame in LEAD_FRAMES:
            for key in (*LEAD_NAMES, MEAN_KEY):
                r = res[(rid, frame, key)]
                what = "the 12-lead mean (the head's own score)" if key == MEAN_KEY else f"lead {key}'s logit alone"
                notes = (f"run {rid}; family {fam}; frame {frame}; score = {what}; per-lead logits recomputed from "
                         f"head.pt on cached CLS (gate A max |mean - registered score| "
                         f"{gate_a[rid]['gate_a_max_abs_diff']:.1e}); stat=tpr_at_5 via src.eval.metrics "
                         f"(challenge_score_fast = official scorer); point permutations={POINT_PERMUTATIONS}; "
                         f"ci={N_BOOTSTRAP}x label-stratified bootstrap over records, seed {s} (the P2 construction), "
                         f"ci permutations={CI_PERMUTATIONS}; all 12 leads registered alike (no lead pre-selected)")
                if r["note"]:
                    notes += "; " + r["note"]
                an.scalar(f"lead.{frame}.{key}", "tpr_at_5", r["value"], ci=(r["ci_low"], r["ci_high"]),
                          n_pos=r["n_pos"], n_total=r["n_total"], notes=notes, model=enc, split=f"outer_fold_{k}",
                          seed=s)
    counts: dict[str, Any] = {}
    for fam in FAMILIES:
        ids = run_ids(fam)
        for frame in LEAD_FRAMES:
            m = seed_means({ks: res[(rid, frame, MEAN_KEY)]["value"] for ks, rid in ids.items()})
            for key in LEAD_NAMES:
                lm = seed_means({ks: res[(rid, frame, key)]["value"] for ks, rid in ids.items()})
                above = pd.Series([lm[k] > m[k] for k in FOLDS])
                counts[f"{fam}.{frame}.{key}"] = int(above.sum())
                an.describe(f"lead.{frame}.{key}.folds_above_mean12", "count", above,
                            model=f"family_{fam}", split="outer_folds", seed=0,
                            notes=(f"family {fam}; frame {frame}; number of reporting folds (of {len(FOLDS)}) in which "
                                   f"the head-seed-mean TPR@5% of lead {key}'s logit alone is strictly above that of "
                                   f"the 12-lead mean; from the per-run rows of this analysis; all 12 leads counted "
                                   f"alike (R4 picked lead III post hoc)"))
    an.write_json(OUT_REPO / "single_lead.json")
    an.report()
    return {"counts": counts, "seconds": time.time() - t0}


# ===========================================================================
# Stage rhythm: (3) stacked logistic models on the normal-ECG frames
# ===========================================================================

_RW: dict[str, Any] = {}


def _rhythm_init(meta_path: str) -> None:
    _env()
    from src.data import rhythm_view
    from src.data.signals import records_sha256

    meta = load_meta()
    cache = rhythm_view.open_cache(RHYTHM_CACHE, records_sha256([str(r) for r in meta["record"].to_numpy()]))
    _RW.update(meta=meta.set_index("record", drop=False), cache=cache)


def _frame_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rows of ``df`` (needs label, normal_ecg, source, fmt) in each :data:`RHYTHM_FRAMES` frame."""
    lab = df["label"].to_numpy(dtype=np.float64)
    ne = df["normal_ecg"].to_numpy(dtype=np.float64)
    base = (lab == 0) | ((lab == 1) & (ne == 1))
    code = (df["source"] == "CODE-15%").to_numpy()
    short = (df["fmt"] == "7.3s").to_numpy()
    return {"P2n_near_normal": base, "P2n_code_near_normal": base & code,
            "P2n_code_7.3s_near_normal": base & code & short}


def _design(df: pd.DataFrame, rows: np.ndarray, medians: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray,
                                                                                          np.ndarray]:
    from src.data import rhythm_view

    base = np.column_stack([df["score"].to_numpy(dtype=np.float64),
                            demographic_columns(df["age"].to_numpy(), df["sex"].to_numpy())])
    raw = rhythm_view.from_cache(_RW["cache"], rows)
    rh, med = rhythm_design(raw, medians)
    return base, rh, med


def _rhythm_job(job: tuple[int, int, str]) -> dict[str, Any]:
    from src.eval.report import metric_with_ci
    from src.models.heads import RHYTHM_Z_CLIP

    k, s, run_id = job
    meta = _RW["meta"]
    cols = ["row", "fmt", "normal_ecg", "age", "sex"]
    tr = pd.read_parquet(RUNS_ROOT / run_id / f"preds_train_pool_f{k}.parquet")
    tr = tr.join(meta[cols], on="record")
    ev = pd.read_parquet(RUNS_ROOT / run_id / "preds_P2n_near_normal.parquet",
                         columns=["record", "source", "label", "score"])
    ev = ev.join(meta[cols], on="record")
    if tr["row"].isna().any() or ev["row"].isna().any():
        raise ValueError(f"{run_id}: records missing from metadata")
    if (meta.loc[tr["record"], "outer_fold"].to_numpy() == k).any():
        raise AssertionError(f"{run_id}: a training-pool record lies in reporting fold {k}")
    out: dict[str, Any] = {"run_id": run_id, "k": k, "s": s, "frames": {}}
    mtr, mev = _frame_masks(tr), _frame_masks(ev)
    for frame in RHYTHM_FRAMES:
        a, b = tr[mtr[frame]].reset_index(drop=True), ev[mev[frame]].reset_index(drop=True)
        ytr, yev = a["label"].to_numpy(np.int64), b["label"].to_numpy(np.float64)
        btr, rtr, med = _design(a, a["row"].to_numpy(np.int64), None)
        bev, rev, _ = _design(b, b["row"].to_numpy(np.int64), med)
        scores = {"score": b["score"].to_numpy(np.float64)}
        scores["base"], info_b = fit_stack(btr, ytr, bev)
        nb = btr.shape[1]
        n_r = rtr.shape[1] // 2  # descriptor columns (then the missingness flags)
        scores["plus_rhythm"], info_r = fit_stack(np.hstack([btr, rtr]), ytr, np.hstack([bev, rev]),
                                                  clip_cols=range(nb, nb + n_r), clip=RHYTHM_Z_CLIP)
        fr: dict[str, Any] = {"n_train": int(len(ytr)), "n_train_pos": int(ytr.sum()), "n_pos": int(yev.sum()),
                              "n_total": int(len(yev)), "fit": {"base": info_b, "plus_rhythm": info_r},
                              "missing_share_eval": float(np.isnan(rhythm_view_raw(b)).any(axis=1).mean()),
                              "arms": {}}
        for arm in RHYTHM_ARMS:
            iv, note = metric_with_ci("auroc", yev, scores[arm], n_bootstrap=N_BOOTSTRAP, seed=0, n_jobs=1)
            fr["arms"][arm] = {"value": iv.value, "ci_low": iv.ci_low, "ci_high": iv.ci_high, "note": note}
        out["frames"][frame] = fr
    return out


def rhythm_view_raw(df: pd.DataFrame) -> np.ndarray:
    from src.data import rhythm_view

    return rhythm_view.from_cache(_RW["cache"], df["row"].to_numpy(np.int64))


def _rhythm_params() -> dict[str, Any]:
    from src.models.heads import RHYTHM_VIEW_NAMES, RHYTHM_Z_CLIP

    return {"task": TASK, "family": "in_CinC", "runs": FAMILIES["in_CinC"][0], "folds": FOLDS, "seeds": SEEDS,
            "frames": {"P2n_near_normal": "registered P2n frame (all negatives + normal_ecg positives)",
                       "P2n_code_near_normal": "CODE-15% records of that frame",
                       "P2n_code_7.3s_near_normal": "CODE-15% 7.3 s records of that frame"},
            "training": "the same frame definition on preds_train_pool_f<k>.parquet (in-sample head scores)",
            "base": ["logit", "age clipped to AGE_CLIP", "sex +1/-1"], "rhythm": list(RHYTHM_VIEW_NAMES),
            "rhythm_missing": "training-frame median + one indicator per descriptor", "rhythm_z_clip": RHYTHM_Z_CLIP,
            "model": "StandardScaler + sklearn LogisticRegression defaults (L2, C=1, lbfgs)",
            "max_iter": LR_MAX_ITER, "arms": RHYTHM_ARMS, "metric": "auroc", "n_bootstrap": N_BOOTSTRAP,
            "bootstrap": "label-stratified over records, seed 0 (arms paired)",
            "difference": "plus_rhythm - base, fold-clustered (mean over head seeds per fold, t over 5 folds)"}


def stage_rhythm(workers: int, dry_run: bool) -> dict[str, Any]:
    ids = run_ids("in_CinC")
    jobs = [(k, s, rid) for (k, s), rid in ids.items()]
    t0 = time.time()
    res = {}
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_rhythm_init,
                                     initargs=(str(METADATA),)) as pool:
        for r in pool.imap_unordered(_rhythm_job, jobs, chunksize=1):
            res[(r["k"], r["s"])] = r
            print(f"[rhythm] {r['run_id']}: " + "; ".join(
                f"{fr} " + "/".join(f"{d['arms'][a]['value']:.3f}" for a in RHYTHM_ARMS)
                for fr, d in r["frames"].items()) + f"  ({time.time() - t0:.0f}s)", flush=True)
    an = _analysis("rhythm_stack", _rhythm_params(), dry_run=dry_run)
    what = {"score": "the run's raw logit", "base": "logistic stack of [logit, age, sex]",
            "plus_rhythm": "logistic stack of [logit, age, sex] + 10 rhythm-view descriptors (+ missingness flags)"}
    for (k, s), r in sorted(res.items()):
        for frame in RHYTHM_FRAMES:
            fr = r["frames"][frame]
            for arm in RHYTHM_ARMS:
                a = fr["arms"][arm]
                notes = (f"run {r['run_id']}; family in_CinC; frame {frame}; arm {arm} = {what[arm]}"
                         + ("" if arm == "score" else
                            f", fitted on the training pool's same frame (n={fr['n_train']}, {fr['n_train_pos']} pos; "
                            "in-sample head scores)")
                         + f"; stat=auroc via src.eval.metrics; ci={N_BOOTSTRAP}x label-stratified bootstrap over "
                           f"records, seed 0 (arms paired); {R5_CONFOUND}")
                if a["note"]:
                    notes += "; " + a["note"]
                an.scalar(f"rhythm.{frame}.{arm}", "auroc", a["value"], ci=(a["ci_low"], a["ci_high"]),
                          n_pos=fr["n_pos"], n_total=fr["n_total"], notes=notes, model="anchor_good_disco",
                          split=f"outer_fold_{k}", seed=s)
    an.write_json(OUT_REPO / "rhythm_stack.json")
    an.report()
    detail = {f"{k}_{s}": r for (k, s), r in sorted(res.items())}
    (OUT_REPO / "rhythm_stack_fits.json").write_text(json.dumps(detail, indent=1, default=float) + "\n")
    return {"seconds": time.time() - t0}


# ===========================================================================
# Stage band: (2) raw-signal band fractions in CODE-15%
# ===========================================================================


def band_sample(meta: pd.DataFrame) -> pd.DataFrame:
    """The pre-specified sample of module docstring (2): every positive, ``min(R n_pos, n_neg)`` negatives per
    (format, outer fold), seeded."""
    parts = []
    for fi, (fmt, (fs, n_samp, ratio)) in enumerate(BAND_FORMATS.items()):
        d = meta[(meta["source"] == "CODE-15%") & (meta["fs"] == fs) & (meta["n_samples"] == n_samp)
                 & meta["outer_fold"].isin(FOLDS) & meta["label"].notna()]
        for k in FOLDS:
            dk = d[d["outer_fold"] == k]
            pos = dk[dk["label"] == 1]
            neg = dk[dk["label"] == 0]
            n_neg = min(ratio * len(pos), len(neg))
            rng = np.random.default_rng([BAND_SEED, k, fi])
            pick = np.sort(rng.choice(len(neg), size=n_neg, replace=False))
            parts.append(pos.assign(band_fmt=fmt))
            parts.append(neg.iloc[pick].assign(band_fmt=fmt))
    out = pd.concat(parts).sort_values("row").reset_index(drop=True)
    return out[["row", "record", "patient_key", "source", "label", "normal_ecg", "outer_fold", "fs", "n_samples",
                "band_fmt", "age"]]


def _band_job(item: tuple[int, str]) -> tuple[int, Optional[dict]]:
    import wfdb

    i, record = item
    try:
        x, fields = wfdb.rdsamp(str(WFDB_ROOT / record))
        return i, band_fractions(x, float(fields["fs"]))
    except Exception:  # noqa: BLE001 - an unreadable record is counted, not imputed
        return i, None


def _band_boot_job(job: tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray]) -> tuple[str, str, str, dict]:
    _env()
    from src.compass.label_bias import cluster_bootstrap, percentile_interval

    fmt, subset, frame, y, X, groups = job
    scores = {f: X[:, i] for i, f in enumerate(BAND_FEATURES)}
    point, reps = cluster_bootstrap({"auroc": M.auroc}, y, scores, groups, n_bootstrap=N_BOOTSTRAP, seed=0)
    out = {}
    for f in BAND_FEATURES:
        v = point[(f, "auroc")]
        lo, hi, note = percentile_interval(reps[(f, "auroc")], v)
        out[f] = {"value": v, "ci_low": lo, "ci_high": hi, "note": note, "n_pos": int(y.sum()), "n_total": int(len(y)),
                  "n_patients": int(len(np.unique(groups)))}
    return fmt, subset, frame, out


def _band_params() -> dict[str, Any]:
    return {"task": TASK, "population": "CODE-15% records of reporting folds 0-4 with an any_positive label",
            "formats": {k: {"fs": v[0], "n_samples": v[1], "negatives_per_positive": v[2]}
                        for k, v in BAND_FORMATS.items()},
            "sampling": f"every positive; min(R * n_pos, n_neg) negatives per (format, outer fold), "
                        f"default_rng([{BAND_SEED}, k, format index]) without replacement",
            "window_s": DS.RAW_WINDOW_S, "welch_segment_s": DS.WELCH_SEGMENT_S, "welch_overlap_s": DS.WELCH_OVERLAP_S,
            "total_band": DS.TOTAL_BAND, "features": BAND_FEATURES,
            "harmonic_free": "+/- 2 Hz around 50, 60, 100 (120, 150, 180, 200) Hz removed (dataset_shift._harmonic_free)",
            "line120_db": LINE120_DB, "subsets": BAND_SUBSETS, "frames": BAND_FRAMES,
            "metric": "auroc", "n_bootstrap": N_BOOTSTRAP,
            "bootstrap": "label-stratified patient-cluster (src.compass.label_bias.cluster_bootstrap), seed 0"}


def stage_band(workers: int, dry_run: bool) -> dict[str, Any]:
    from scripts.experiments import dataset_shift as DSX

    if DSX.LINE120_DB != LINE120_DB:
        raise ValueError(f"LINE120_DB drifted: dataset_shift has {DSX.LINE120_DB}, this file {LINE120_DB}")
    meta = load_meta()
    sample = band_sample(meta)
    out_path = SCRATCH / "band_fractions.parquet"
    if out_path.exists():
        prev = pd.read_parquet(out_path)
        if len(prev) == len(sample) and np.array_equal(prev["record"].to_numpy(), sample["record"].to_numpy()):
            feats = prev
            print(f"[band] reusing {out_path}", flush=True)
        else:
            feats = None
    else:
        feats = None
    t0 = time.time()
    if feats is None:
        items = list(zip(range(len(sample)), sample["record"].astype(str)))
        res: list[Optional[dict]] = [None] * len(sample)
        print(f"[band] reading {len(items)} raw records on {workers} workers", flush=True)
        with mp.get_context("fork").Pool(workers, initializer=_env) as pool:
            for j, (i, f) in enumerate(pool.imap_unordered(_band_job, items, chunksize=32)):
                res[i] = f
                if (j + 1) % 10000 == 0:
                    print(f"[band] {j + 1}/{len(items)} in {time.time() - t0:.0f}s", flush=True)
        ok = np.array([r is not None for r in res])
        cols = [*BAND_FEATURES, "n_live", *[f"pl{int(f0)}_ratio_db" for f0 in DS.LINES]]
        body = pd.DataFrame([r if r is not None else {c: np.nan for c in cols} for r in res])
        feats = pd.concat([sample.reset_index(drop=True), body], axis=1)
        feats["readable"] = ok
        SCRATCH.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(out_path, index=False)
        print(f"[band] read {int(ok.sum())}/{len(ok)} in {time.time() - t0:.0f}s", flush=True)
    feats["line120"] = feats["pl120_ratio_db"] >= LINE120_DB
    # cross-check the 120 Hz flag against the S9.shift line scan (10.2 s records)
    check: dict[str, Any] = {}
    if LINE_SCAN_10S.exists():
        scan = pd.read_parquet(LINE_SCAN_10S, columns=["record", "pl120_ratio_db"]).set_index("record")["pl120_ratio_db"]
        long_ = feats[(feats["band_fmt"] == "10.2s") & feats["readable"]]
        ref = scan.reindex(long_["record"]).to_numpy()
        both = np.isfinite(ref) & np.isfinite(long_["pl120_ratio_db"].to_numpy())
        check = {"n_compared": int(both.sum()),
                 "max_abs_diff_db": float(np.max(np.abs(ref[both] - long_["pl120_ratio_db"].to_numpy()[both])))
                 if both.any() else None,
                 "flag_agreement": float(np.mean((ref[both] >= LINE120_DB) == long_["line120"].to_numpy()[both]))
                 if both.any() else None}
        print(f"[band] 120 Hz line cross-check vs line_scan_10s: {check}", flush=True)
    good = feats[feats["readable"] & feats[list(BAND_FEATURES)].notna().all(axis=1)].reset_index(drop=True)
    jobs = []
    for fmt in BAND_FORMATS:
        for subset in BAND_SUBSETS:
            for frame in BAND_FRAMES:
                m = good["band_fmt"] == fmt
                if subset == "noline":
                    m &= ~good["line120"]
                if frame == "normal_ecg":
                    m &= good["normal_ecg"] == 1
                d = good[m]
                jobs.append((fmt, subset, frame, d["label"].to_numpy(np.float64),
                             d[list(BAND_FEATURES)].to_numpy(np.float64), d["patient_key"].astype(str).to_numpy()))
    boot = {}
    with mp.get_context("fork").Pool(min(workers, len(jobs)), initializer=_env) as pool:
        for fmt, subset, frame, out in pool.imap_unordered(_band_boot_job, jobs):
            boot[(fmt, subset, frame)] = out
    an = _analysis("band_fraction", _band_params(), dry_run=dry_run)
    for fmt in BAND_FORMATS:
        sub = feats[feats["band_fmt"] == fmt]
        an.describe(f"band.records_sampled.{fmt}", "count", sub["record"],
                    notes="records in the pre-specified sample (every positive + seeded negatives per outer fold)")
        an.describe(f"band.positives_sampled.{fmt}", "count", sub["label"] == 1)
        an.describe(f"band.unreadable.{fmt}", "count", ~sub["readable"],
                    notes="records the WFDB reader or the PSD rejected (excluded)")
        g = good[good["band_fmt"] == fmt]
        an.describe(f"band.line120.{fmt}", "count", g["line120"],
                    notes=f"records with a >= {LINE120_DB:g} dB 120 Hz line (removed in subset noline)")
        for lab, tag in ((1, "pos"), (0, "neg")):
            gg = g[g["label"] == lab]
            an.describe(f"band.share_40_100.{fmt}.all.{tag}_median", "median", gg["share_40_100"],
                        groups=gg["patient_key"], notes="share of 0.5-100 Hz power in 40-100 Hz, raw signal, first 7 s")
        for subset in BAND_SUBSETS:
            for frame in BAND_FRAMES:
                for f in BAND_FEATURES:
                    r = boot[(fmt, subset, frame)][f]
                    notes = (f"CODE-15% {fmt} records (reporting folds 0-4); subset {subset}"
                             + (" (strong 120 Hz line records removed from both classes)" if subset == "noline" else "")
                             + f"; frame {frame}"
                             + (" (normal_ecg == 1 in both classes)" if frame == "normal_ecg" else
                                " (every positive vs sampled negatives)")
                             + f"; score = raw-signal {f} (higher = positive); stat=auroc via src.eval.metrics; "
                               f"ci={N_BOOTSTRAP}x label-stratified patient-cluster bootstrap (n_patients="
                               f"{r['n_patients']}), seed 0")
                    if r["note"]:
                        notes += "; " + r["note"]
                    an.scalar(f"band.{f}.{fmt}.{subset}.{frame}", "auroc", r["value"], ci=(r["ci_low"], r["ci_high"]),
                              n_pos=r["n_pos"], n_total=r["n_total"], notes=notes)
    an.write_json(OUT_REPO / "band_fraction.json")
    an.report()
    (OUT_REPO / "band_fraction_line_check.json").write_text(json.dumps(check, indent=1) + "\n")
    return {"seconds": time.time() - t0, "line_check": check}


# ===========================================================================
# Stage summary: registry-backed tables
# ===========================================================================


def posthoc_pooled_formats() -> Optional[dict[str, Any]]:
    """POST HOC, NOT REGISTERED (added after the registered band results were seen): does pooling the two
    CODE-15% formats recreate R4's AUROC? The sampled 7.3s negatives are thinned (``default_rng(1)``) so the
    negatives' format mix equals the corpus' (reporting folds 0-4); every positive is kept. Exploratory
    context for the summary only; never a paper number."""
    p = SCRATCH / "band_fractions.parquet"
    if not p.exists():
        return None
    f = pd.read_parquet(p)
    f = f[f["readable"]].reset_index(drop=True)
    meta = pd.read_parquet(METADATA, columns=["source", "fs", "n_samples", "outer_fold", "label_any_positive"])
    code = meta[(meta["source"] == "CODE-15%") & meta["outer_fold"].isin(FOLDS) & meta["label_any_positive"].notna()]
    n_neg = {fmt: int(((code["fs"] == fs) & (code["n_samples"] == n) & (code["label_any_positive"] == 0)).sum())
             for fmt, (fs, n, _r) in BAND_FORMATS.items()}
    neg10, neg7 = (f[(f["label"] == 0) & (f["band_fmt"] == fmt)] for fmt in ("10.2s", "7.3s"))
    keep = int(round(len(neg10) * n_neg["7.3s"] / n_neg["10.2s"]))
    rng = np.random.default_rng(1)
    pooled = pd.concat([f[f["label"] == 1], neg10, neg7.iloc[np.sort(rng.choice(len(neg7), keep, replace=False))]])
    y = pooled["label"].to_numpy(np.float64)
    ne = (pooled["normal_ecg"] == 1).to_numpy()
    return {"note": "post hoc, not registered", "negatives_7.3s_kept": keep, "corpus_negatives": n_neg,
            "auroc": {feat: {"all_pos": M.auroc(y, pooled[feat].to_numpy(np.float64)),
                             "normal_ecg": M.auroc(y[ne], pooled[feat].to_numpy(np.float64)[ne])}
                      for feat in BAND_FEATURES},
            "format_alone_auroc": M.auroc(y, (pooled["band_fmt"] == "7.3s").to_numpy(np.float64))}


def _rows(name: str) -> list[dict]:
    from scripts.experiments.register_analysis import read_rows

    return [r for r in read_rows(stream=STREAM) if r["run_id"] == f"analysis_{STREAM}_{name}"]


def _fmt(v: Optional[float], nd: int = 3) -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def stage_summary() -> dict[str, Any]:
    out: dict[str, Any] = {"note": "computed from the registered rows of stream S9.residual (newest config); "
                                   "fold-clustered = mean over head seeds per fold, t interval over 5 folds "
                                   "(scripts/experiments/s4c_readout.py clustered)"}
    L: list[str] = ["# S9.residual summary (registry-backed)", "",
                    "Generated by `scripts/experiments/s9_residual.py --stage summary` from `results/registry.jsonl`.", ""]
    # (1)
    rows = _rows("single_lead")
    if rows:
        tab: dict[tuple[str, str, str], dict[tuple[int, int], float]] = {}
        cnt: dict[tuple[str, str, str], int] = {}
        enc2fam = {encoder_of(f, k): f for f in FAMILIES for k in FOLDS}
        for r in rows:
            es = r["eval_set"].split(":", 1)[1]
            if r["metric"] == "tpr_at_5":
                _, frame, key = es.split(".", 2)
                fam = enc2fam[r["model"]]
                k = int(r["split"].rsplit("_", 1)[1])
                tab.setdefault((fam, frame, key), {})[(k, int(r["seed"]))] = float(r["value"])
            elif r["metric"] == "count":
                _, frame, key, _x = es.split(".", 3)
                cnt[(r["model"].replace("family_", ""), frame, key)] = int(r["value"])
        out["single_lead"] = {}
        L += ["## (1) Single leads: TPR@5% on the normal-ECG frames", "",
              "Mean over 15 runs (5 reporting folds x 3 head seeds); `above` = folds (of 5) where the lead's "
              "seed-mean is above the 12-lead mean's; `d` = fold-clustered paired difference lead - mean12 "
              "[95% t interval].", ""]
        for fam in FAMILIES:
            for frame in LEAD_FRAMES:
                m12 = tab.get((fam, frame, MEAN_KEY))
                if not m12 or len(m12) != 15:
                    continue
                blk = {"mean12": float(np.mean(list(m12.values()))), "mean12_per_fold": seed_means(m12), "leads": {}}
                L += [f"### {fam}, {frame}: mean12 = {blk['mean12']:.3f}", "",
                      "| lead | mean TPR@5% | above (of 5) | d (lead - mean12) | 95% CI |", "|---|---|---|---|---|"]
                for key in LEAD_NAMES:
                    v = tab.get((fam, frame, key), {})
                    if len(v) != 15:
                        continue
                    c = fold_clustered(v, m12)
                    blk["leads"][key] = {"mean": float(np.mean(list(v.values()))), "per_fold": seed_means(v),
                                         "folds_above_mean12": cnt.get((fam, frame, key)), "paired": c}
                    ci = c.get("ci95") if c else None
                    L.append(f"| {key} | {blk['leads'][key]['mean']:.3f} | {cnt.get((fam, frame, key))} | "
                             f"{_fmt(c['mean'] if c else None, 3)} | "
                             f"{'[' + _fmt(ci[0]) + ', ' + _fmt(ci[1]) + ']' if ci else '-'} |")
                L.append("")
                out["single_lead"][f"{fam}.{frame}"] = blk
    # (2)
    rows = _rows("band_fraction")
    if rows:
        out["band_fraction"] = {}
        L += ["## (2) Raw-signal band fractions, CODE-15% (AUROC, positives vs negatives)", "",
              "| feature | format | subset | frame | AUROC | 95% CI (patient cluster) | n_pos / n |",
              "|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: r["eval_set"]):
            es = r["eval_set"].split(":", 1)[1]
            out["band_fraction"][es + "/" + r["metric"]] = {k: r.get(k) for k in ("value", "ci_low", "ci_high",
                                                                                    "n_pos", "n_total")}
            if r["metric"] != "auroc":
                continue
            parts = es.split(".")
            feature, fmt = parts[1], f"{parts[2]}.{parts[3]}" if parts[2] in ("10", "7") else parts[2]
            rest = parts[4:] if parts[2] in ("10", "7") else parts[3:]
            L.append(f"| {feature} | {fmt} | {rest[0]} | {rest[1]} | {r['value']:.3f} | "
                     f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}] | {r.get('n_pos')} / {r.get('n_total')} |")
        L.append("")
        med = {es: v for es, v in out["band_fraction"].items() if es.endswith("median/median")}
        for es, v in sorted(med.items()):
            L.append(f"- {es.split('/')[0]}: {v['value']:.5f} [{_fmt(v['ci_low'], 5)}, {_fmt(v['ci_high'], 5)}]")
        L.append("")
        ph = posthoc_pooled_formats()
        if ph:
            out["band_fraction_posthoc_unregistered"] = ph
            L += ["**Post hoc, not registered (never cite):** the two formats pooled, with the sampled 7.3s negatives "
                  "thinned to the corpus' negative format mix (seed 1): AUROC " + ", ".join(
                      f"{f} {v['all_pos']:.3f} (normal_ecg {v['normal_ecg']:.3f})" for f, v in ph["auroc"].items())
                  + f"; recording format alone (7.3s = 1) {ph['format_alone_auroc']:.3f}. R4's ~0.68 is recovered "
                    "only across formats.", ""]
    # (3)
    rows = _rows("rhythm_stack")
    if rows:
        tab3: dict[tuple[str, str], dict[tuple[int, int], float]] = {}
        for r in rows:
            es = r["eval_set"].split(":", 1)[1]
            head, arm = es.rsplit(".", 1)
            frame = head.split(".", 1)[1]
            k = int(r["split"].rsplit("_", 1)[1])
            tab3.setdefault((frame, arm), {})[(k, int(r["seed"]))] = float(r["value"])
        out["rhythm_stack"] = {}
        L += ["## (3) Rhythm descriptors stacked on the CinC encoder's score (AUROC)", "",
              "| frame | score | base (score+age+sex) | plus_rhythm | gain plus_rhythm - base [95% t] | folds > 0 |"
              " base - score [95% t] |", "|---|---|---|---|---|---|---|"]
        for frame in RHYTHM_FRAMES:
            arms = {a: tab3.get((frame, a), {}) for a in RHYTHM_ARMS}
            if any(len(v) != 15 for v in arms.values()):
                continue
            g = fold_clustered(arms["plus_rhythm"], arms["base"])
            g0 = fold_clustered(arms["base"], arms["score"])
            out["rhythm_stack"][frame] = {"means": {a: float(np.mean(list(v.values()))) for a, v in arms.items()},
                                          "per_fold": {a: seed_means(v) for a, v in arms.items()},
                                          "gain_plus_rhythm_minus_base": g, "gain_base_minus_score": g0}
            mm = out["rhythm_stack"][frame]["means"]
            L.append(f"| {frame} | {mm['score']:.3f} | {mm['base']:.3f} | {mm['plus_rhythm']:.3f} | "
                     f"{g['mean']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | {g['n_positive_folds']}/5 | "
                     f"{g0['mean']:+.3f} [{g0['ci95'][0]:+.3f}, {g0['ci95'][1]:+.3f}] |")
        L += ["", f"Caveat: {R5_CONFOUND}.", ""]
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    (OUT_REPO / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (OUT_REPO / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out


# ===========================================================================
# CLI
# ===========================================================================

STAGES = ("logits", "leads", "rhythm", "band", "summary")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    ap.add_argument("--workers", type=int, default=24, help="process count (<= 24)")
    ap.add_argument("--dry-run", action="store_true", help="compute, register nothing")
    a = ap.parse_args(argv)
    workers = max(1, min(int(a.workers), 24))
    os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{os.environ.get('USER', 'user')}")
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    stages = STAGES if a.stage == "all" else (a.stage,)
    for st in stages:
        t0 = time.time()
        if st == "logits":
            stage_logits(min(workers, 6))
        elif st == "leads":
            stage_leads(workers, a.dry_run)
        elif st == "rhythm":
            stage_rhythm(workers, a.dry_run)
        elif st == "band":
            stage_band(workers, a.dry_run)
        elif st == "summary":
            stage_summary()
        print(f"[s9_residual] stage {st} done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
