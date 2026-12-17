"""S9.shift -- dataset differences, distribution shift and acquisition fingerprints.

What this module measures
-------------------------
The three training corpora differ in more than their labels (project rules
constraint 3): CODE-15% and SaMi-Trop are Brazilian tele-ECGs released at
400 Hz in two record formats (2,934 or 4,096 samples, "7.3 s" and "10.2 s"),
PTB-XL is a German hospital corpus released at 500 Hz, 10 s. SaMi-Trop is the
entire serologically confirmed positive class and PTB-XL the entire
geography-assumed negative class, so anything that tells the corpora apart is
a candidate shortcut. This module quantifies those differences at four levels:

1. **Cohort profiles** (:func:`profile_stats`): records, patients, age, sex,
   record format, label prevalence, conduction-label composition, prevalence by
   age band and sex -- every statistic a :class:`Stat` that the driver hands to
   ``scripts.experiments.register_analysis.Analysis.describe``.
2. **Signal fingerprints** of single records (:func:`raw_features`,
   :func:`preprocessed_features`): amplitude, baseline wander, band-power
   shares, powerline lines at 50 and 60 Hz and their second harmonics, a
   broadband high-frequency ratio, spectral centroid, heart rate and RR
   variability -- once on the raw WFDB signal at its native rate (a common
   7.0 s window, so record length cannot leak) and
   once on the signal the models actually read (the anchor_v1 cache: 250 Hz,
   0.5 Hz high-pass, 5-tap moving average run forwards and backwards, per-lead
   z-score, head crop / symmetric zero pad to 9 s; D-035 addendum).
3. **Shift tests**: classifier two-sample tests (:func:`c2st_scores`, a
   standardised logistic regression with its penalty chosen by inner
   cross-validation, evaluated out of fold on patient-disjoint folds; the AUROC
   of the out-of-fold scores is computed by ``src.eval.metrics`` in the
   driver), on the contrasts in :data:`TASKS`; energy distance and RBF-MMD with
   permutation p-values (:func:`energy_distance`, :func:`mmd_rbf`,
   :func:`permutation_test`) -- exploratory, because neither is a metric of
   ``src.eval.metrics``.
4. **Label-informativeness of acquisition variables** (:func:`cell_prevalence_score`):
   the prevalence of a record's acquisition cell (sampling rate, record format,
   source), estimated on the other outer folds, used as a score for the label.

Conventions
-----------
* ``label`` is the primary any-positive label (D-025), ``label_any_positive``.
* ``fmt`` is the record format from (fs, n_samples): ``7.3s`` (400 Hz, 2,934
  samples), ``10.2s`` (400 Hz, 4,096), ``10s`` (500 Hz, 5,000), else ``other``
  (CODE-15% and SaMi-Trop records whose zero-trim shortened them).
* A *cell* is ``<source>|<fmt>`` plus ``|pos``/``|neg`` for CODE-15%
  (:func:`cell_of`). Signal statistics are reported per cell, never pooled
  over formats, because the format is itself label-informative (D-035).
* Nothing here reads a model's predictions or fits on a Chagas label except
  the label-reference contrasts of :data:`TASKS`, which exist to put the
  source contrasts on the same scale as the signal of interest.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import signal as sps

SOURCES = ("CODE-15%", "SaMi-Trop", "PTB-XL")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
CONDUCTION = ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF")
#: (fs, n_samples) -> record format; everything else is ``other``.
FORMATS = {(400, 2934): "7.3s", (400, 4096): "10.2s", (500, 5000): "10s"}
FORMAT_ORDER = ("7.3s", "10.2s", "10s", "other")
LONG_SECONDS = 8.0  # src/compass/duration.py LONG_SECONDS; the duration-aware threshold
AGE_BANDS = ("<40", "40-60", ">60")
SEXES = ("Female", "Male")

#: Common analysis window of the raw-signal features (s): shorter than every
#: canonical format, so the window never reveals the record length.
RAW_WINDOW_S = 7.0
#: Welch segment and overlap (s): 0.25 Hz bins at every sampling rate.
WELCH_SEGMENT_S = 4.0
WELCH_OVERLAP_S = 3.0
#: Total-power band of the band shares (Hz).
TOTAL_BAND = (0.5, 100.0)
BANDS = {"0.5_5": (0.5, 5.0), "5_16": (5.0, 16.0), "16_40": (16.0, 40.0), "40_100": (40.0, 100.0)}
#: The anchor_v1 preprocessing (src/data/signals.py ANCHOR_PREPROC).
PRE_FS = 250
PRE_LEN = 2250

#: The signal-subset cells, in display order (source, fmt, label or None).
CELLS = (
    ("CODE-15%", "7.3s", 0),
    ("CODE-15%", "10.2s", 0),
    ("CODE-15%", "7.3s", 1),
    ("CODE-15%", "10.2s", 1),
    ("SaMi-Trop", "7.3s", 1),
    ("SaMi-Trop", "10.2s", 1),
    ("PTB-XL", "10s", 0),
)


# ---------------------------------------------------------------------------
# Metadata annotation
# ---------------------------------------------------------------------------


def recording_format(fs, n_samples) -> np.ndarray:
    """Record format per row: ``7.3s``, ``10.2s``, ``10s`` or ``other`` (see :data:`FORMATS`)."""
    fs = np.asarray(fs, dtype=np.int64)
    n = np.asarray(n_samples, dtype=np.int64)
    out = np.full(fs.shape, "other", dtype=object)
    for (f, k), name in FORMATS.items():
        out[(fs == f) & (n == k)] = name
    return out


def cell_of(source: str, fmt: str, label) -> str:
    """Cell name ``<source>|<fmt>`` (+ ``|pos``/``|neg`` for CODE-15%, the one mixed-label source)."""
    if source == "CODE-15%":
        return f"{source}|{fmt}|{'pos' if int(label) == 1 else 'neg'}"
    return f"{source}|{fmt}"


def annotate(meta: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``meta`` with ``row`` (metadata row = cache row), ``label``, ``fmt``, ``long`` and ``cell``."""
    df = meta.copy()
    df["row"] = np.arange(len(df), dtype=np.int64)
    df["label"] = df["label_any_positive"].astype("float64")
    df["fmt"] = recording_format(df["fs"], df["n_samples"])
    df["long"] = df["duration_s"].to_numpy(dtype=np.float64) >= LONG_SECONDS
    lab = df["label"].fillna(-1).astype(int).to_numpy()
    df["cell"] = [cell_of(s, f, y) for s, f, y in zip(df["source"].to_numpy(), df["fmt"].to_numpy(), lab)]
    return df


def label_token(label: Optional[int]) -> str:
    return "all" if label is None else ("pos" if int(label) == 1 else "neg")


def cell_key(source: str, fmt: str, label: Optional[int]) -> str:
    """Registry-key spelling of a cell: ``CODE-15%.7.3s.neg``, ``SaMi-Trop.10.2s``, ``PTB-XL.10s``."""
    if source == "CODE-15%":
        return f"{source}.{fmt}.{label_token(label)}"
    return f"{source}.{fmt}"


# ---------------------------------------------------------------------------
# Cohort profiles: a list of statistics for Analysis.describe
# ---------------------------------------------------------------------------


@dataclass
class Stat:
    """One descriptive statistic to register: ``Analysis.describe(key, metric, values, groups=groups, notes=notes)``."""

    key: str
    metric: str
    values: Any
    groups: Any = None
    notes: Optional[str] = None


def _subsets(df: pd.DataFrame) -> Iterable[tuple[str, str, pd.DataFrame]]:
    """(cohort token, label token, rows): each source and the pool, split by label where both exist."""
    for cohort in SOURCES + ("all",):
        d = df if cohort == "all" else df[df["source"] == cohort]
        if d.empty:
            continue
        yield cohort, "all", d
        labels = set(d["label"].dropna().astype(int).unique())
        if labels == {0, 1}:
            for lab in (0, 1):
                yield cohort, label_token(lab), d[d["label"] == lab]


def profile_stats(df: pd.DataFrame, *, quantiles: Sequence[float] = (0.25, 0.75)) -> list[Stat]:
    """Cohort-profile statistics of an :func:`annotate`-d metadata frame.

    Record-level statistics carry ``groups = patient_key`` (cluster bootstrap:
    CODE-15% patients have several exams). Keys: ``profile.<quantity>.<cohort>.<label>``
    with cohort in SOURCES + ``all`` and label ``all``/``neg``/``pos``.
    """
    from src.eval.metrics import quantile_metric_name  # local: keeps this module importable without the repo root

    out: list[Stat] = []
    rec_note = "record level; cluster bootstrap over patients"
    for cohort, lab, d in _subsets(df):
        tag = f"{cohort}.{lab}"
        g = d["patient_key"]
        out.append(Stat(f"profile.records.{tag}", "count", d["record"]))
        patients = pd.Series(pd.unique(d["patient_key"]))
        out.append(Stat(f"profile.patients.{tag}", "count", patients))
        per_patient = d.groupby("patient_key", sort=False).size()
        for metric in ("mean", "median", quantile_metric_name(0.99)):
            out.append(Stat(f"profile.records_per_patient.{tag}", metric, per_patient,
                            notes="one value per patient (its number of records); bootstrap over patients"))
        out.append(Stat(f"profile.multi_record_patients.{tag}", "share", per_patient > 1,
                        notes="share of patients with more than one record; bootstrap over patients"))
        for metric in ("mean", "sd", "median") + tuple(quantile_metric_name(q) for q in quantiles):
            out.append(Stat(f"profile.age.{tag}", metric, d["age"], groups=g,
                            notes=rec_note + "; PTB-XL encodes ages > 89 as 300 (as released)"))
        out.append(Stat(f"profile.age_over_89.{tag}", "share", d["age"] > 89, groups=g, notes=rec_note))
        clipped = d["age"].clip(upper=90.0)
        for metric in ("mean", "sd"):
            out.append(Stat(f"profile.age_clip90.{tag}", metric, clipped, groups=g,
                            notes=rec_note + "; age clipped at 90 (PTB-XL's 300 code -> 90), as the head's input"))
        out.append(Stat(f"profile.female.{tag}", "share", d["sex"] == "Female", groups=g, notes=rec_note))
        if lab == "all":
            out.append(Stat(f"profile.prevalence.{cohort}", "share", d["label"] == 1, groups=g,
                            notes=rec_note + "; any-positive label (D-025)"))
            out.append(Stat(f"profile.prevalence_exam.{cohort}", "share", d["chagas_raw"] == 1, groups=g,
                            notes=rec_note + "; exam-level self-reported/serology label as released"))
        for fmt in FORMAT_ORDER:
            out.append(Stat(f"profile.format_{fmt}.{tag}", "share", d["fmt"] == fmt, groups=g, notes=rec_note))
        out.append(Stat(f"profile.long.{tag}", "share", d["long"], groups=g,
                        notes=rec_note + f"; duration >= {LONG_SECONDS:g} s"))
        out.append(Stat(f"profile.fs500.{tag}", "share", d["fs"] == 500, groups=g, notes=rec_note))
        for col in CONDUCTION + ("normal_ecg", "near_normal_six"):
            vals = d[col]
            if vals.notna().sum() == 0:
                continue
            out.append(Stat(f"profile.{col}.{tag}", "share", vals, groups=g,
                            notes=rec_note + f"; {col} as recorded in metadata.parquet (NaN dropped)"))
    # prevalence by age band, sex and format inside CODE-15% (the one mixed-label source)
    code = df[df["source"] == "CODE-15%"]
    if not code.empty:
        g = code["patient_key"]
        for band in AGE_BANDS:
            m = code["age_band"] == band
            out.append(Stat(f"profile.prevalence_by_age.CODE-15%.{band}", "share", (code["label"] == 1)[m],
                            groups=g[m], notes="CODE-15% records in the age band; cluster bootstrap over patients"))
            for sex in SEXES:
                ms = m & (code["sex"] == sex)
                out.append(Stat(f"profile.prevalence_by_age_sex.CODE-15%.{band}.{sex}", "share",
                                (code["label"] == 1)[ms], groups=g[ms],
                                notes="CODE-15% records in the age band and sex; cluster bootstrap over patients"))
        for sex in SEXES:
            ms = code["sex"] == sex
            out.append(Stat(f"profile.prevalence_by_sex.CODE-15%.{sex}", "share", (code["label"] == 1)[ms],
                            groups=g[ms], notes="CODE-15% records of that sex; cluster bootstrap over patients"))
    return out


# ---------------------------------------------------------------------------
# Label-informativeness of acquisition variables (constraint 3)
# ---------------------------------------------------------------------------


def acquisition_cells(df: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Records, positives and prevalence per acquisition cell ``by`` (e.g. ``["fs"]``, ``["source", "fmt"]``)."""
    t = df.groupby(list(by), dropna=False)["label"].agg(n="size", positives="sum")
    t["prevalence"] = t["positives"] / t["n"]
    return t.reset_index()


def cell_prevalence_score(df: pd.DataFrame, by: Sequence[str], fold_col: str = "outer_fold",
                          prior_weight: float = 1.0) -> np.ndarray:
    """Cross-fitted acquisition-only score: the label prevalence of each record's cell ``by``,
    estimated on the records of the *other* folds (``fold_col``).

    A cell absent from the other folds falls back to their overall prevalence
    (``prior_weight`` pseudo-records shrink every cell towards it). The score
    knows only the acquisition variables, so its AUROC for the label is how
    label-informative they are on held-out records.
    """
    y = df["label"].to_numpy(dtype=np.float64)
    folds = df[fold_col].to_numpy()
    keys = df[list(by)].astype(str).agg("|".join, axis=1).to_numpy() if len(by) > 1 else \
        df[by[0]].astype(str).to_numpy()
    out = np.full(len(df), np.nan)
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        prior = float(np.nanmean(y[tr]))
        stats = pd.DataFrame({"key": keys[tr], "y": y[tr]}).groupby("key")["y"].agg(["sum", "size"])
        rate = (stats["sum"] + prior_weight * prior) / (stats["size"] + prior_weight)
        mapped = pd.Series(keys[te]).map(rate).to_numpy(dtype=np.float64)
        mapped[np.isnan(mapped)] = prior
        out[te] = mapped
    return out


# ---------------------------------------------------------------------------
# Signal subset
# ---------------------------------------------------------------------------


def sample_cells(df: pd.DataFrame, plan: Mapping[str, int], *, seed: int,
                 cell_col: str = "cell") -> pd.DataFrame:
    """One record per patient from each cell in ``plan`` ({cell: n}; n <= 0 or None = every patient).

    Patients are drawn without replacement, and a patient drawn for one cell
    is never drawn for another (so a patient-grouped split stays grouped across
    cells). Cells are filled in the order of ``plan``. Returns the chosen rows
    of ``df`` with a ``sample_cell`` column; deterministic for a seed.
    """
    rng = np.random.default_rng(seed)
    used: set = set()
    parts = []
    for cell, n in plan.items():
        d = df[df[cell_col] == cell]
        if d.empty:
            continue
        pats = np.array(sorted(set(d["patient_key"].unique()) - used), dtype=object)
        rng.shuffle(pats)
        if n is not None and int(n) > 0:
            pats = pats[: int(n)]
        chosen = d[d["patient_key"].isin(set(pats))]
        # one random record per patient
        order = rng.permutation(len(chosen))
        pick = chosen.iloc[order].drop_duplicates("patient_key", keep="first")
        used.update(pick["patient_key"].tolist())
        parts.append(pick.assign(sample_cell=cell))
    if not parts:
        return df.iloc[:0].assign(sample_cell=pd.Series(dtype=object))
    return pd.concat(parts).sort_values("row" if "row" in df.columns else "record").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------


def welch_psd(x: np.ndarray, fs: float, segment_s: float = WELCH_SEGMENT_S,
              overlap_s: float = WELCH_OVERLAP_S) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD per lead (Hann, mean removed): ``(f [F], P [F, L])`` in units^2/Hz."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    nper = int(round(segment_s * fs))
    nper = min(nper, x.shape[0])
    nover = min(int(round(overlap_s * fs)), nper - 1)
    f, p = sps.welch(x, fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", axis=0)
    return f, p


def band_power(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Power in ``[lo, hi)`` Hz (rectangle rule) per column of ``p``."""
    m = (f >= lo) & (f < hi)
    df_ = float(f[1] - f[0]) if f.size > 1 else 1.0
    return p[m].sum(axis=0) * df_


def line_ratio_db(f: np.ndarray, p: np.ndarray, f0: float, *, half: float = 0.5, guard: float = 1.0,
                  side: float = 6.0) -> float:
    """Peak-to-neighbourhood ratio (dB) of a spectral line at ``f0`` in a 1-D PSD.

    Peak = max PSD within ``f0 +/- half``; neighbourhood = median PSD in
    ``[f0-side, f0-guard] U [f0+guard, f0+side]``, the upper side truncated at
    the highest frequency of ``f``. Positive = interference line; negative = a
    notch filter at ``f0``. NaN if the line itself is above Nyquist.
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    if f0 + half > f[-1]:
        return float("nan")
    peak = p[(f >= f0 - half) & (f <= f0 + half)]
    nb = p[((f >= f0 - side) & (f <= f0 - guard)) | ((f >= f0 + guard) & (f <= f0 + side))]
    if peak.size == 0 or nb.size == 0:
        return float("nan")
    num, den = float(peak.max()), float(np.median(nb))
    if not (num > 0 and den > 0):
        return float("nan")
    return 10.0 * math.log10(num / den)


def share_db(numerator: float, denominator: float, floor: float = 1e-15) -> float:
    """``10 log10(numerator / denominator)``, floored at ``floor`` (NaN for a non-positive denominator)."""
    if not denominator > 0:
        return float("nan")
    return 10.0 * math.log10(max(float(numerator) / float(denominator), floor))


def spectral_centroid(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    p = np.asarray(p, dtype=np.float64).ravel()
    m = (f >= lo) & (f < hi)
    w = p[m]
    return float((f[m] * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def baseline_share(x: np.ndarray, fs: float, cutoff: float = 0.5) -> np.ndarray:
    """Per lead: variance of the < ``cutoff`` Hz component (2nd-order Butterworth, zero phase)
    over the variance of the mean-removed lead. NaN for a flat lead."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    var = x.var(axis=0)
    if x.shape[0] < 3 * int(fs / cutoff) // 4:
        return np.full(x.shape[1], np.nan)
    sos = sps.butter(2, cutoff, btype="low", fs=fs, output="sos")
    lp = sps.sosfiltfilt(sos, x, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = lp.var(axis=0) / var
    out[~(var > 0)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Heart rate (lead II)
# ---------------------------------------------------------------------------


def rr_features(lead: np.ndarray, fs: float, *, rr_range: tuple[float, float] = (0.25, 2.5)) -> dict[str, float]:
    """Heart rate and RR variability of one lead (neurokit2 ``ecg_clean`` + ``ecg_peaks``).

    RR intervals outside ``rr_range`` s are dropped; fewer than 3 kept -> NaN.
    ``hr_bpm`` = 60 / mean RR; ``sdnn_ms`` (ddof 1); ``rmssd_ms``; ``n_beats``.
    """
    nan = {"hr_bpm": float("nan"), "sdnn_ms": float("nan"), "rmssd_ms": float("nan"), "n_beats": float("nan")}
    lead = np.asarray(lead, dtype=np.float64)
    if lead.size < int(2 * fs) or not np.isfinite(lead).all() or np.std(lead) <= 0:
        return nan
    try:
        import neurokit2 as nk

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clean = nk.ecg_clean(lead, sampling_rate=int(fs))
            _, info = nk.ecg_peaks(clean, sampling_rate=int(fs))
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=np.float64)
    except Exception:  # noqa: BLE001 -- neurokit raises a zoo of errors on flat or noisy leads
        return nan
    if peaks.size < 2:
        return nan
    rr = np.diff(peaks) / float(fs)
    rr = rr[(rr >= rr_range[0]) & (rr <= rr_range[1])]
    if rr.size < 3:
        return dict(nan, n_beats=float(peaks.size))
    return {
        "hr_bpm": float(60.0 / rr.mean()),
        "sdnn_ms": float(rr.std(ddof=1) * 1000.0),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0),
        "n_beats": float(peaks.size),
    }


# ---------------------------------------------------------------------------
# Record-level fingerprints
# ---------------------------------------------------------------------------


#: Mains frequencies and the harmonics tracked as spectral lines (Hz).
LINES = (50.0, 60.0, 100.0, 120.0)
#: Lines excluded (+/- 2 Hz) from the broadband high-frequency ratio: multiples of 50 and 60 Hz up to 200 Hz.
MAINS_HARMONICS = (50.0, 60.0, 100.0, 120.0, 150.0, 180.0, 200.0)


def _harmonic_free(f: np.ndarray, half_width: float = 2.0) -> np.ndarray:
    m = np.ones(f.shape, dtype=bool)
    for h in MAINS_HARMONICS:
        m &= ~((f > h - half_width) & (f < h + half_width))
    return m


def _spectral_block(f: np.ndarray, pm: np.ndarray, fs: float, prefix: str = "") -> dict[str, float]:
    """Band shares, line ratios/shares, centroid and a broadband high-frequency ratio of a lead-averaged PSD."""
    out: dict[str, float] = {}
    total = float(band_power(f, pm[:, None], *TOTAL_BAND)[0])
    for name, (lo, hi) in BANDS.items():
        out[f"{prefix}share_{name}"] = float(band_power(f, pm[:, None], lo, hi)[0] / total) if total > 0 else np.nan
    for f0 in LINES:
        tag = int(f0)
        out[f"{prefix}pl{tag}_ratio_db"] = line_ratio_db(f, pm, f0)
        if f0 + 1.0 <= f[-1]:
            line = float(band_power(f, pm[:, None], f0 - 1.0, f0 + 1.0)[0])
            out[f"{prefix}pl{tag}_share_db"] = share_db(line, total)
        else:
            out[f"{prefix}pl{tag}_share_db"] = float("nan")
    out[f"{prefix}centroid_hz"] = spectral_centroid(f, pm, *TOTAL_BAND)
    nyq = fs / 2.0
    if nyq >= 200.0:
        clean = _harmonic_free(f)
        hi = float(band_power(f, (pm * clean)[:, None], 150.0, 195.0)[0])
        mid = float(band_power(f, (pm * clean)[:, None], 100.0, 145.0)[0])
        out[f"{prefix}hf150_db"] = share_db(hi, mid)
    else:
        out[f"{prefix}hf150_db"] = float("nan")
    return out


def raw_features(x: np.ndarray, fs: float, *, window_s: float = RAW_WINDOW_S,
                 with_rr: bool = True) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Fingerprint of a raw record ``x [T, 12]`` (mV) at its native ``fs``, on its first ``window_s`` s.

    Returns ``(features, f, psd_mean)`` where ``psd_mean`` is the lead-averaged
    Welch PSD (mV^2/Hz) on 0.25 Hz bins. Non-finite samples are counted
    (``nan_share``) and set to 0 before any spectral step.

    Features: ``rms_<lead>`` (SD of the 0.5 Hz high-passed window, mV: amplitude
    without baseline wander), ``rms_med`` (median over leads), ``rms_raw_med``
    (the same without the high-pass), ``p2p_II``/``p2p_V2`` (0.5-99.5
    percentile range of the high-passed lead, mV), ``flat_leads`` (leads with
    SD < 1 uV; their ``rms_<lead>`` is NaN), ``bw_share``
    (median over leads of the < 0.5 Hz variance share), band shares of the
    0.5-100 Hz power, ``pl50/pl60_ratio_db`` (line vs neighbourhood),
    ``pl<f>_ratio_db`` for f in :data:`LINES` (50/60 Hz mains and their
    second harmonics; line vs neighbourhood), ``pl<f>_share_db`` (line power
    over 0.5-100 Hz power), ``centroid_hz`` (0.5-100 Hz), ``hf150_db``
    (150-195 Hz over 100-145 Hz power with +/- 2 Hz around every multiple of
    50 and 60 Hz excluded: the broadband roll-off of the recording chain; a
    strong 120 Hz line would otherwise dominate the reference band), and
    lead-II heart rate / RR variability.
    """
    x = np.asarray(x, dtype=np.float64)
    n = int(round(window_s * fs))
    w = x[:n].copy()
    finite = np.isfinite(w)
    nan_share = float(1.0 - finite.mean()) if w.size else float("nan")
    w[~finite] = 0.0
    feats: dict[str, float] = {"nan_share": nan_share, "window_s": w.shape[0] / float(fs)}
    centred = w - w.mean(axis=0, keepdims=True)
    sd_raw = centred.std(axis=0)
    live = sd_raw >= 1e-3
    # amplitude without baseline wander: the 0.5 Hz high-passed window (2nd-order Butterworth, zero phase)
    hp = sps.sosfiltfilt(sps.butter(2, 0.5, btype="high", fs=fs, output="sos"), centred, axis=0)
    sd = hp.std(axis=0)
    for i, lead in enumerate(LEADS[: w.shape[1]]):
        feats[f"rms_{lead}"] = float(sd[i]) if live[i] else float("nan")
    feats["rms_med"] = float(np.median(sd[live])) if live.any() else float("nan")
    feats["rms_raw_med"] = float(np.median(sd_raw[live])) if live.any() else float("nan")
    for i, lead in ((1, "II"), (7, "V2")):
        if i < w.shape[1] and live[i]:
            lo_, hi_ = np.percentile(hp[:, i], [0.5, 99.5])
            feats[f"p2p_{lead}"] = float(hi_ - lo_)
        else:
            feats[f"p2p_{lead}"] = float("nan")
    feats["flat_leads"] = float((~live).sum())
    bws = baseline_share(w[:, live], fs) if live.any() else np.array([np.nan])
    feats["bw_share"] = float(np.nanmedian(bws)) if np.isfinite(bws).any() else float("nan")
    f, p = welch_psd(w[:, live] if live.any() else w, fs)
    pm = p.mean(axis=1)
    feats.update(_spectral_block(f, pm, fs))
    if with_rr:
        feats.update(rr_features(w[:, 1], fs))
    return feats, f, pm


def line_features(x: np.ndarray, fs: float, *, window_s: float = RAW_WINDOW_S) -> dict[str, float]:
    """The mains-line part of :func:`raw_features` only (cheap enough for a whole corpus): ``pl<f>_ratio_db``
    for f in :data:`LINES`, on the lead-averaged Welch PSD of the first ``window_s`` s (flat leads excluded)."""
    x = np.asarray(x, dtype=np.float64)
    w = x[: int(round(window_s * fs))].copy()
    w[~np.isfinite(w)] = 0.0
    sd = (w - w.mean(axis=0, keepdims=True)).std(axis=0)
    live = sd >= 1e-3
    f, p = welch_psd(w[:, live] if live.any() else w, fs)
    pm = p.mean(axis=1)
    return {f"pl{int(f0)}_ratio_db": line_ratio_db(f, pm, f0) for f0 in LINES}


#: Notch sets of the line intervention (R11 §5.2): the 120 Hz line alone, or every mains line of the 10.2 s
#: chain (60 Hz and its harmonics at 100 and 120 Hz; 100 Hz is not a 60 Hz harmonic but is a line of that
#: chain, ``fp.pl100_ratio_db``).
NOTCH_SETS = {"n120": (120.0,), "mains": (60.0, 100.0, 120.0)}
#: Quality factor of each notch (bandwidth f0 / Q: 4 Hz at 120 Hz).
NOTCH_Q = 30.0


def notch_lines(x: np.ndarray, fs: float, freqs: Sequence[float], *, q: float = NOTCH_Q) -> np.ndarray:
    """``x [T, L]`` with a zero-phase IIR notch (``scipy.signal.iirnotch``, quality ``q``) at each of ``freqs``.

    The intervention of the 120 Hz analysis: applied to the raw record at its native rate, before the anchor
    pipeline, so only the line (and a few Hz around it) changes. Each notch is run forwards and backwards
    (``filtfilt``, odd extension of up to one second, so the edge transient is not left in the window).
    Frequencies at or above Nyquist are skipped. Non-finite samples are filtered as 0 and restored as NaN.
    The input is not modified; a float64 copy is returned.
    """
    y = np.array(x, dtype=np.float64, copy=True)
    if y.ndim != 2:
        raise ValueError(f"expected [T, L], got shape {y.shape}")
    bad = ~np.isfinite(y)
    y[bad] = 0.0
    n = y.shape[0]
    for f0 in freqs:
        if not 0.0 < float(f0) < fs / 2.0:
            continue
        b, a = sps.iirnotch(float(f0), float(q), fs=float(fs))
        y = sps.filtfilt(b, a, y, axis=0, padtype="odd", padlen=min(n - 1, int(round(fs))))
    y[bad] = np.nan
    return y


def drop_subchain(df: pd.DataFrame, flag: Mapping[str, bool] | pd.Series, *, long_seconds: float = LONG_SECONDS,
                  sources: Sequence[str] = ("CODE-15%", "SaMi-Trop")) -> tuple[pd.DataFrame, dict[str, int]]:
    """``df`` without the records flagged as belonging to an acquisition sub-chain, from both classes.

    ``flag`` maps ``record`` to ``True`` (sub-chain) / ``False``. Every row of ``df`` that is at least
    ``long_seconds`` long and comes from one of ``sources`` must have a flag (a ``KeyError`` names the first
    unflagged record); other rows are kept as they are. Returns ``(kept rows, counts)``, the counts being the
    rows dropped per ``<source>.<label token>`` and in total.
    """
    flag = pd.Series(flag, dtype=object) if not isinstance(flag, pd.Series) else flag
    d = df["duration_s"].to_numpy(dtype=np.float64)
    scope = np.isfinite(d) & (d >= long_seconds) & df["source"].isin(list(sources)).to_numpy()
    rec = df["record"].to_numpy()
    f = flag.reindex(rec[scope])
    if f.isna().any():
        raise KeyError(f"no sub-chain flag for {int(f.isna().sum())} in-scope record(s), e.g. "
                       f"{f.index[f.isna().to_numpy()][0]!r}")
    drop = np.zeros(len(df), dtype=bool)
    drop[np.flatnonzero(scope)] = f.to_numpy(dtype=bool)
    counts: dict[str, int] = {"total": int(drop.sum())}
    for (src, lab), n in pd.Series(drop[drop]).groupby([df["source"].to_numpy()[drop],
                                                          df["label"].to_numpy()[drop]]).size().items():
        counts[f"{src}.{label_token(int(lab))}"] = int(n)
    return df[~drop].reset_index(drop=True), counts


def valid_span(x: np.ndarray) -> tuple[int, int]:
    """``[start, stop)`` of the rows of a preprocessed ``[T, 12]`` record that are not all-zero padding."""
    nz = np.flatnonzero(np.any(np.asarray(x) != 0.0, axis=1))
    if nz.size == 0:
        return 0, 0
    return int(nz[0]), int(nz[-1]) + 1


def preprocessed_features(x: np.ndarray, fs: float = PRE_FS) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Fingerprint of an anchor_v1 record ``x [2250, 12]`` (z-scored, 250 Hz): what the encoders read.

    Padding: ``pad_share`` (zero rows / length) and ``valid_s``; ``sd_window``
    (median per-lead SD over the whole 9 s window, about 0.90 for a padded
    7.3 s record and 1 otherwise). Spectral features as :func:`raw_features`,
    on the valid span only (so padding does not enter them), prefixed ``pre_``.
    """
    x = np.asarray(x, dtype=np.float64)
    a, b = valid_span(x)
    feats: dict[str, float] = {
        "pre_pad_share": 1.0 - (b - a) / float(x.shape[0]),
        "pre_valid_s": (b - a) / float(fs),
        "pre_sd_window": float(np.median(x.std(axis=0))),
    }
    v = x[a:b]
    if v.shape[0] < int(2 * fs):
        nan_keys = ["pre_bw_share", "pre_centroid_hz", "pre_hf150_db"]
        nan_keys += [f"pre_share_{k}" for k in BANDS]
        nan_keys += [f"pre_pl{int(t)}_{s}" for t in LINES for s in ("ratio_db", "share_db")]
        feats.update({k: float("nan") for k in nan_keys})
        return feats, np.array([]), np.array([])
    sd = v.std(axis=0)
    live = sd > 0
    bws = baseline_share(v[:, live], fs) if live.any() else np.array([np.nan])
    feats["pre_bw_share"] = float(np.nanmedian(bws)) if np.isfinite(bws).any() else float("nan")
    f, p = welch_psd(v[:, live] if live.any() else v, fs)
    pm = p.mean(axis=1)
    feats.update(_spectral_block(f, pm, fs, prefix="pre_"))
    return feats, f, pm


#: Features entering the raw-view and preprocessed-view two-sample tests, with
#: their transform. Padding and record-length features are excluded on purpose:
#: the tests ask what differs *beyond* the record format.
RAW_C2ST_FEATURES = tuple([f"rms_{lead}" for lead in LEADS] + [
    "bw_share", "share_0.5_5", "share_5_16", "share_16_40", "share_40_100",
    "pl50_ratio_db", "pl60_ratio_db", "pl100_ratio_db", "pl120_ratio_db",
    "pl50_share_db", "pl60_share_db", "pl100_share_db", "pl120_share_db", "centroid_hz", "hf150_db",
    "hr_bpm", "sdnn_ms", "rmssd_ms",
])
PRE_C2ST_FEATURES = (
    "pre_bw_share", "pre_share_0.5_5", "pre_share_5_16", "pre_share_16_40", "pre_share_40_100",
    "pre_pl50_ratio_db", "pre_pl60_ratio_db", "pre_pl100_ratio_db", "pre_pl120_ratio_db",
    "pre_pl50_share_db", "pre_pl60_share_db", "pre_pl100_share_db", "pre_pl120_share_db", "pre_centroid_hz",
)
#: Log-transformed before standardisation (positive, heavy-tailed).
LOG_FEATURES = frozenset([f"rms_{lead}" for lead in LEADS] + [
    "rms_med", "rms_raw_med", "p2p_II", "p2p_V2", "bw_share", "share_0.5_5", "share_5_16", "share_16_40",
    "share_40_100", "sdnn_ms", "rmssd_ms",
    "pre_bw_share", "pre_share_0.5_5", "pre_share_5_16", "pre_share_16_40", "pre_share_40_100",
])


def feature_matrix(df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """``[N, len(columns)]`` float matrix.

    :data:`LOG_FEATURES` enter as ``log10(max(v, 1e-12))``; NaN is kept (the probe imputes it).
    """
    cols = []
    for c in columns:
        v = df[c].to_numpy(dtype=np.float64)
        if c in LOG_FEATURES:
            with np.errstate(invalid="ignore", divide="ignore"):
                v = np.where(np.isfinite(v), np.log10(np.maximum(v, 1e-12)), np.nan)
        cols.append(v)
    return np.column_stack(cols) if cols else np.empty((len(df), 0))


# ---------------------------------------------------------------------------
# Two-sample contrasts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """A two-sample contrast: class 0 cells vs class 1 cells (cell names as :func:`cell_of`).

    Orientation (it matters only for a score read without fitting, e.g. a
    model's logit): class 1 is the group expected to look more Chagas-like --
    the Brazilian, the SaMi-Trop, the short-format or the positive group.
    """

    name: str
    cells0: tuple[str, ...]
    cells1: tuple[str, ...]
    meaning: str
    raw_only: bool = False  # True: the contrast is fully visible in the preprocessed padding / encoder input


TASKS: tuple[Task, ...] = (
    Task("geography_neg_long", ("PTB-XL|10s",), ("CODE-15%|10.2s|neg",),
         "negatives: European hospital ECG (PTB-XL) vs Brazilian tele-ECG (CODE-15%, 10.2 s) -- the geography cue"),
    Task("membership_pos_long", ("CODE-15%|10.2s|pos",), ("SaMi-Trop|10.2s",),
         "positives: CODE-15% (self-reported) vs SaMi-Trop (serology, cardiomyopathy cohort), 10.2 s -- "
         "the membership cue"),
    Task("membership_pos_short", ("CODE-15%|7.3s|pos",), ("SaMi-Trop|7.3s",),
         "positives as membership_pos_long, 7.3 s records"),
    Task("label_code_long", ("CODE-15%|10.2s|neg",), ("CODE-15%|10.2s|pos",),
         "reference: the Chagas label inside CODE-15%, 10.2 s records"),
    Task("label_code_short", ("CODE-15%|7.3s|neg",), ("CODE-15%|7.3s|pos",),
         "reference: the Chagas label inside CODE-15%, 7.3 s records"),
    Task("format_code_neg", ("CODE-15%|10.2s|neg",), ("CODE-15%|7.3s|neg",),
         "CODE-15% negatives: 7.3 s vs 10.2 s format (device); the encoder input shows it as zero padding",
         raw_only=False),
    Task("sami_vs_ptbxl", ("PTB-XL|10s",), ("SaMi-Trop|10.2s",),
         "the two single-label corpora: SaMi-Trop (all positive) vs PTB-XL (all negative)"),
)
TASK_BY_NAME = {t.name: t for t in TASKS}


def task_rows(df: pd.DataFrame, task: Task, cell_col: str = "cell") -> tuple[np.ndarray, np.ndarray]:
    """``(index into df, y)`` of a task's records: y = 0 for ``cells0``, 1 for ``cells1``."""
    c = df[cell_col].to_numpy()
    m0 = np.isin(c, task.cells0)
    m1 = np.isin(c, task.cells1)
    idx = np.flatnonzero(m0 | m1)
    y = m1[idx].astype(np.int64)
    return idx, y


def cap_per_class(idx: np.ndarray, y: np.ndarray, cap: Optional[int],
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random subsample of at most ``cap`` rows per class (sorted)."""
    if cap is None:
        return idx, y
    keep = []
    for cls in (0, 1):
        ii = np.flatnonzero(y == cls)
        if ii.size > cap:
            ii = rng.choice(ii, size=cap, replace=False)
        keep.append(ii)
    k = np.sort(np.concatenate(keep))
    return idx[k], y[k]


def c2st_scores(X: np.ndarray, y: Sequence[int], groups: Sequence, *, n_splits: int = 5, seed: int = 0,
                Cs: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0), inner_cv: int = 3,
                model: str = "logistic") -> np.ndarray:
    """Out-of-fold scores of a classifier two-sample test.

    Folds: ``StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)``
    on ``groups`` (patients). Each training fold fits median imputation,
    standardisation and ``LogisticRegressionCV`` (L2, ``Cs``, ``inner_cv``
    folds, AUROC scoring); ``model="gbm"`` swaps in a
    ``HistGradientBoostingClassifier`` (exploratory non-linear check). The
    inner folds are not grouped, so every patient must contribute one row
    (``ValueError`` otherwise). Returns the decision scores on held-out rows;
    their AUROC (``src.eval.metrics.auroc``) is the test statistic, 0.5 = the
    two samples are indistinguishable to this classifier.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    g = np.asarray(groups, dtype=object)
    if X.shape[0] != y.shape[0] or g.shape[0] != y.shape[0]:
        raise ValueError("X, y and groups must have the same number of rows")
    if pd.Series(g).duplicated().any():
        raise ValueError("one row per patient is required (the inner model-selection folds are not grouped)")
    if np.bincount(y, minlength=2).min() < n_splits:
        raise ValueError(f"each class needs >= {n_splits} rows, got {np.bincount(y, minlength=2).tolist()}")
    # columns that are entirely missing carry nothing; drop them so the imputer keeps the shape
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(y.shape[0], np.nan)
    for tr, te in cv.split(X, y, g):
        if model == "logistic":
            clf = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegressionCV(Cs=list(Cs), cv=inner_cv, scoring="roc_auc", max_iter=5000, n_jobs=1),
            )
            clf.fit(X[tr], y[tr])
            oof[te] = clf.decision_function(X[te])
        elif model == "gbm":
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        else:
            raise ValueError(f"model must be 'logistic' or 'gbm', got {model!r}")
    return oof


def lead_mean(cls: np.ndarray) -> np.ndarray:
    """Mean over the 12 leads of per-lead CLS features ``[N, 12, D]`` -> ``[N, D]`` (as the P4 probes)."""
    a = np.asarray(cls, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError(f"expected [N, leads, D], got {a.shape}")
    return a.mean(axis=1)


# ---------------------------------------------------------------------------
# Kernel / energy distances (exploratory: not metrics of src.eval.metrics)
# ---------------------------------------------------------------------------


def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = (A * A).sum(axis=1)[:, None]
    b2 = (B * B).sum(axis=1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * A @ B.T, 0.0)


def energy_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Szekely's energy distance ``2 E|a-b| - E|a-a'| - E|b-b'|`` (V-statistic, Euclidean)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    ab = np.sqrt(_sqdist(A, B)).mean()
    aa = np.sqrt(_sqdist(A, A)).mean()
    bb = np.sqrt(_sqdist(B, B)).mean()
    return float(2.0 * ab - aa - bb)


def median_bandwidth(Z: np.ndarray, max_rows: int = 2000, seed: int = 0) -> float:
    """Median pairwise Euclidean distance (the RBF bandwidth heuristic)."""
    Z = np.asarray(Z, dtype=np.float64)
    if Z.shape[0] > max_rows:
        Z = Z[np.random.default_rng(seed).choice(Z.shape[0], max_rows, replace=False)]
    d = np.sqrt(_sqdist(Z, Z))
    iu = np.triu_indices(Z.shape[0], k=1)
    return float(np.median(d[iu]))


def mmd_rbf(A: np.ndarray, B: np.ndarray, bandwidth: Optional[float] = None) -> float:
    """Unbiased squared MMD with an RBF kernel ``exp(-|x-y|^2 / (2 h^2))`` (h = median heuristic by default)."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    h = bandwidth if bandwidth is not None else median_bandwidth(np.vstack([A, B]))
    gamma = 1.0 / (2.0 * h * h)
    kaa = np.exp(-gamma * _sqdist(A, A))
    kbb = np.exp(-gamma * _sqdist(B, B))
    kab = np.exp(-gamma * _sqdist(A, B))
    m, n = A.shape[0], B.shape[0]
    taa = (kaa.sum() - np.trace(kaa)) / (m * (m - 1))
    tbb = (kbb.sum() - np.trace(kbb)) / (n * (n - 1))
    return float(taa + tbb - 2.0 * kab.mean())


def permutation_test(stat: Callable[[np.ndarray, np.ndarray], float], A: np.ndarray, B: np.ndarray, *,
                     n_permutations: int = 200, seed: int = 0) -> tuple[float, float]:
    """``(statistic, p)``; p = (1 + #{perm >= observed}) / (1 + n_permutations), labels permuted."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    obs = stat(A, B)
    Z = np.vstack([A, B])
    m = A.shape[0]
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(int(n_permutations)):
        perm = rng.permutation(Z.shape[0])
        if stat(Z[perm[:m]], Z[perm[m:]]) >= obs:
            ge += 1
    return float(obs), float((1 + ge) / (1 + int(n_permutations)))


# ---------------------------------------------------------------------------
# Embedding for display
# ---------------------------------------------------------------------------


def pca_2d(X: np.ndarray, *, fit_rows: Optional[np.ndarray] = None, standardise: bool = True,
           seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """2-D PCA projection of ``X`` (fitted on ``fit_rows`` if given): ``(coords [N, 2], explained_ratio [2])``."""
    from sklearn.decomposition import PCA

    X = np.asarray(X, dtype=np.float64)
    Z = X
    if standardise:
        ref = X if fit_rows is None else X[fit_rows]
        mu = ref.mean(axis=0)
        sd = ref.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
    pca = PCA(n_components=2, random_state=seed)
    pca.fit(Z if fit_rows is None else Z[fit_rows])
    return pca.transform(Z), pca.explained_variance_ratio_


__all__ = [
    "AGE_BANDS", "BANDS", "CELLS", "CONDUCTION", "FORMATS", "FORMAT_ORDER", "LEADS", "LINES", "LOG_FEATURES",
    "LONG_SECONDS", "MAINS_HARMONICS", "NOTCH_Q", "NOTCH_SETS", "PRE_C2ST_FEATURES", "RAW_C2ST_FEATURES",
    "RAW_WINDOW_S", "SOURCES", "Stat", "TASKS", "TASK_BY_NAME", "Task", "acquisition_cells", "annotate",
    "band_power", "baseline_share", "c2st_scores", "cap_per_class", "cell_key", "cell_of", "cell_prevalence_score",
    "drop_subchain", "energy_distance", "feature_matrix", "label_token", "lead_mean", "line_ratio_db",
    "median_bandwidth", "mmd_rbf", "notch_lines", "pca_2d", "permutation_test", "preprocessed_features",
    "profile_stats", "raw_features", "recording_format", "rr_features", "sample_cells", "share_db",
    "spectral_centroid", "task_rows", "valid_span", "welch_psd",
]
