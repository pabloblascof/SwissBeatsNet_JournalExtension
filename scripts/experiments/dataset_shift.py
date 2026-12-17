"""S9.shift driver -- dataset differences, distribution shift and acquisition fingerprints.

Computes everything in :mod:`src.compass.dataset_shift` on the training
corpora (CODE-15%, SaMi-Trop, PTB-XL), registers the statistics the paper
may quote through ``scripts.experiments.register_analysis`` (task
``S9.shift``), and writes the inputs of the figure generators
``scripts/paper/figs/fig_{dataset_profile,signal_fingerprints,shift}.py``.
CPU only.

Stages (``--stage``; ``all`` runs them in this order)::

    profile       cohort profiles from metadata.parquet               -> analysis_shift_cohort_profile
    acq           P(label | fs, format, source) and acquisition-only
                  AUROC (cross-fitted over outer folds)                -> analysis_shift_acquisition_label
    strata        CODE-15% format vs label within age band and sex,
                  and each format's age / sex / ECG-label mix          -> analysis_shift_format_strata
    sample        the signal subset: one record per patient per cell  -> subset.parquet
    signals       raw (WFDB, native rate, first 7 s) and preprocessed
                  (anchor_v1 cache) fingerprints of the subset         -> signal_features.parquet, psd
    fingerprints  per-cell medians / quartiles of the fingerprints    -> analysis_shift_signal_fingerprints
    c2stsum       classifier two-sample tests on raw and preprocessed
                  summaries (logistic probe per probe seed, model
                  probe_logistic_summary)                             -> analysis_shift_c2st_summary
    c2st          the same tests on frozen encoder CLS on the subset,
                  and fold encoders on their held-out reporting fold  -> analysis_shift_c2st_{encoders,folds}
    groups        the raw-summary test split by feature group
                  (amplitude, spectrum, line ratios, line shares,
                  rhythm; per probe seed)                             -> analysis_shift_c2st_feature_groups
    device        acquisition-chain contrasts the format does not
                  explain: CODE-15% formats on the len7 input, and the
                  strong-120 Hz-line subgroup within one cell         -> analysis_shift_c2st_device
    linescan      the strong-120 Hz-line sub-chain over every 10.2 s
                  record, by label, and each recipe's logit on it      -> analysis_shift_line120_scan
    linecontrast  10.2 s SaMi-Trop vs CODE-15% negatives, with and
                  without the 120 Hz line, on each recipe's logit      -> analysis_shift_line120_contrast
    linepheno     age, sex and ECG labels of line vs no-line records  -> analysis_shift_line120_phenotype
    lineframes    the S4C test-cohort analogues per reporting-fold
                  run, on every >= 8 s record and without the 120 Hz
                  sub-chain; fold-clustered paired differences        -> analysis_shift_line120_frames
    notch         intervention: notch the line(s) out of the raw
                  record, re-embed (frozen encoders, CPU), re-score
                  with every reporting-fold head                      -> analysis_shift_line120_notch
    notchprobe    a probe on the frozen anchor's features of original
                  and notched records (own process: no torch)         -> analysis_shift_line120_notch
    scores        the registered recipe's own output across cells:
                  AUROC of the reporting-fold logit between the two
                  cells of each contrast (E1, arm C, anchor)          -> analysis_shift_score_shift
    distances     energy distance and RBF-MMD in E1 feature space
                  (exploratory, not registered)                       -> distances.json
    embed         2-D PCA of frozen E1-final / arm-C-final features  -> embedding.npz
    report        registry-backed tables of every S9.shift statistic  -> summary.md

Outputs: small files (statistics JSON = the files notes cite, figure inputs)
in ``results/experiments/dataset_shift/``; per-record tables and PSDs in
``data/derived/swissbeatsnet_250hz/analysis/dataset_shift/``.

::

    PY=.venv/bin/python; export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    $PY -m scripts.experiments.dataset_shift --stage all --workers 16
    $PY -m scripts.experiments.dataset_shift --stage c2st --dry-run     # compute, register nothing
    $PY -m scripts.experiments.dataset_shift --stage notch --workers 4 --threads 12   # ~1-2 h of CPU encoding

The summary-view probe stages (c2stsum, groups, device) first registered their AUROCs once, at probe seed 0,
as ``model = dataset`` rows; they now register one row per probe seed under SUMMARY_PROBE_MODEL and re-register
the first rows as provisional (``_retire_dataset_rows``), so that no paper generator can admit them as corpus
statistics.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import dataset_shift as DS  # noqa: E402
from src.eval import metrics as M  # noqa: E402

STREAM = "shift"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
WFDB_ROOT = REPO_ROOT / "data" / "wfdb"
SIGNAL_CACHE = REPO_ROOT / "data" / "cache" / "signals_250hz.f32"
OUT_REPO = REPO_ROOT / "results" / "experiments" / "dataset_shift"
OUT_SHARED = Path("data/derived/swissbeatsnet_250hz/analysis/dataset_shift")

#: Seed of the signal subset and of every resampling here (documented constant).
SEED = 20261020
#: One record per patient per cell; 0 = every patient of the cell. Scarce cells first,
#: so a patient with records in two cells is kept where it is rarer.
PLAN = {
    "CODE-15%|10.2s|pos": 0,
    "CODE-15%|7.3s|pos": 750,
    "SaMi-Trop|10.2s": 0,
    "SaMi-Trop|7.3s": 0,
    "PTB-XL|10s": 1500,
    "CODE-15%|10.2s|neg": 1000,
    "CODE-15%|7.3s|neg": 1000,
}
N_SPLITS = 5
CS = (1e-3, 1e-2, 1e-1, 1.0)
PROBE_SEEDS = (0, 1, 2)
FOLD_CAP = 1000  # per class, fold-encoder probes
FOLDS = (0, 1, 2, 3, 4)
#: Frozen encoders read on the signal subset (all saw these records without labels in pretraining,
#: the anchor possibly; see D-047) and per reporting fold (held out from that fold encoder's pretraining).
SUBSET_ENCODERS = ("own_final_mc_mse_per_lead_b1_all_s0", "own_final_c_mse_per_lead_b1_all_s0", "anchor_good_disco")
FOLD_ENCODERS = {
    "e1": "own_mc_mse_per_lead_b1_f{k}_s0",
    "arm_c": "own_cpilot_mse_per_lead_b1_f{k}_s0",
    "anchor": "anchor_good_disco",
}
#: Reporting-fold runs whose predictions the score-shift stage reads (model id, run id pattern).
SCORE_RUNS = {
    "e1": ("own_mc_mse_per_lead_b1_f{k}_s0", "own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{s}"),
    "arm_c": ("own_cpilot_mse_per_lead_b1_f{k}_s0", "own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{s}"),
    "anchor": ("anchor_good_disco", "anchor_rebaseline_f{k}_s{s}"),
}
#: Raw-feature groups for the device-vs-physiology split of the raw two-sample test.
RAW_DEVICE = tuple(c for c in DS.RAW_C2ST_FEATURES if c not in ("hr_bpm", "sdnn_ms", "rmssd_ms"))
RAW_PHYSIO = ("hr_bpm", "sdnn_ms", "rmssd_ms")
#: Fingerprint statistics registered per cell.
FINGERPRINT_FEATURES = (
    "rms_med", "rms_raw_med", "rms_II", "rms_V1", "rms_V5", "p2p_II", "p2p_V2", "bw_share", "share_0.5_5",
    "share_5_16", "share_16_40", "share_40_100", "pl50_ratio_db", "pl60_ratio_db", "pl100_ratio_db",
    "pl120_ratio_db", "pl50_share_db",
    "pl60_share_db", "pl120_share_db", "centroid_hz", "hf150_db", "hr_bpm", "sdnn_ms", "rmssd_ms",
    "pre_pad_share", "pre_valid_s", "pre_sd_window", "pre_bw_share", "pre_share_0.5_5", "pre_share_5_16",
    "pre_share_16_40", "pre_share_40_100", "pre_pl50_ratio_db", "pre_pl60_ratio_db", "pre_pl120_ratio_db",
    "pre_pl50_share_db", "pre_pl60_share_db", "pre_pl120_share_db", "pre_centroid_hz",
)
FINGERPRINT_STATS = ("median", "q25", "q75")
#: Indicator thresholds, fixed from the distributions on the subset (R11 §3): a 60 Hz notch
#: (line below its neighbourhood) and a strong 120 Hz line (the upper mode of a bimodal
#: distribution in the 10.2 s cells; the valley lies at 25-30 dB).
NOTCH60_DB = 0.0
LINE120_DB = 30.0
PSD_MAX_HZ = 200.0  # raw PSD grid kept (common to 400 and 500 Hz)
#: Model id of the summary-view probes (logistic probe on raw or preprocessed summary features). Their AUROC
#: varies with the probe's CV seed, so they are registered per probe seed (PROBE_SEEDS) under this id, not as
#: corpus statistics (model ``dataset``, which ``paper_ready(include_analysis=True)`` would exempt from rule 5).
SUMMARY_PROBE_MODEL = "probe_logistic_summary"
#: Why the first, single-seed summary-view rows were re-registered as provisional (``_retire_dataset_rows``).
RETIRE_NOTE = ("retired: a single-seed probe AUROC registered as a corpus statistic (model 'dataset'); "
               f"superseded by the per-seed rows of model '{SUMMARY_PROBE_MODEL}' (probe seeds 0-2); "
               "re-registered as provisional so that paper_ready(include_analysis=True) excludes it")
#: The line intervention (stage ``notch``): CODE-15% 10.2 s negatives without the line sampled per fold as
#: controls (every other 10.2 s record of the three cells is used); per-variant features go under NOTCH_DIR.
NOTCH_NEG_CONTROL_PER_FOLD = 100
NOTCH_DIR = OUT_SHARED / "notch"
LINE_CELLS = ("CODE-15%.10.2s.neg", "CODE-15%.10.2s.pos", "SaMi-Trop.10.2s")


def _env() -> None:
    os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{os.environ.get('USER', 'user')}")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _analysis(name: str, params: dict, *, dry_run: bool, **kw):
    from scripts.experiments.register_analysis import Analysis

    return Analysis(STREAM, name, script=__file__, params=params, dry_run=dry_run, **kw)


def _finish(an, path: Path) -> None:
    an.write_json(path)
    an.report()
    print(f"[dataset_shift] wrote {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")


def load_meta() -> pd.DataFrame:
    return DS.annotate(pd.read_parquet(METADATA))


def _rel(p: Path) -> str:
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


# ---------------------------------------------------------------------------
# profile
# ---------------------------------------------------------------------------


def stage_profile(meta: pd.DataFrame, dry_run: bool) -> None:
    params = {"metadata": _rel(METADATA), "label": "label_any_positive", "formats": DS.FORMATS.__repr__(),
              "long_seconds": DS.LONG_SECONDS, "quantiles": [0.25, 0.75], "bootstrap": "patient cluster, 1000x"}
    an = _analysis("cohort_profile", params, dry_run=dry_run)
    t0 = time.time()
    for st in DS.profile_stats(meta):
        an.describe(st.key, st.metric, st.values, groups=st.groups, notes=st.notes)
    print(f"[profile] {len(an.records)} statistics in {time.time() - t0:.0f}s")
    _finish(an, OUT_REPO / "cohort_profile.json")


# ---------------------------------------------------------------------------
# acq
# ---------------------------------------------------------------------------

ACQ_PREDICTORS = {
    "fs": ["fs"],
    "format": ["fmt"],
    "long": ["long"],
    "source": ["source"],
    "source_format": ["source", "fmt"],
}
ACQ_POPULATIONS = {
    "pool": None,
    "brazil": ("CODE-15%", "SaMi-Trop"),
    "code": ("CODE-15%",),
}


def stage_acq(meta: pd.DataFrame, dry_run: bool, n_jobs: int) -> None:
    params = {"metadata": _rel(METADATA), "label": "label_any_positive", "predictors": ACQ_PREDICTORS,
              "populations": {k: list(v) if v else None for k, v in ACQ_POPULATIONS.items()},
              "score": "cell prevalence cross-fitted over outer folds, 1 pseudo-record prior"}
    an = _analysis("acquisition_label", params, dry_run=dry_run)
    g = meta["patient_key"]
    y = meta["label"] == 1
    # prevalence per acquisition cell
    for fs in sorted(meta["fs"].unique()):
        m = meta["fs"] == fs
        an.describe(f"acq.prevalence.fs{fs}", "share", y[m], groups=g[m],
                    notes="records at this sampling rate (all sources); cluster bootstrap over patients")
    for (src, fmt), d in meta.groupby(["source", "fmt"]):
        m = (meta["source"] == src) & (meta["fmt"] == fmt)
        an.describe(f"acq.prevalence.{src}.{fmt}", "share", y[m], groups=g[m],
                    notes="records of this source and format; cluster bootstrap over patients")
        an.describe(f"acq.records.{src}.{fmt}", "count", meta.loc[m, "record"])
        an.describe(f"acq.positives.{src}.{fmt}", "count", y[m])
    for fmt in DS.FORMAT_ORDER:
        m = meta["fmt"] == fmt
        if m.any():
            an.describe(f"acq.prevalence.format.{fmt}", "share", y[m], groups=g[m],
                        notes="records of this format pooled over sources; cluster bootstrap over patients")
    for src in ("CODE-15%",):
        for lng in (False, True):
            m = (meta["source"] == src) & (meta["long"] == lng)
            an.describe(f"acq.prevalence.{src}.{'long' if lng else 'short'}", "share", y[m], groups=g[m],
                        notes=f"records {'>=' if lng else '<'} {DS.LONG_SECONDS:g} s; cluster bootstrap over patients")
    # share of each class recorded in the short format, per source (format as a membership cue)
    for src in DS.SOURCES:
        for lab in (0, 1):
            m = (meta["source"] == src) & (meta["label"] == lab)
            if m.any():
                an.describe(f"acq.format_7.3s.{src}.{DS.label_token(lab)}", "share", (meta["fmt"] == "7.3s")[m],
                            groups=g[m], notes="share of the class's records in the 7.3 s format")
    # acquisition-only scores, cross-fitted over outer folds
    for pop, sources in ACQ_POPULATIONS.items():
        d = meta if sources is None else meta[meta["source"].isin(sources)]
        seen: set[bytes] = set()
        for pred, cols in ACQ_PREDICTORS.items():
            codes = pd.MultiIndex.from_frame(d[cols].astype(str)).factorize()[0] if len(cols) > 1 else \
                pd.factorize(d[cols[0]].astype(str))[0]
            if codes.max() < 1:
                continue  # one cell: the variable is constant in this population
            # the same partition of the records as an earlier predictor carries the same information
            canon = pd.factorize(codes)[0].astype(np.int32).tobytes()
            if canon in seen:
                continue
            seen.add(canon)
            score = DS.cell_prevalence_score(d, cols)
            labels = d["label"].to_numpy(dtype=np.float64)
            an.metric(f"acq.auroc.{pred}.{pop}", "auroc", labels, score, n_jobs=n_jobs,
                      notes=f"score = prevalence of the record's {'+'.join(cols)} cell on the other outer folds; "
                            "record-level label-stratified bootstrap (patients with repeat exams make it narrow)")
    _finish(an, OUT_REPO / "acquisition_label.json")
    # human-readable table
    rows = []
    for by in (["fs"], ["source", "fmt"], ["fmt"]):
        t = DS.acquisition_cells(meta, by)
        t.insert(0, "by", "+".join(by))
        rows.append(t)
    pd.concat(rows, ignore_index=True).to_csv(OUT_REPO / "acquisition_cells.csv", index=False)


def stage_strata(meta: pd.DataFrame, dry_run: bool) -> None:
    """Is the CODE-15% format-label association explained by who was recorded? Prevalence by format within age
    band and sex; age, sex and ECG-label mix of each format by label (cluster bootstrap over patients)."""
    params = {"metadata": _rel(METADATA), "label": "label_any_positive", "formats": ["7.3s", "10.2s"],
              "strata": ["age_band", "sex"], "bootstrap": "patient cluster, 1000x"}
    an = _analysis("format_strata", params, dry_run=dry_run)
    c = meta[(meta["source"] == "CODE-15%") & meta["fmt"].isin(["7.3s", "10.2s"])]
    y = c["label"] == 1
    g = c["patient_key"]
    for fmt in ("7.3s", "10.2s"):
        mf = c["fmt"] == fmt
        for band in DS.AGE_BANDS:
            m = mf & (c["age_band"] == band)
            an.describe(f"strata.prevalence.CODE-15%.{fmt}.{band}", "share", y[m], groups=g[m],
                        notes="CODE-15% records of this format and age band; cluster bootstrap over patients")
        for sex in DS.SEXES:
            m = mf & (c["sex"] == sex)
            an.describe(f"strata.prevalence.CODE-15%.{fmt}.{sex}", "share", y[m], groups=g[m],
                        notes="CODE-15% records of this format and sex; cluster bootstrap over patients")
        for lab in (0, 1):
            m = mf & (c["label"] == lab)
            tag = f"CODE-15%.{fmt}.{DS.label_token(lab)}"
            an.describe(f"strata.age.{tag}", "mean", c.loc[m, "age"], groups=g[m])
            an.describe(f"strata.female.{tag}", "share", (c["sex"] == "Female")[m], groups=g[m])
            for col in ("RBBB", "LBBB", "AF", "normal_ecg", "near_normal_six"):
                an.describe(f"strata.{col}.{tag}", "share", c.loc[m, col], groups=g[m],
                            notes=f"{col} as recorded; cluster bootstrap over patients")
    _finish(an, OUT_REPO / "format_strata.json")


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------


def stage_sample(meta: pd.DataFrame) -> pd.DataFrame:
    sub = DS.sample_cells(meta, PLAN, seed=SEED)
    OUT_SHARED.mkdir(parents=True, exist_ok=True)
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(OUT_SHARED / "subset.parquet", index=False)
    sub[["row", "record", "patient_key", "source", "fmt", "label", "sample_cell", "outer_fold"]].to_csv(
        OUT_REPO / "subset_records.csv.gz", index=False, compression="gzip")
    print(sub.groupby("sample_cell").size().to_string())
    return sub


def load_subset() -> pd.DataFrame:
    p = OUT_SHARED / "subset.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run --stage sample first")
    return pd.read_parquet(p)


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _init_signals(cache: str, n: int) -> None:
    _env()
    _W["cache"] = np.memmap(cache, dtype=np.float32, mode="r", shape=(n, DS.PRE_LEN, 12))


def _qs_width(x: np.ndarray, fs: float) -> float:
    """Exploratory QRS-width proxy: max over leads II, V2, V5 of the median Q-peak to S-peak interval (ms)."""
    import warnings

    import neurokit2 as nk

    vals = []
    for li in (1, 7, 10):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c = nk.ecg_clean(x[:, li], sampling_rate=int(fs))
                _, info = nk.ecg_peaks(c, sampling_rate=int(fs))
                rp = info["ECG_R_Peaks"]
                if len(rp) < 3:
                    continue
                _, w = nk.ecg_delineate(c, rp, sampling_rate=int(fs), method="peak")
            q = np.asarray(w["ECG_Q_Peaks"], dtype=float)
            s = np.asarray(w["ECG_S_Peaks"], dtype=float)
            d = (s - q) / fs * 1000.0
            d = d[np.isfinite(d) & (d > 20) & (d < 250)]
            if d.size:
                vals.append(float(np.median(d)))
        except Exception:  # noqa: BLE001
            continue
    return float(max(vals)) if vals else float("nan")


def _signal_job(item: tuple[int, int, str]) -> tuple[int, dict, np.ndarray, np.ndarray]:
    import wfdb

    i, row, record = item
    x, fields = wfdb.rdsamp(str(WFDB_ROOT / record))
    fs = float(fields["fs"])
    feats, f, pm = DS.raw_features(x, fs)
    w = np.nan_to_num(np.asarray(x[: int(round(DS.RAW_WINDOW_S * fs))], dtype=np.float64))
    feats["qs_width_ms"] = _qs_width(w, fs)
    keep = f <= PSD_MAX_HZ + 1e-9
    raw_psd = pm[keep].astype(np.float32)
    pre = np.asarray(_W["cache"][row], dtype=np.float64)
    pfeats, pf, ppm = DS.preprocessed_features(pre)
    feats.update(pfeats)
    feats["fs"] = fs
    pre_psd = ppm.astype(np.float32) if ppm.size else np.full(int(DS.PRE_FS / 2 / 0.25) + 1, np.nan, np.float32)
    return i, feats, raw_psd, pre_psd


def stage_signals(sub: pd.DataFrame, workers: int) -> pd.DataFrame:
    n = int(pd.read_parquet(METADATA, columns=["record"]).shape[0])
    items = list(zip(range(len(sub)), sub["row"].astype(int), sub["record"].astype(str)))
    t0 = time.time()
    feats: list[Optional[dict]] = [None] * len(sub)
    n_raw = int(PSD_MAX_HZ / 0.25) + 1
    n_pre = int(DS.PRE_FS / 2 / 0.25) + 1
    raw_psd = np.full((len(sub), n_raw), np.nan, dtype=np.float32)
    pre_psd = np.full((len(sub), n_pre), np.nan, dtype=np.float32)
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_signals, initargs=(str(SIGNAL_CACHE), n)) as pool:
        for k, (i, f, rp, pp) in enumerate(pool.imap_unordered(_signal_job, items, chunksize=8)):
            feats[i] = f
            raw_psd[i, : rp.size] = rp[:n_raw]
            pre_psd[i, : pp.size] = pp[:n_pre]
            if (k + 1) % 500 == 0:
                print(f"[signals] {k + 1}/{len(items)} in {time.time() - t0:.0f}s", flush=True)
    df = pd.concat([sub.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    df.to_parquet(OUT_SHARED / "signal_features.parquet", index=False)
    f_raw = np.arange(n_raw) * 0.25
    f_pre = np.arange(n_pre) * 0.25
    np.savez_compressed(OUT_SHARED / "psd_per_record.npz", f_raw=f_raw, raw=raw_psd, f_pre=f_pre, pre=pre_psd,
                        rows=sub["row"].to_numpy())
    # per-cell aggregates for the figure (quartiles of log10 PSD over records)
    agg: dict[str, np.ndarray] = {"f_raw": f_raw, "f_pre": f_pre}
    cells = [c for c in PLAN if c in set(sub["sample_cell"])]
    agg["cells"] = np.array(cells)
    for name, arr in (("raw", raw_psd), ("pre", pre_psd)):
        with np.errstate(divide="ignore", invalid="ignore"):
            lg = np.log10(np.where(arr > 0, arr, np.nan))
        q = np.full((len(cells), 3, arr.shape[1]), np.nan, dtype=np.float32)
        for ci, c in enumerate(cells):
            m = (sub["sample_cell"] == c).to_numpy()
            q[ci] = np.nanquantile(lg[m], [0.25, 0.5, 0.75], axis=0)
        agg[f"{name}_log10_q"] = q
    agg["n_per_cell"] = np.array([int((sub["sample_cell"] == c).sum()) for c in cells])
    np.savez_compressed(OUT_REPO / "psd_by_cell.npz", **agg)
    print(f"[signals] {len(sub)} records in {time.time() - t0:.0f}s -> {OUT_SHARED / 'signal_features.parquet'}")
    return df


def load_signal_features() -> pd.DataFrame:
    p = OUT_SHARED / "signal_features.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run --stage signals first")
    return pd.read_parquet(p)


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------


def stage_fingerprints(sf: pd.DataFrame, dry_run: bool) -> None:
    params = {"subset": "subset.parquet", "seed": SEED, "plan": PLAN, "window_s": DS.RAW_WINDOW_S,
              "welch_segment_s": DS.WELCH_SEGMENT_S, "welch_overlap_s": DS.WELCH_OVERLAP_S,
              "total_band": DS.TOTAL_BAND, "bands": DS.BANDS, "lines": DS.LINES,
              "mains_harmonics_excluded_from_hf150": DS.MAINS_HARMONICS, "features": FINGERPRINT_FEATURES,
              "stats": FINGERPRINT_STATS, "notch60_db": NOTCH60_DB, "line120_db": LINE120_DB}
    an = _analysis("signal_fingerprints", params, dry_run=dry_run)
    note = "signal subset, one record per patient per cell (seed %d); ci over records" % SEED
    for cell in PLAN:
        d = sf[sf["sample_cell"] == cell]
        if d.empty:
            continue
        src, fmt = cell.split("|")[:2]
        lab = 1 if cell.endswith("|pos") else (0 if cell.endswith("|neg") else None)
        ck = DS.cell_key(src, fmt, lab)
        an.describe(f"fp.n.{ck}", "count", d["record"])
        for feat in FINGERPRINT_FEATURES:
            for stat in FINGERPRINT_STATS:
                an.describe(f"fp.{feat}.{ck}", stat, d[feat], notes=note)
        an.describe(f"fp.notch60.{ck}", "share", d["pl60_ratio_db"] < NOTCH60_DB,
                    notes=note + f"; 60 Hz line ratio < {NOTCH60_DB:g} dB (a notch at 60 Hz)")
        an.describe(f"fp.line120.{ck}", "share", d["pl120_ratio_db"] >= LINE120_DB,
                    notes=note + f"; 120 Hz line >= {LINE120_DB:g} dB above its neighbourhood")
        an.describe(f"fp.rr_ok.{ck}", "share", d["hr_bpm"].notna(), notes=note + "; >= 3 valid RR intervals in lead II")
    _finish(an, OUT_REPO / "signal_fingerprints.json")


# ---------------------------------------------------------------------------
# c2st
# ---------------------------------------------------------------------------

_P: dict[str, Any] = {}


def _c2st_job(job: tuple[str, int]) -> tuple[str, int, np.ndarray]:
    key, seed = job
    X, y, groups, model = _P[key]
    return key, seed, DS.c2st_scores(X, y, groups, n_splits=N_SPLITS, seed=seed, Cs=CS, model=model)


def _run_jobs(payload: dict[str, tuple], jobs: list[tuple[str, int]],
              workers: int) -> dict[tuple[str, int], np.ndarray]:
    _P.clear()
    _P.update(payload)
    out = {}
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(workers) as pool:
        for k, (key, seed, s) in enumerate(pool.imap_unordered(_c2st_job, jobs)):
            out[(key, seed)] = s
            if (k + 1) % 25 == 0:
                print(f"[c2st] {k + 1}/{len(jobs)} probes in {time.time() - t0:.0f}s", flush=True)
    return out


def _lead_mean_cls(encoder: str, rows: np.ndarray) -> np.ndarray:
    from src.data.features import open_features

    feats = open_features(encoder)
    if not feats["valid"][rows].all():
        raise ValueError(f"{encoder}: invalid feature rows among the requested records")
    order = np.argsort(rows)
    out = np.empty((rows.size, feats["cls"].shape[2]), dtype=np.float64)
    out[order] = DS.lead_mean(np.asarray(feats["cls"][rows[order]]))
    return out


def _c2st_common() -> dict[str, Any]:
    tasks_def = {t.name: [list(t.cells0), list(t.cells1)] for t in DS.TASKS}
    return {"tasks": tasks_def, "n_splits": N_SPLITS, "Cs": CS, "probe": "median impute + standardise + "
            "LogisticRegressionCV(L2, inner 3-fold, roc_auc); out-of-fold decision scores; StratifiedGroupKFold "
            "on patients; one record per patient"}


#: Summary-feature views of the two-sample tests on the signal subset.
SUMMARY_VIEWS = {"raw": list(DS.RAW_C2ST_FEATURES), "raw_device": list(RAW_DEVICE), "raw_physio": list(RAW_PHYSIO),
                 "pre": list(DS.PRE_C2ST_FEATURES)}


def _retire_dataset_rows(name: str, prefixes: tuple[str, ...], dry_run: bool, *,
                         registry_path: Optional[Path] = None, out_dir: Path = OUT_REPO) -> None:
    """Re-register the first, single-seed ``model = dataset`` probe rows of run ``analysis_shift_<name>`` as
    provisional (values copied from the registry), so that the newest ``dataset`` config of each statistic is
    provisional and ``paper_ready(include_analysis=True)`` no longer admits it. Idempotent."""
    from scripts.experiments.register_analysis import read_rows, run_id_for

    rid = run_id_for(STREAM, name)
    rows = [r for r in read_rows(stream=STREAM, model="dataset", latest=False, registry_path=registry_path)
            if r["run_id"] == rid and not r["provisional"]
            and any(r["eval_set"].split(":", 1)[1].startswith(p) for p in prefixes)]
    if not rows:
        return
    newest: dict[tuple, dict] = {}
    for r in rows:
        k = (r["eval_set"], r["metric"], r["split"], int(r["seed"]))
        if k not in newest or str(r["timestamp"]) >= str(newest[k]["timestamp"]):
            newest[k] = r
    an = _analysis(name, {"retires": "model=dataset single-seed probe views", "prefixes": list(prefixes),
                          "superseded_by": SUMMARY_PROBE_MODEL}, dry_run=dry_run, provisional=True,
                   registry_path=registry_path)
    for (es, metric, split, seed), r in sorted(newest.items()):
        ci = (r["ci_low"], r["ci_high"]) if r.get("ci_low") is not None and r.get("ci_high") is not None else None
        an.scalar(es.split(":", 1)[1], metric, r["value"], ci=ci, n_pos=r.get("n_pos"), n_total=r.get("n_total"),
                  model="dataset", split=split, seed=seed,
                  notes=f"{RETIRE_NOTE}; value copied from config {r['config_sha'][:12]}")
    _finish(an, Path(out_dir) / f"{name}_retired.json")


def stage_c2st_summary(sf: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """Two-sample tests on summary features of the signal subset (raw, raw device-only, raw rhythm-only,
    preprocessed): a logistic probe per probe seed, registered under SUMMARY_PROBE_MODEL; plus an exploratory
    gradient-boosting probe (seed 0, not registered)."""
    payload, jobs, meta_jobs = {}, [], {}
    for t in DS.TASKS:
        idx, y = DS.task_rows(sf, t, cell_col="sample_cell")
        d = sf.iloc[idx]
        for view, cols in SUMMARY_VIEWS.items():
            key = f"summary|{t.name}|{view}"
            payload[key] = (DS.feature_matrix(d, cols), y, d["patient_key"].to_numpy(), "logistic")
            jobs += [(key, s) for s in PROBE_SEEDS]
            meta_jobs[key] = (t.name, view, y)
        key = f"summary|{t.name}|raw_gbm"
        payload[key] = (DS.feature_matrix(d, SUMMARY_VIEWS["raw"]), y, d["patient_key"].to_numpy(), "gbm")
        jobs.append((key, 0))
        meta_jobs[key] = (t.name, "raw_gbm", y)
    print(f"[c2stsum] {len(jobs)} probes on {workers} workers")
    scores = _run_jobs(payload, jobs, workers)
    an_s = _analysis("c2st_summary", dict(_c2st_common(), subset_seed=SEED, plan=PLAN, views=SUMMARY_VIEWS,
                                          probe_seeds=PROBE_SEEDS, probe_model=SUMMARY_PROBE_MODEL),
                     dry_run=dry_run)
    exploratory = []
    for (key, s), sc in sorted(scores.items()):
        task, what, y = meta_jobs[key]
        if what == "raw_gbm":
            exploratory.append({"task": task, "view": what, "auroc": M.auroc(y, sc), "n": int(y.size),
                                "n_pos": int(y.sum())})
            continue
        an_s.metric(f"c2st.{task}.{what}", "auroc", y, sc, model=SUMMARY_PROBE_MODEL, split="all", seed=s,
                    notes=f"two-sample test {DS.TASK_BY_NAME[task].cells0} (0) vs {DS.TASK_BY_NAME[task].cells1} "
                          f"(1); view={what}; logistic probe, CV seed {s}")
    _finish(an_s, OUT_REPO / "c2st_summary.json")
    (OUT_REPO / "c2st_exploratory_gbm.json").write_text(json.dumps(
        {"note": "exploratory, not registered: HistGradientBoosting on the raw summary features, "
                 "same folds as the registered logistic probe (CV seed 0)", "rows": exploratory}, indent=1) + "\n")
    _retire_dataset_rows("c2st_summary", ("c2st.",), dry_run)


def stage_c2st(sf: pd.DataFrame, meta: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """Two-sample tests on frozen encoder features: E1-final / arm C final / anchor on the signal subset, and the
    fold encoders on their own held-out reporting fold (the summary views are stage ``c2stsum``)."""
    common = _c2st_common()
    payload, jobs, meta_jobs = {}, [], {}
    # ---- (iii-a) frozen encoders on the same subset ------------------------
    rows = sf["row"].to_numpy(dtype=np.int64)
    enc_feats = {e: _lead_mean_cls(e, rows) for e in SUBSET_ENCODERS}
    for t in DS.TASKS:
        idx, y = DS.task_rows(sf, t, cell_col="sample_cell")
        for e in SUBSET_ENCODERS:
            key = f"subset|{t.name}|{e}"
            payload[key] = (enc_feats[e][idx], y, sf["patient_key"].to_numpy()[idx], "logistic")
            for s in PROBE_SEEDS:
                jobs.append((key, s))
            meta_jobs[key] = (t.name, e, y)
    # ---- (iii-b) fold encoders on their held-out reporting fold -------------
    fold_samples: dict[tuple[int, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for k in FOLDS:
        mk = meta[meta["outer_fold"] == k]
        for s in PROBE_SEEDS:
            rng = np.random.default_rng([SEED, k, s])
            # one record per patient per cell, every patient of the fold
            fs_ = DS.sample_cells(mk, {c: 0 for c in PLAN}, seed=int(rng.integers(2**31)))
            for t in DS.TASKS:
                idx, y = DS.task_rows(fs_, t, cell_col="sample_cell")
                idx, y = DS.cap_per_class(idx, y, FOLD_CAP, rng)
                fold_samples[(k, t.name, s)] = (fs_["row"].to_numpy(dtype=np.int64)[idx], y,
                                                fs_["patient_key"].to_numpy()[idx])
        need = np.unique(np.concatenate([v[0] for kk, v in fold_samples.items() if kk[0] == k]))
        for arm, pattern in FOLD_ENCODERS.items():
            enc = pattern.format(k=k)
            F = _lead_mean_cls(enc, need)
            pos = {r: i for i, r in enumerate(need)}
            for t in DS.TASKS:
                for s in PROBE_SEEDS:
                    r, y, g = fold_samples[(k, t.name, s)]
                    key = f"fold|{t.name}|{arm}|{k}|{s}"
                    payload[key] = (F[[pos[x] for x in r]], y, g, "logistic")
                    jobs.append((key, s))
                    meta_jobs[key] = (t.name, enc, y)
    print(f"[c2st] {len(jobs)} probes on {workers} workers")
    scores = _run_jobs(payload, jobs, workers)

    # ---- register ------------------------------------------------------------
    an_e = _analysis("c2st_encoders", dict(common, subset_seed=SEED, plan=PLAN, encoders=SUBSET_ENCODERS,
                                           probe_seeds=PROBE_SEEDS,
                                           input="lead-mean CLS [768]; encoders saw these records without "
                                                 "labels in pretraining (anchor: corpus unresolved, D-047)"),
                      dry_run=dry_run)
    an_f = _analysis("c2st_folds", dict(common, seed=SEED, folds=FOLDS, encoders=FOLD_ENCODERS, cap=FOLD_CAP,
                                        probe_seeds=PROBE_SEEDS,
                                        input="lead-mean CLS [768] of reporting-fold records; fold encoders "
                                              "never saw them (anchor: unresolved, D-047)"),
                     dry_run=dry_run)
    for (key, s), sc in sorted(scores.items()):
        task, what, y = meta_jobs[key]
        kind = key.split("|")[0]
        if kind == "subset":
            an_e.metric(f"c2st.{task}.cls", "auroc", y, sc, model=what, split="all", seed=s,
                        notes=f"two-sample test on frozen lead-mean CLS; CV seed {s}")
        else:
            _, _, arm, k, _ = key.split("|")
            an_f.metric(f"c2st.{task}.cls", "auroc", y, sc, model=what, split=f"outer_fold_{k}", seed=s,
                        notes=f"two-sample test on frozen lead-mean CLS, reporting fold {k}; probe seed {s} "
                              f"(record per patient, cap {FOLD_CAP}/class, CV split)")
    _finish(an_e, OUT_REPO / "c2st_encoders.json")
    _finish(an_f, OUT_REPO / "c2st_folds.json")


# ---------------------------------------------------------------------------
# device: acquisition-chain contrasts that the record format does not explain
# ---------------------------------------------------------------------------

#: Encoders of the device stage: the anchor also on the len7 input (every record windowed to the
#: 7.3 s span, so zero padding no longer reveals the format; D-035 consequence 3).
DEVICE_ENCODERS = ("anchor_good_disco_len7", "anchor_good_disco", "own_final_mc_mse_per_lead_b1_all_s0",
                   "own_final_c_mse_per_lead_b1_all_s0")
DEVICE_VIEWS = {
    "pre": list(DS.PRE_C2ST_FEATURES),
    "pre_noline": [c for c in DS.PRE_C2ST_FEATURES if not c.startswith("pre_pl")],
    "raw_noline": [c for c in DS.RAW_C2ST_FEATURES if not c.startswith("pl")],
}


def device_tasks(sf: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """``{name: (index into sf, y, meaning)}`` of the device contrasts."""
    out = {}
    idx, y = DS.task_rows(sf, DS.TASK_BY_NAME["format_code_neg"], cell_col="sample_cell")
    out["format_code_neg"] = (idx, y, "CODE-15% negatives, 10.2 s (0) vs 7.3 s (1)")
    for name, cell in (("line120_sami_long", "SaMi-Trop|10.2s"), ("line120_code_pos_long", "CODE-15%|10.2s|pos"),
                       ("line120_code_neg_long", "CODE-15%|10.2s|neg")):
        ii = np.flatnonzero(sf["sample_cell"].to_numpy() == cell)
        yy = (sf["pl120_ratio_db"].to_numpy()[ii] >= LINE120_DB).astype(np.int64)
        if np.bincount(yy, minlength=2).min() >= N_SPLITS:
            out[name] = (ii, yy, f"{cell}: 120 Hz line < {LINE120_DB:g} dB (0) vs >= {LINE120_DB:g} dB (1)")
    return out


def stage_device(sf: pd.DataFrame, dry_run: bool, workers: int) -> None:
    tasks = device_tasks(sf)
    payload, jobs, meta_jobs = {}, [], {}
    for name, (idx, y, _) in tasks.items():
        d = sf.iloc[idx]
        for view, cols in DEVICE_VIEWS.items():
            key = f"summary|{name}|{view}"
            payload[key] = (DS.feature_matrix(d, cols), y, d["patient_key"].to_numpy(), "logistic")
            jobs += [(key, s) for s in PROBE_SEEDS]
            meta_jobs[key] = (name, view, y)
    rows = sf["row"].to_numpy(dtype=np.int64)
    for e in DEVICE_ENCODERS:
        F = _lead_mean_cls(e, rows)
        for name, (idx, y, _) in tasks.items():
            key = f"enc|{name}|{e}"
            payload[key] = (F[idx], y, sf["patient_key"].to_numpy()[idx], "logistic")
            for s in PROBE_SEEDS:
                jobs.append((key, s))
            meta_jobs[key] = (name, e, y)
    scores = _run_jobs(payload, jobs, workers)
    params = {"tasks": {k: v[2] for k, v in tasks.items()}, "line120_db": LINE120_DB, "views": DEVICE_VIEWS,
              "encoders": DEVICE_ENCODERS, "probe_seeds": PROBE_SEEDS, "n_splits": N_SPLITS, "Cs": CS,
              "subset_seed": SEED, "plan": PLAN,
              "probe": "as c2st; encoders saw these records without labels in pretraining (anchor: D-047)"}
    an = _analysis("c2st_device", params, dry_run=dry_run)  # encoder views (configuration unchanged)
    an_sum = _analysis("c2st_device", dict(params, summary_probe_model=SUMMARY_PROBE_MODEL,
                                           summary_views="per probe seed"), dry_run=dry_run)
    for (key, s), sc in sorted(scores.items()):
        name, what, y = meta_jobs[key]
        if key.startswith("summary|"):
            an_sum.metric(f"device.{name}.{what}", "auroc", y, sc, model=SUMMARY_PROBE_MODEL, split="all", seed=s,
                          notes=f"{tasks[name][2]}; view={what}; logistic probe, CV seed {s}")
        else:
            an.metric(f"device.{name}.cls", "auroc", y, sc, model=what, split="all", seed=s,
                      notes=f"{tasks[name][2]}; frozen lead-mean CLS; CV seed {s}")
    _finish(an, OUT_REPO / "c2st_device.json")
    _finish(an_sum, OUT_REPO / "c2st_device_summary.json")
    _retire_dataset_rows("c2st_device", ("device.",), dry_run)
    device_scores(sf)


# ---------------------------------------------------------------------------
# linescan: the 120 Hz sub-chain over every 10.2 s record, and what the trained recipes do with it
# ---------------------------------------------------------------------------


def _line_job(item: tuple[int, str]) -> tuple[int, dict]:
    import wfdb

    i, record = item
    try:
        x, fields = wfdb.rdsamp(str(WFDB_ROOT / record))
        return i, DS.line_features(x, float(fields["fs"]))
    except Exception:  # noqa: BLE001 -- an unreadable record is reported as NaN and counted
        return i, {f"pl{int(f0)}_ratio_db": float("nan") for f0 in DS.LINES}


def stage_linescan(meta: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """Line ratios of every 10.2 s CODE-15% and SaMi-Trop record; prevalence of the strong-120 Hz sub-chain by
    label; the label prevalence among sub-chain records; and, per reporting fold and head seed, the AUROC of each
    recipe's logit for sub-chain (1) vs other (0) records within the 10.2 s positives and negatives."""
    d = meta[meta["fmt"].eq("10.2s") & meta["source"].isin(["CODE-15%", "SaMi-Trop"])].reset_index(drop=True)
    out_path = OUT_SHARED / "line_scan_10s.parquet"
    if out_path.exists() and len(pd.read_parquet(out_path, columns=["record"])) == len(d):
        lines = pd.read_parquet(out_path)
        print(f"[linescan] reusing {out_path}")
    else:
        items = list(zip(range(len(d)), d["record"].astype(str)))
        res: list[Optional[dict]] = [None] * len(d)
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, initializer=_env) as pool:
            for k, (i, f) in enumerate(pool.imap_unordered(_line_job, items, chunksize=64)):
                res[i] = f
                if (k + 1) % 20000 == 0:
                    print(f"[linescan] {k + 1}/{len(items)} in {time.time() - t0:.0f}s", flush=True)
        lines = pd.concat([d[["row", "record", "patient_key", "source", "label", "outer_fold"]],
                           pd.DataFrame(res)], axis=1)
        lines.to_parquet(out_path, index=False)
    lines["line120"] = lines["pl120_ratio_db"] >= LINE120_DB
    ok = lines["pl120_ratio_db"].notna()
    params = {"population": "every 10.2 s CODE-15% and SaMi-Trop record", "window_s": DS.RAW_WINDOW_S,
              "line120_db": LINE120_DB, "runs": SCORE_RUNS, "folds": FOLDS, "head_seeds": PROBE_SEEDS}
    an = _analysis("line120_scan", params, dry_run=dry_run)
    an.describe("line.unreadable.10.2s", "count", ~ok)
    groups = {"CODE-15%.10.2s.neg": (lines["source"] == "CODE-15%") & (lines["label"] == 0),
              "CODE-15%.10.2s.pos": (lines["source"] == "CODE-15%") & (lines["label"] == 1),
              "SaMi-Trop.10.2s": lines["source"] == "SaMi-Trop"}
    for key, m in groups.items():
        m = m & ok
        an.describe(f"line.share120.{key}", "share", lines.loc[m, "line120"], groups=lines.loc[m, "patient_key"],
                    notes=f"records with a >= {LINE120_DB:g} dB 120 Hz line; cluster bootstrap over patients")
        an.describe(f"line.n120.{key}", "count", lines.loc[m, "line120"])
    code = (lines["source"] == "CODE-15%") & ok
    for flag, tag in ((True, "with"), (False, "without")):
        m = code & (lines["line120"] == flag)
        an.describe(f"line.prevalence.CODE-15%.10.2s.{tag}120", "share", lines.loc[m, "label"] == 1,
                    groups=lines.loc[m, "patient_key"],
                    notes="label prevalence among 10.2 s CODE-15% records with / without the 120 Hz line")
    # what the trained recipes do with it: reporting-fold logits, per fold and head seed
    for arm, (model_pat, run_pat) in SCORE_RUNS.items():
        for k in FOLDS:
            lk = lines[ok & (lines["outer_fold"] == k)]
            for s in PROBE_SEEDS:
                p = REPO_ROOT / "results" / "runs" / run_pat.format(k=k, s=s) / "preds_outer_fold_all.parquet"
                if not p.exists():
                    continue
                sc = pd.read_parquet(p, columns=["record", "score"]).set_index("record")["score"]
                for key in ("CODE-15%.10.2s.neg", "CODE-15%.10.2s.pos", "SaMi-Trop.10.2s"):
                    m = groups[key].reindex(lk.index).fillna(False).to_numpy(dtype=bool)
                    sub = lk[m]
                    y = sub["line120"].to_numpy(dtype=np.float64)
                    if y.sum() < 3 or (1 - y).sum() < 3:
                        continue
                    an.metric(f"line.score_auroc.{key}", "auroc", y, sub["record"].map(sc).to_numpy(dtype=np.float64),
                              n_jobs=min(workers, 8),
                              model=model_pat.format(k=k), split=f"outer_fold_{k}", seed=s,
                              notes=f"AUROC of the reporting-fold logit of {run_pat.format(k=k, s=s)}: 120 Hz-line "
                                    f"records (1) vs other records (0) of {key}; record level")
    _finish(an, OUT_REPO / "line120_scan.json")


def stage_linecontrast(dry_run: bool, n_jobs: int = 1) -> None:
    """How much of the SaMi-Trop contrast rests on the 120 Hz sub-chain: per reporting fold and head seed, the AUROC
    of each recipe's logit for 10.2 s SaMi-Trop records (1) against 10.2 s CODE-15% negatives (0), with the SaMi-Trop
    records restricted to those with / without the 120 Hz line (the negatives are the same in both). The 10.2 s
    records are the >= 8 s stratum of the duration-aware SaMi-Trop analogue (12 §3.1)."""
    p = OUT_SHARED / "line_scan_10s.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run --stage linescan first")
    lines = pd.read_parquet(p)
    lines = lines[lines["pl120_ratio_db"].notna()].copy()
    lines["line120"] = lines["pl120_ratio_db"] >= LINE120_DB
    params = {"population": "10.2 s SaMi-Trop records vs 10.2 s CODE-15% negatives, per reporting fold",
              "line120_db": LINE120_DB, "runs": SCORE_RUNS, "folds": FOLDS, "head_seeds": PROBE_SEEDS,
              "source": "line_scan_10s.parquet"}
    an = _analysis("line120_contrast", params, dry_run=dry_run)
    for arm, (model_pat, run_pat) in SCORE_RUNS.items():
        for k in FOLDS:
            lk = lines[lines["outer_fold"] == k]
            neg = lk[(lk["source"] == "CODE-15%") & (lk["label"] == 0)]
            for s in PROBE_SEEDS:
                pp = REPO_ROOT / "results" / "runs" / run_pat.format(k=k, s=s) / "preds_outer_fold_all.parquet"
                if not pp.exists():
                    continue
                sc = pd.read_parquet(pp, columns=["record", "score"]).set_index("record")["score"]
                for tag, sel in (("all", None), ("with120", True), ("without120", False)):
                    pos = lk[lk["source"] == "SaMi-Trop"]
                    if sel is not None:
                        pos = pos[pos["line120"] == sel]
                    if len(pos) < 5:
                        continue
                    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                    x = np.r_[pos["record"].map(sc).to_numpy(dtype=np.float64),
                              neg["record"].map(sc).to_numpy(dtype=np.float64)]
                    an.metric(f"line.sami_vs_codeneg.{tag}", "auroc", y, x, n_jobs=n_jobs,
                              model=model_pat.format(k=k), split=f"outer_fold_{k}", seed=s,
                              notes=f"AUROC of the reporting-fold logit of {run_pat.format(k=k, s=s)}: 10.2 s "
                                    f"SaMi-Trop records ({tag} the 120 Hz line) (1) vs 10.2 s CODE-15% negatives "
                                    "(0); record level")
    _finish(an, OUT_REPO / "line120_contrast.json")


#: Raw-summary feature groups of the decomposition stage (which kind of fingerprint carries a contrast).
#: ``line_ratio``: each mains line against its own +/- 1-6 Hz neighbourhood (a line measure); ``line_share``:
#: the +/- 1 Hz band around each line over the 0.5-100 Hz power (also moves with broadband 40-100 Hz content and
#: with amplitude, so it is not a pure line measure and is kept apart); ``line_ratio_120``: the 120 Hz ratio alone.
FEATURE_GROUPS = {
    "amplitude": [f"rms_{lead}" for lead in DS.LEADS] + ["p2p_II", "p2p_V2"],
    "spectrum_no_lines": ["bw_share", "share_0.5_5", "share_5_16", "share_16_40", "share_40_100", "centroid_hz",
                          "hf150_db"],
    "line_ratio": [c for c in DS.RAW_C2ST_FEATURES if c.startswith("pl") and c.endswith("_ratio_db")],
    "line_ratio_120": ["pl120_ratio_db"],
    "line_share": [c for c in DS.RAW_C2ST_FEATURES if c.startswith("pl") and c.endswith("_share_db")],
    "rhythm": ["hr_bpm", "sdnn_ms", "rmssd_ms"],
}
FEATURE_GROUPS["raw_no_lines"] = FEATURE_GROUPS["amplitude"] + FEATURE_GROUPS["spectrum_no_lines"] + \
    FEATURE_GROUPS["rhythm"]
FEATURE_GROUPS["raw_all"] = FEATURE_GROUPS["raw_no_lines"] + FEATURE_GROUPS["line_ratio"] + FEATURE_GROUPS["line_share"]
GROUP_TASKS = ("label_code_long", "label_code_short", "membership_pos_long", "membership_pos_short",
               "format_code_neg", "geography_neg_long")


def stage_groups(sf: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """Two-sample tests on groups of raw-summary features: which kind of fingerprint carries each contrast
    (logistic probe per probe seed, registered under SUMMARY_PROBE_MODEL)."""
    payload, jobs, meta_jobs = {}, [], {}
    for task in GROUP_TASKS:
        idx, y = DS.task_rows(sf, DS.TASK_BY_NAME[task], cell_col="sample_cell")
        d = sf.iloc[idx]
        for gname, cols in FEATURE_GROUPS.items():
            key = f"groups|{task}|{gname}"
            payload[key] = (DS.feature_matrix(d, cols), y, d["patient_key"].to_numpy(), "logistic")
            jobs += [(key, s) for s in PROBE_SEEDS]
            meta_jobs[key] = (task, gname, y)
    scores = _run_jobs(payload, jobs, workers)
    params = {"tasks": list(GROUP_TASKS), "groups": FEATURE_GROUPS, "n_splits": N_SPLITS, "Cs": CS,
              "subset_seed": SEED, "plan": PLAN, "probe": "as c2st (logistic)", "probe_seeds": PROBE_SEEDS,
              "probe_model": SUMMARY_PROBE_MODEL}
    an = _analysis("c2st_feature_groups", params, dry_run=dry_run)
    for (key, s), sc in sorted(scores.items()):
        task, gname, y = meta_jobs[key]
        t = DS.TASK_BY_NAME[task]
        an.metric(f"groups.{task}.{gname}", "auroc", y, sc, model=SUMMARY_PROBE_MODEL, split="all", seed=s,
                  notes=f"two-sample test {list(t.cells0)} (0) vs {list(t.cells1)} (1); raw-summary features: "
                        f"{gname}; logistic probe, CV seed {s}")
    _finish(an, OUT_REPO / "c2st_feature_groups.json")
    _retire_dataset_rows("c2st_feature_groups", ("groups.",), dry_run)


def device_scores(sf: pd.DataFrame) -> None:
    """Exploratory (not registered): does the trained recipe score the strong-120 Hz-line records differently?

    Each subset record is scored by the reporting-fold run of its own outer fold (out of fold), averaged over the
    three head seeds; within a cell, AUROC of that logit for line (1) vs no line (0). Pooling records scored by
    five different fold models has no single registry model id, hence exploratory.
    """
    out = {"note": "exploratory, not registered: out-of-fold reporting-fold logits (each record scored by its own "
                   "outer fold's run, mean over 3 head seeds); AUROC line120 (1) vs not (0) within a cell",
           "line120_db": LINE120_DB, "rows": []}
    for arm, (_, run_pat) in SCORE_RUNS.items():
        parts = []
        for k in FOLDS:
            seeds = []
            for s in PROBE_SEEDS:
                p = REPO_ROOT / "results" / "runs" / run_pat.format(k=k, s=s) / "preds_outer_fold_all.parquet"
                if p.exists():
                    seeds.append(pd.read_parquet(p, columns=["record", "score"]).set_index("record")["score"])
            if seeds:
                parts.append(pd.concat(seeds, axis=1).mean(axis=1))
        if not parts:
            continue
        logit = pd.concat(parts)
        d = sf.assign(logit=sf["record"].map(logit))
        for cell in ("SaMi-Trop|10.2s", "CODE-15%|10.2s|pos", "CODE-15%|10.2s|neg"):
            c = d[(d["sample_cell"] == cell) & d["logit"].notna()]
            y = (c["pl120_ratio_db"] >= LINE120_DB).astype(int).to_numpy()
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            out["rows"].append({"model": arm, "cell": cell, "n_line": int(y.sum()), "n_noline": int((1 - y).sum()),
                                "median_logit_line": float(np.median(c["logit"][y == 1])),
                                "median_logit_noline": float(np.median(c["logit"][y == 0])),
                                "auroc_line_vs_noline": float(M.auroc(y, c["logit"].to_numpy()))})
    (OUT_REPO / "device_scores_exploratory.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"[device] wrote {OUT_REPO / 'device_scores_exploratory.json'}")


# ---------------------------------------------------------------------------
# scores: the trained recipe's own output across cells
# ---------------------------------------------------------------------------


def stage_scores(meta: pd.DataFrame, dry_run: bool, n_jobs: int = 1) -> None:
    params = {"tasks": {t.name: [list(t.cells0), list(t.cells1)] for t in DS.TASKS}, "runs": SCORE_RUNS,
              "folds": FOLDS, "head_seeds": PROBE_SEEDS, "seed": SEED,
              "sample": "one record per patient per cell, every patient of the reporting fold"}
    an = _analysis("score_shift", params, dry_run=dry_run)
    cell = meta.set_index("record")["cell"]
    for arm, (model_pat, run_pat) in SCORE_RUNS.items():
        for k in FOLDS:
            for s in PROBE_SEEDS:
                run = run_pat.format(k=k, s=s)
                p = REPO_ROOT / "results" / "runs" / run / "preds_outer_fold_all.parquet"
                if not p.exists():
                    print(f"[scores] missing {p}")
                    continue
                pr = pd.read_parquet(p, columns=["record", "patient_key", "score", "row"])
                pr["cell"] = pr["record"].map(cell)
                one = DS.sample_cells(pr.assign(row=pr["row"]), {c: 0 for c in PLAN},
                                      seed=int(np.random.default_rng([SEED, k, s]).integers(2**31)))
                for t in DS.TASKS:
                    idx, y = DS.task_rows(one, t, cell_col="sample_cell")
                    if np.bincount(y, minlength=2).min() < 5:
                        continue
                    an.metric(f"score.{t.name}", "auroc", y, one["score"].to_numpy()[idx], n_jobs=n_jobs,
                              model=model_pat.format(k=k), split=f"outer_fold_{k}", seed=s,
                              notes=f"AUROC of the reporting-fold logit of run {run}: {list(t.cells1)} (1) vs "
                                    f"{list(t.cells0)} (0); >0.5 = class 1 scored higher")
    _finish(an, OUT_REPO / "score_shift.json")


# ---------------------------------------------------------------------------
# distances (exploratory)
# ---------------------------------------------------------------------------


def stage_distances(meta: pd.DataFrame, n_per_class: int = 500, n_perm: int = 200) -> None:
    k = 1
    enc = FOLD_ENCODERS["e1"].format(k=k)
    mk = meta[meta["outer_fold"] == k]
    one = DS.sample_cells(mk, {c: 0 for c in PLAN}, seed=SEED)
    rng = np.random.default_rng(SEED)
    out = {"note": "exploratory, not registered (energy distance and MMD are not metrics of src.eval.metrics)",
           "encoder": enc, "fold": k, "n_per_class_max": n_per_class, "n_permutations": n_perm, "rows": []}
    F_all = _lead_mean_cls(enc, one["row"].to_numpy(dtype=np.int64))
    mu, sd = F_all.mean(0), F_all.std(0)
    sd[sd == 0] = 1
    Z = (F_all - mu) / sd
    h = DS.median_bandwidth(Z, seed=SEED)
    pairs = [(t.name, t.cells0, t.cells1) for t in DS.TASKS]
    neg = np.flatnonzero(one["sample_cell"].to_numpy() == "CODE-15%|10.2s|neg")
    rng.shuffle(neg)
    for name, c0, c1 in pairs + [("null_code_neg_long_halves", None, None)]:
        if c0 is None:
            half = min(n_per_class, neg.size // 2)
            a, b = neg[:half], neg[half:2 * half]
        else:
            a = np.flatnonzero(one["sample_cell"].isin(c0).to_numpy())
            b = np.flatnonzero(one["sample_cell"].isin(c1).to_numpy())
            a = rng.choice(a, min(n_per_class, a.size), replace=False)
            b = rng.choice(b, min(n_per_class, b.size), replace=False)
        e, pe = DS.permutation_test(DS.energy_distance, Z[a], Z[b], n_permutations=n_perm, seed=SEED)
        mmd, pm_ = DS.permutation_test(lambda A, B: DS.mmd_rbf(A, B, bandwidth=h), Z[a], Z[b],
                                       n_permutations=n_perm, seed=SEED)
        out["rows"].append({"pair": name, "n0": int(a.size), "n1": int(b.size), "energy": e, "energy_p": pe,
                            "mmd2_rbf": mmd, "mmd_p": pm_, "bandwidth": h})
        print(f"[distances] {name}: energy {e:.4f} (p {pe:.3f}), mmd2 {mmd:.5f} (p {pm_:.3f})")
    (OUT_REPO / "distances.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------
# embed
# ---------------------------------------------------------------------------


def stage_embed(sf: pd.DataFrame) -> None:
    rows = sf["row"].to_numpy(dtype=np.int64)
    cells = sf["sample_cell"].to_numpy()
    rng = np.random.default_rng(SEED)
    n_fit = int(min((cells == c).sum() for c in PLAN if (cells == c).any()))
    fit = np.sort(np.concatenate([rng.choice(np.flatnonzero(cells == c), n_fit, replace=False)
                                  for c in PLAN if (cells == c).any()]))
    out: dict[str, np.ndarray] = {"cells": cells.astype(str), "records": sf["record"].to_numpy().astype(str),
                                  "fit_rows": fit}
    for tag, enc in (("e1", SUBSET_ENCODERS[0]), ("arm_c", SUBSET_ENCODERS[1])):
        X = _lead_mean_cls(enc, rows)
        coords, ev = DS.pca_2d(X, fit_rows=fit, seed=SEED)
        out[f"{tag}_xy"] = coords.astype(np.float32)
        out[f"{tag}_explained"] = ev
        out[f"{tag}_encoder"] = np.array(enc)
    Xr = DS.feature_matrix(sf, DS.RAW_C2ST_FEATURES)
    Xr = np.where(np.isnan(Xr), np.nanmedian(Xr, axis=0), Xr)
    coords, ev = DS.pca_2d(Xr, fit_rows=fit, seed=SEED)
    out["raw_xy"] = coords.astype(np.float32)
    out["raw_explained"] = ev
    np.savez_compressed(OUT_REPO / "embedding.npz", **out)
    print(f"[embed] wrote {OUT_REPO / 'embedding.npz'} (fit on {fit.size} balanced rows)")


# ---------------------------------------------------------------------------
# linepheno: who carries the 120 Hz line (is the sub-chain a phenotype?)
# ---------------------------------------------------------------------------

PHENO_SHARES = ("RBBB", "LBBB", "AF", "1dAVb", "normal_ecg", "near_normal_six")


def _line_scan() -> pd.DataFrame:
    p = OUT_SHARED / "line_scan_10s.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run --stage linescan first")
    lines = pd.read_parquet(p)
    lines = lines[lines["pl120_ratio_db"].notna()].copy()
    lines["line120"] = lines["pl120_ratio_db"] >= LINE120_DB
    lines["line_cell"] = np.where(lines["source"] == "SaMi-Trop", "SaMi-Trop.10.2s",
                                  np.where(lines["label"] == 1, "CODE-15%.10.2s.pos", "CODE-15%.10.2s.neg"))
    return lines


def stage_linepheno(meta: pd.DataFrame, dry_run: bool) -> None:
    """Age, sex and ECG-label mix of the 10.2 s records with and without the strong 120 Hz line, per cell: if the
    line records were a different phenotype, the logit gap of §5.2 could be phenotype rather than acquisition."""
    lines = _line_scan()
    cols = ["record", "age", "sex", *PHENO_SHARES]
    d = lines.merge(meta[cols], on="record", how="left", validate="one_to_one")
    params = {"population": "every 10.2 s CODE-15% and SaMi-Trop record (line_scan_10s.parquet)",
              "line120_db": LINE120_DB, "shares": list(PHENO_SHARES), "bootstrap": "patient cluster, 1000x"}
    an = _analysis("line120_phenotype", params, dry_run=dry_run)
    for cell in LINE_CELLS:
        for flag, tag in ((True, "with120"), (False, "without120")):
            m = (d["line_cell"] == cell) & (d["line120"] == flag)
            g = d.loc[m, "patient_key"]
            key = f"{cell}.{tag}"
            an.describe(f"line.pheno.records.{key}", "count", d.loc[m, "record"])
            an.describe(f"line.pheno.age.{key}", "mean", d.loc[m, "age"].where(d.loc[m, "age"] < 120), groups=g,
                        notes="age as recorded (ages >= 120 dropped)")
            an.describe(f"line.pheno.female.{key}", "share", d.loc[m, "sex"] == "Female", groups=g)
            for c in PHENO_SHARES:
                v = d.loc[m, c]
                if v.notna().sum() == 0:
                    continue  # SaMi-Trop has no six-label annotation
                an.describe(f"line.pheno.{c}.{key}", "share", v, groups=g, notes=f"{c} as recorded")
    _finish(an, OUT_REPO / "line120_phenotype.json")


# ---------------------------------------------------------------------------
# lineframes: the S4C test-cohort analogues with and without the 120 Hz sub-chain
# ---------------------------------------------------------------------------

#: Variants of the duration-aware analogues: every >= 8 s record (reproduces the registered S4C rows), and the
#: same frames with every >= 8 s Brazilian record of the strong-120 Hz sub-chain removed from both classes.
FRAME_VARIANTS = ("all", "noline")
FRAME_EVAL = dict(n_bootstrap=M.N_BOOTSTRAP, ci_permutations=16, point_permutations=10**3)
FRAME_CONTRASTS = (("e1", "arm_c"), ("e1", "anchor"), ("anchor", "arm_c"))
_FR: dict[str, Any] = {}


def _long_line_flags(meta: pd.DataFrame, workers: int) -> pd.Series:
    """``record -> strong 120 Hz line`` for every >= 8 s CODE-15% and SaMi-Trop record: the 10.2 s scan plus a
    scan of the >= 8 s records of other lengths (``line_scan_long_other.parquet``)."""
    scan = pd.read_parquet(OUT_SHARED / "line_scan_10s.parquet", columns=["record", "pl120_ratio_db"])
    other = meta[(meta["duration_s"] >= DS.LONG_SECONDS) & meta["source"].isin(["CODE-15%", "SaMi-Trop"])
                 & ~meta["record"].isin(scan["record"])].reset_index(drop=True)
    p = OUT_SHARED / "line_scan_long_other.parquet"
    if p.exists() and len(pd.read_parquet(p, columns=["record"])) == len(other):
        extra = pd.read_parquet(p)
    else:
        items = list(zip(range(len(other)), other["record"].astype(str)))
        res: list[Optional[dict]] = [None] * len(other)
        with mp.get_context("fork").Pool(workers, initializer=_env) as pool:
            for i, f in pool.imap_unordered(_line_job, items, chunksize=32):
                res[i] = f
        extra = pd.concat([other[["row", "record", "patient_key", "source", "label", "fmt", "outer_fold"]],
                           pd.DataFrame(res)], axis=1)
        extra.to_parquet(p, index=False)
    allv = pd.concat([scan, extra[["record", "pl120_ratio_db"]]], ignore_index=True)
    if allv["pl120_ratio_db"].isna().any():
        raise ValueError(f"{int(allv['pl120_ratio_db'].isna().sum())} >= 8 s record(s) without a 120 Hz ratio")
    return pd.Series((allv["pl120_ratio_db"] >= LINE120_DB).to_numpy(), index=allv["record"].to_numpy())


def _frames_init(meta_path: str, flags: pd.Series) -> None:
    _env()
    from scripts.experiments import backfill_provenance as BP

    _FR["meta"] = pd.read_parquet(meta_path, columns=list(BP._META_READ))
    _FR["flags"] = flags


def _frames_job(job: tuple[str, int, int]) -> tuple[str, int, int, dict, dict]:
    import contextlib
    import io

    from scripts.experiments import backfill_provenance as BP
    from src.compass import cohort_frames as CF

    arm, k, s = job
    run = SCORE_RUNS[arm][1].format(k=k, s=s)
    fold = BP.with_metadata(pd.read_parquet(REPO_ROOT / "results" / "runs" / run / "preds_outer_fold_all.parquet"),
                            _FR["meta"], run)
    out, dropped = {}, {}
    for variant in FRAME_VARIANTS:
        f = fold
        if variant == "noline":
            f, dropped = DS.drop_subchain(fold, _FR["flags"])
        with contextlib.redirect_stdout(io.StringIO()):
            out[variant] = CF.cohort_sets(f, seed=s, n_jobs=1, **FRAME_EVAL)
    return arm, k, s, out, dropped


def stage_lineframes(meta: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """The S4C analogues (``L2_code_hard``, ``L2_sami_hard``, ``T3_test_composite``; src/compass/cohort_frames.py)
    of every reporting-fold run of E1, arm C and the anchor, on every >= 8 s record and with the strong-120 Hz
    sub-chain removed from both classes; fold-clustered paired differences between the recipes."""
    from scripts.experiments.s4c_readout import clustered
    from src.eval import registry as R

    flags = _long_line_flags(meta, workers)
    jobs = [(arm, k, s) for arm in SCORE_RUNS for k in FOLDS for s in PROBE_SEEDS
            if (REPO_ROOT / "results" / "runs" / SCORE_RUNS[arm][1].format(k=k, s=s)
                / "preds_outer_fold_all.parquet").exists()]
    t0 = time.time()
    results: dict[tuple[str, int, int], dict] = {}
    drops: dict[int, dict] = {}
    with mp.get_context("fork").Pool(workers, initializer=_frames_init, initargs=(str(METADATA), flags)) as pool:
        for n, (arm, k, s, out, dropped) in enumerate(pool.imap_unordered(_frames_job, jobs), start=1):
            results[(arm, k, s)] = out
            drops[k] = dropped
            print(f"[lineframes] {n}/{len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    params = {"frames": "src/compass/cohort_frames.py cohort_sets (S4C analogues)", "variants": list(FRAME_VARIANTS),
              "line120_db": LINE120_DB, "eval": FRAME_EVAL, "runs": SCORE_RUNS, "folds": FOLDS,
              "head_seeds": PROBE_SEEDS, "flags": "line_scan_10s.parquet + line_scan_long_other.parquet",
              "noline": "every >= 8 s CODE-15% / SaMi-Trop record with a >= 30 dB 120 Hz line removed from both classes"}
    an = _analysis("line120_frames", params, dry_run=dry_run)
    # how many records the sub-chain filter removes, per fold and class (a corpus count)
    for k in FOLDS:
        mk = meta[(meta["outer_fold"] == k) & (meta["duration_s"] >= DS.LONG_SECONDS)
                  & meta["source"].isin(["CODE-15%", "SaMi-Trop"])]
        fl = mk["record"].map(flags).astype(bool)
        for (src, lab), m in mk.groupby(["source", "label"]).groups.items():
            an.describe(f"line.frame.dropped.{src}.{DS.label_token(int(lab))}", "count", fl.loc[m],
                        split=f"outer_fold_{k}", notes=">= 8 s records of the reporting fold carrying the line "
                                                       "(removed in the noline variant)")
    registered = {}
    for r in R.read():
        if r["eval_set"] in ("L2_code_hard", "L2_sami_hard", "T3_test_composite") and r["metric"] == "tpr_at_5":
            registered[(r["run_id"], r["eval_set"])] = r["value"]
    repro = []
    for (arm, k, s), out in sorted(results.items()):
        model, run = SCORE_RUNS[arm][0].format(k=k), SCORE_RUNS[arm][1].format(k=k, s=s)
        for variant, sets in out.items():
            for es, scalars in sets.items():
                for sc in scalars:
                    an.scalar(f"line.frame.{es}.{variant}", sc.metric, sc.value, ci=(sc.ci_low, sc.ci_high),
                              n_pos=sc.n_pos, n_total=sc.n_total, model=model, split=f"outer_fold_{k}", seed=s,
                              notes=f"run {run}; variant {variant}; {sc.notes}")
                    if variant == "all" and sc.metric == "tpr_at_5" and (run, es) in registered:
                        repro.append(abs(sc.value - registered[(run, es)]))
    _finish(an, OUT_REPO / "line120_frames.json")
    # fold-clustered paired differences (mean over head seeds per fold, t interval over folds), as 12 §6.2
    summary: dict[str, Any] = {
        "note": "computed by stage lineframes from the per-run values registered in analysis_shift_line120_frames "
                "(eval_set S9.shift:line.frame.<set>.<variant>, metric tpr_at_5); a difference of registered "
                "rows, paired by (outer fold, head seed), averaged over seeds per fold, t interval over folds "
                "(scripts/experiments/s4c_readout.py clustered)",
        "reproduction_max_abs_diff_all_vs_registered": float(max(repro)) if repro else None,
        "n_reproduced": len(repro), "levels": {}, "differences": {}}
    for es in ("L2_code_hard", "L2_sami_hard", "T3_test_composite"):
        for variant in FRAME_VARIANTS:
            val = {(arm, k, s): next((sc.value for sc in out[variant].get(es, []) if sc.metric == "tpr_at_5"), None)
                   for (arm, k, s), out in results.items()}
            for arm in SCORE_RUNS:
                v = [x for (a, _, _), x in val.items() if a == arm and x is not None]
                summary["levels"][f"{es}.{variant}.{arm}"] = {"mean": float(np.mean(v)) if v else None, "n": len(v)}
            for a, b in FRAME_CONTRASTS:
                per_fold = {}
                for k in FOLDS:
                    dd = [val[(a, k, s)] - val[(b, k, s)] for s in PROBE_SEEDS
                          if val.get((a, k, s)) is not None and val.get((b, k, s)) is not None]
                    if dd:
                        per_fold[k] = float(np.mean(dd))
                summary["differences"][f"{es}.{variant}.{a}_minus_{b}"] = clustered(per_fold)
    (OUT_REPO / "line120_frames_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[lineframes] reproduction of registered rows: max |diff| {summary['reproduction_max_abs_diff_all_vs_registered']}"
          f" over {len(repro)} values")


# ---------------------------------------------------------------------------
# notch: the intervention -- remove the line, re-embed, re-score
# ---------------------------------------------------------------------------

_NW: dict[str, Any] = {}


def notch_records(meta: pd.DataFrame) -> pd.DataFrame:
    """Records of the intervention: every 10.2 s record of the three line cells, except the CODE-15% negatives
    without the line, of which NOTCH_NEG_CONTROL_PER_FOLD per reporting fold are drawn (seeded)."""
    lines = _line_scan()
    keep = ~((lines["line_cell"] == "CODE-15%.10.2s.neg") & ~lines["line120"])
    parts = [lines[keep]]
    ctrl = lines[~keep]
    for k in FOLDS:
        c = ctrl[ctrl["outer_fold"] == k]
        rng = np.random.default_rng([SEED, 120, k])
        parts.append(c.iloc[np.sort(rng.choice(len(c), min(NOTCH_NEG_CONTROL_PER_FOLD, len(c)), replace=False))])
    d = pd.concat(parts).sort_values("row").reset_index(drop=True)
    return d


def _notch_init(cache: str, n: int, variants: list[str]) -> None:
    from threadpoolctl import threadpool_limits

    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _NW["limits"] = threadpool_limits(limits=1)
    _NW["variants"] = list(variants)
    _NW["cache"] = np.memmap(cache, dtype=np.float32, mode="r", shape=(n, DS.PRE_LEN, 12))


def _notch_job(item: tuple[int, int, str]) -> tuple[int, Optional[dict], Optional[str]]:
    from src.compass import p1_runner as P1
    from src.data import signals as S

    i, row, record = item
    try:
        x, fs = P1.load_raw(WFDB_ROOT, record)
        out: dict[str, Any] = {"repro": float(np.abs(S.preprocess_array(x, fs) - _NW["cache"][row]).max())}
        for v in _NW["variants"]:
            y = DS.notch_lines(x, fs, DS.NOTCH_SETS[v])
            out[v] = (S.preprocess_array(y, fs), DS.line_features(y, fs))
        return i, out, None
    except Exception as e:  # noqa: BLE001 -- reported and counted by the parent
        return i, None, f"{type(e).__name__}: {e}"


def _encode_rows(encoder, x: np.ndarray, batch: int = 64) -> np.ndarray:
    import torch

    from src.models.anchor import encode

    out = np.empty((x.shape[0], 12, 768), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, x.shape[0], batch):
            out[a: a + batch] = encode(encoder, torch.from_numpy(np.ascontiguousarray(x[a: a + batch])),
                                       batch_leads=True)["cls"].float().numpy()
    return out


def _notch_params() -> dict[str, Any]:
    """Parameters of run ``analysis_shift_line120_notch`` (stages ``notch`` and ``notchprobe``; one config)."""
    return {"records": "notch_records(): every 10.2 s record of the three line cells except CODE-15% negatives "
                       f"without the line ({NOTCH_NEG_CONTROL_PER_FOLD} per fold, seeded)", "seed": SEED,
            "notch_sets": DS.NOTCH_SETS, "notch_q": DS.NOTCH_Q, "notch": "src/compass/dataset_shift.py notch_lines "
            "on the raw record at its native rate, then src/data/signals.py preprocess_array (anchor_v1)",
            "line120_db": LINE120_DB, "encoders": FOLD_ENCODERS, "runs": SCORE_RUNS, "folds": FOLDS,
            "head_seeds": PROBE_SEEDS, "probe": "c2st_scores on lead-mean CLS of anchor_good_disco, one record "
                                                "per patient per cell", "n_splits": N_SPLITS, "Cs": CS}


def stage_notch(meta: pd.DataFrame, dry_run: bool, workers: int, threads: int, variants: tuple[str, ...]) -> None:
    """Remove the 120 Hz line (``n120``) or every mains line of the 10.2 s chain (``mains``) from the raw record,
    re-run the anchor pipeline, re-embed with the frozen fold encoders and the anchor, re-score with every
    reporting-fold head, and compare with the original logits (saved predictions) of the same records."""
    import torch

    from src.compass import p1_runner as P1
    from src.data.features import open_features
    from src.models import anchor as A
    from src.train.head import predict_head

    d = notch_records(meta)
    n_meta = int(len(meta))
    print(f"[notch] {len(d)} records: " + ", ".join(f"{c} {int(((d['line_cell'] == c) & d['line120']).sum())} line / "
                                                    f"{int(((d['line_cell'] == c) & ~d['line120']).sum())} no line"
                                                    for c in LINE_CELLS), flush=True)
    for v in variants:
        (NOTCH_DIR / v).mkdir(parents=True, exist_ok=True)
    pre_path = {v: NOTCH_DIR / v / "preprocessed.npy" for v in variants}
    post_path = NOTCH_DIR / "post_line_ratios.parquet"
    need_pre = [v for v in variants if not (pre_path[v].exists()
                                            and np.load(pre_path[v], mmap_mode="r").shape[0] == len(d))]
    if need_pre:
        pre = {v: np.zeros((len(d), DS.PRE_LEN, 12), dtype=np.float32) for v in need_pre}
        post = {v: [None] * len(d) for v in need_pre}
        repro = np.full(len(d), np.nan)
        errors = []
        items = list(zip(range(len(d)), d["row"].astype(int), d["record"].astype(str)))
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, initializer=_notch_init,
                                         initargs=(str(SIGNAL_CACHE), n_meta, need_pre)) as pool:
            for n, (i, out, err) in enumerate(pool.imap_unordered(_notch_job, items, chunksize=8), start=1):
                if err is not None:
                    errors.append((items[i][2], err))
                    continue
                repro[i] = out["repro"]
                for v in need_pre:
                    pre[v][i], post[v][i] = out[v]
                if n % 500 == 0:
                    print(f"[notch] preprocessed {n}/{len(items)} in {time.time() - t0:.0f}s", flush=True)
        if errors:
            raise RuntimeError(f"{len(errors)} record(s) failed, e.g. {errors[0]}")
        print(f"[notch] un-notched preprocessing reproduces the cache: max |diff| {np.nanmax(repro):.3g}", flush=True)
        if np.nanmax(repro) > 1e-5:
            raise RuntimeError("preprocess_array does not reproduce the signal cache; the comparison would be invalid")
        old = pd.read_parquet(post_path) if post_path.exists() else pd.DataFrame({"record": d["record"]})
        old = old.set_index("record").reindex(d["record"])
        for v in need_pre:
            np.save(pre_path[v], pre[v])
            pf = pd.DataFrame(post[v])
            for c in pf.columns:
                old[f"{v}_{c}"] = pf[c].to_numpy()
        old["repro_max_abs"] = repro
        old.reset_index().to_parquet(post_path, index=False)
    post = pd.read_parquet(post_path).set_index("record").reindex(d["record"])

    torch.set_num_threads(int(threads))
    anchor = None
    logits: list[pd.DataFrame] = []
    for k in FOLDS:
        ik = np.flatnonzero(d["outer_fold"].to_numpy() == k)
        if ik.size == 0:
            continue
        for arm, pat in FOLD_ENCODERS.items():
            enc_id = pat.format(k=k)
            enc = None
            feats: dict[str, np.ndarray] = {}
            for v in variants:
                fp = NOTCH_DIR / v / f"cls_{enc_id}_f{k}.npy"
                if fp.exists() and np.load(fp, mmap_mode="r").shape[0] == ik.size:
                    feats[v] = np.load(fp)
                    continue
                if enc is None:
                    if arm == "anchor":
                        anchor = anchor if anchor is not None else A.load_anchor_encoder(device="cpu", verify=True)
                        enc = anchor
                    else:
                        ckpt = REPO_ROOT / "results" / "runs" / enc_id / "encoder.pt"
                        want = open_features(enc_id)["meta"].get("sha256")
                        if want and A.sha256_of_file(ckpt) != want:
                            raise RuntimeError(f"{ckpt} does not match the feature cache's encoder sha256")
                        enc = A.load_encoder_from_file(ckpt, device="cpu")
                t0 = time.time()
                x = np.load(pre_path[v], mmap_mode="r")[ik]
                feats[v] = _encode_rows(enc, x)
                np.save(fp, feats[v])
                print(f"[notch] fold {k} {arm} {v}: {ik.size} records in {time.time() - t0:.0f}s", flush=True)
            for s in PROBE_SEEDS:
                run = SCORE_RUNS[arm][1].format(k=k, s=s)
                rd = REPO_ROOT / "results" / "runs" / run
                head, _ = P1.load_head(rd)
                sc = pd.read_parquet(rd / "preds_outer_fold_all.parquet", columns=["record", "score"]) \
                    .set_index("record")["score"]
                frame = d.iloc[ik][["record", "patient_key", "line_cell", "line120", "outer_fold"]].copy()
                frame["arm"], frame["fold"], frame["seed"], frame["run"] = arm, k, s, run
                frame["logit_none"] = frame["record"].map(sc).to_numpy(dtype=np.float64)
                for v in variants:
                    frame[f"logit_{v}"] = predict_head(head, feats[v]).astype(np.float64)
                logits.append(frame)
            del enc
    L = pd.concat(logits, ignore_index=True)
    L.to_parquet(NOTCH_DIR / "logits.parquet", index=False)

    params = _notch_params()
    an = _analysis("line120_notch", params, dry_run=dry_run)
    nj = min(workers, 8)  # bootstrap processes (joblib loky: spawned, safe after torch); values do not depend on it
    # manipulation check: what is left of the line after the notch (corpus statistic of the notched records)
    for c in LINE_CELLS:
        m = ((d["line_cell"] == c) & d["line120"]).to_numpy()
        g = d.loc[m, "patient_key"]
        an.describe(f"notch.none.pl120_ratio_db.{c}.line", "median", d.loc[m, "pl120_ratio_db"], groups=g)
        for v in variants:
            r = post[f"{v}_pl120_ratio_db"].to_numpy()[m]
            an.describe(f"notch.{v}.post_pl120_ratio_db.{c}.line", "median", r, groups=g,
                        notes="120 Hz line ratio of the notched raw record (line records)")
            an.describe(f"notch.{v}.post_line120.{c}.line", "share", pd.Series(r >= LINE120_DB), groups=g,
                        notes=f"line records still >= {LINE120_DB:g} dB after the notch")
    # the trained recipes' logit, per fold and head seed
    for (arm, k, s), F in L.groupby(["arm", "fold", "seed"]):
        model = SCORE_RUNS[arm][0].format(k=k)
        kw = dict(model=model, split=f"outer_fold_{k}", seed=int(s))
        run = SCORE_RUNS[arm][1].format(k=k, s=s)
        for c in LINE_CELLS:
            Fc = F[F["line_cell"] == c]
            y = Fc["line120"].to_numpy(dtype=np.float64)
            if y.sum() >= 3 and (1 - y).sum() >= 3:
                for v in ("none",) + tuple(variants):
                    an.metric(f"notch.{v}.score_auroc.{c}", "auroc", y, Fc[f"logit_{v}"].to_numpy(), **kw, n_jobs=nj,
                              notes=f"logit of {run} on {'original' if v == 'none' else v + '-notched'} records: "
                                    f"line (1) vs no line (0) within {c}; intervention record sample")
            for v in variants:
                for flag, tag in ((True, "line"), (False, "noline")):
                    m = Fc["line120"].to_numpy() == flag
                    if m.sum() >= 3:
                        an.describe(f"notch.{v}.logit_shift.{c}.{tag}", "mean",
                                    Fc.loc[m, f"logit_{v}"] - Fc.loc[m, "logit_none"],
                                    groups=Fc.loc[m, "patient_key"], **kw,
                                    notes=f"mean change of the logit of {run} when the record is {v}-notched")
        neg = F[(F["line_cell"] == "CODE-15%.10.2s.neg") & ~F["line120"]]
        for flag, tag in ((True, "with120"), (False, "without120")):
            pos = F[(F["line_cell"] == "SaMi-Trop.10.2s") & (F["line120"] == flag)]
            if len(pos) < 5 or len(neg) < 5:
                continue
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            for v in ("none",) + tuple(variants):
                an.metric(f"notch.{v}.sami_vs_codeneg_ctrl.{tag}", "auroc", y,
                          np.r_[pos[f"logit_{v}"].to_numpy(), neg[f"logit_{v}"].to_numpy()], **kw, n_jobs=nj,
                          notes=f"logit of {run}: 10.2 s SaMi-Trop records {tag} the line (1) vs the sampled 10.2 s "
                                f"CODE-15% negatives without it (0), both {'original' if v == 'none' else v + '-notched'}")
    _finish(an, OUT_REPO / "line120_notch.json")


def stage_notchprobe(meta: pd.DataFrame, dry_run: bool, workers: int) -> None:
    """Can a probe on the frozen anchor encoder still find the sub-chain once the line is notched out? Within each
    line cell, a two-sample test line vs no line on the lead-mean CLS of the original records (feature cache) and
    of the notched records (stage ``notch``'s features). Run in its own process (no torch thread pool: the probes
    fork). Registered in run ``analysis_shift_line120_notch`` with the notch stage's configuration."""
    from src.data.features import open_features

    d = notch_records(meta)
    anchor_id = FOLD_ENCODERS["anchor"]
    rows = d["row"].to_numpy(dtype=np.int64)
    if not np.all(np.diff(rows) > 0):
        raise AssertionError("notch_records() must be sorted by row")
    feats_all: dict[str, np.ndarray] = {"none": DS.lead_mean(np.asarray(open_features(anchor_id)["cls"][rows]))}
    for v in DS.NOTCH_SETS:
        Fv = np.full((len(d), 768), np.nan)
        for k in FOLDS:
            ik = np.flatnonzero(d["outer_fold"].to_numpy() == k)
            fp = NOTCH_DIR / v / f"cls_{anchor_id}_f{k}.npy"
            if ik.size and fp.exists():
                Fv[ik] = DS.lead_mean(np.load(fp))
        if np.isfinite(Fv).all():
            feats_all[v] = Fv
    payload, jobs, meta_jobs = {}, [], {}
    for c in LINE_CELLS:
        m = np.flatnonzero((d["line_cell"] == c).to_numpy())
        rng = np.random.default_rng([SEED, 121])
        perm = m[rng.permutation(m.size)]
        _, first = np.unique(d["patient_key"].to_numpy()[perm], return_index=True)
        idx = np.sort(perm[first])
        y = d["line120"].to_numpy(dtype=np.int64)[idx]
        if np.bincount(y, minlength=2).min() < N_SPLITS:
            continue
        for v, F in feats_all.items():
            key = f"{c}|{v}"
            payload[key] = (F[idx], y, d["patient_key"].to_numpy()[idx], "logistic")
            jobs += [(key, s) for s in PROBE_SEEDS]
            meta_jobs[key] = (c, v, y)
    scores = _run_jobs(payload, jobs, workers)
    an = _analysis("line120_notch", _notch_params(), dry_run=dry_run)
    for (key, s), sc in sorted(scores.items()):
        c, v, y = meta_jobs[key]
        an.metric(f"notch.{v}.probe.{c}", "auroc", y, sc, model=anchor_id, split="all", seed=s,
                  notes=f"two-sample test line (1) vs no line (0) within {c} on frozen {anchor_id} lead-mean CLS of "
                        f"{'original' if v == 'none' else v + '-notched'} records; one record per patient; CV seed {s}")
    _finish(an, OUT_REPO / "line120_notch_probe.json")


# ---------------------------------------------------------------------------
# report: registry-backed tables for the research note
# ---------------------------------------------------------------------------


def _fmt_v(v: Optional[float], pct: bool = False, nd: int = 3) -> str:
    if v is None:
        return "--"
    return f"{100 * v:.1f}" if pct else f"{v:.{nd}f}"


def _cell_txt(r: Optional[dict], pct: bool = False, nd: int = 3) -> str:
    if r is None:
        return "not registered"
    s = _fmt_v(r["value"], pct, nd)
    if r.get("ci_low") is not None:
        s += f" [{_fmt_v(r['ci_low'], pct, nd)}, {_fmt_v(r['ci_high'], pct, nd)}]"
    return s


def stage_report() -> Path:
    """``results/experiments/dataset_shift/summary.md``: every S9.shift table, read back from the registry."""
    from scripts.experiments.register_analysis import read_rows

    rows = read_rows(stream=STREAM)
    idx: dict[tuple, dict] = {}
    for r in rows:
        idx[(r["eval_set"].split(":", 1)[1], r["metric"], r["model"], r["split"], int(r["seed"]))] = r

    def g(key, metric, model="dataset", split="all", seed=0):
        return idx.get((key, metric, model, split, seed))

    def pooled(key, metric, models, split_prefix=None):
        vals = [r["value"] for (k, m, mo, sp, _), r in idx.items()
                if k == key and m == metric and mo in models and (split_prefix is None or sp.startswith(split_prefix))]
        if not vals:
            return "not registered"
        return f"{np.mean(vals):.3f} [{min(vals):.3f}, {max(vals):.3f}] (n={len(vals)})"

    def seeds(key, metric, model=SUMMARY_PROBE_MODEL, split="all"):
        """Mean over the probe seeds, with the mean of their 95% limits (one row per seed)."""
        rr = [r for (k, m, mo, sp, _), r in idx.items() if k == key and m == metric and mo == model and sp == split]
        if not rr:
            return "not registered"
        v = np.mean([r["value"] for r in rr])
        lo = [r["ci_low"] for r in rr if r.get("ci_low") is not None]
        hi = [r["ci_high"] for r in rr if r.get("ci_high") is not None]
        ci = f" [{np.mean(lo):.3f}, {np.mean(hi):.3f}]" if len(lo) == len(rr) and len(hi) == len(rr) else ""
        return f"{v:.3f}{ci} (n={len(rr)} seeds)"

    L: list[str] = []
    L += ["# S9.shift -- registry-backed summary tables", "",
          "Generated by `python -m scripts.experiments.dataset_shift --stage report` from `results/registry.jsonl` "
          "(stream S9.shift, newest config only). Every cell gives the registry `value [ci_low, ci_high]`; the "
          "eval_set is `S9.shift:<key>` with the key shown in each table's header or first column. Do not edit "
          "by hand.", ""]
    groups = (("CODE-15% neg.", "CODE-15%.neg"), ("CODE-15% pos.", "CODE-15%.pos"), ("CODE-15% all", "CODE-15%.all"),
              ("SaMi-Trop", "SaMi-Trop.all"), ("PTB-XL", "PTB-XL.all"), ("All", "all.all"))
    L += ["## 1. Cohort profile (`profile.<quantity>.<cohort>.<label>`; model `dataset`)", "",
          "| quantity (metric) | " + " | ".join(gname for gname, _ in groups) + " |",
          "|---|" + "---|" * len(groups)]
    quantities = [("records", "count", False, 0), ("patients", "count", False, 0),
                  ("records_per_patient", "mean", False, 2), ("multi_record_patients", "share", True, 1),
                  ("age", "mean", False, 1), ("age", "sd", False, 1), ("age", "median", False, 0),
                  ("age", "q25", False, 0), ("age", "q75", False, 0), ("age_clip90", "mean", False, 1),
                  ("age_over_89", "share", True, 1), ("female", "share", True, 1),
                  ("format_7.3s", "share", True, 1), ("format_10.2s", "share", True, 1),
                  ("format_other", "share", True, 1), ("format_10s", "share", True, 1), ("long", "share", True, 1),
                  ("RBBB", "share", True, 1), ("LBBB", "share", True, 1), ("1dAVb", "share", True, 1),
                  ("SB", "share", True, 1), ("ST", "share", True, 1), ("AF", "share", True, 1),
                  ("normal_ecg", "share", True, 1), ("near_normal_six", "share", True, 1)]
    for q, metric, pct, nd in quantities:
        cells = []
        for _, gk in groups:
            r = g(f"profile.{q}.{gk}", metric)
            if metric == "count":
                cells.append("--" if r is None else f"{int(r['value']):,}")
            else:
                cells.append("--" if r is None else _cell_txt(r, pct, nd))
        L.append(f"| {q} ({metric}{', %' if pct else ''}) | " + " | ".join(cells) + " |")
    L += ["", "Prevalence (any-positive, % of records): " + "; ".join(
        f"{c}: {_cell_txt(g(f'profile.prevalence.{c}', 'share'), True, 2)}" for c in DS.SOURCES + ("all",)),
        "", "Exam-level label prevalence (%): " + "; ".join(
        f"{c}: {_cell_txt(g(f'profile.prevalence_exam.{c}', 'share'), True, 2)}" for c in DS.SOURCES + ("all",)),
        "", "CODE-15% prevalence by age band and sex (`profile.prevalence_by_age_sex.CODE-15%.<band>.<sex>`, %):", "",
        "| age band | Female | Male | both |", "|---|---|---|---|"]
    for band in DS.AGE_BANDS:
        L.append(f"| {band} | " + " | ".join(_cell_txt(g(f"profile.prevalence_by_age_sex.CODE-15%.{band}.{s}", "share"),
                                                       True, 2) for s in DS.SEXES)
                 + f" | {_cell_txt(g(f'profile.prevalence_by_age.CODE-15%.{band}', 'share'), True, 2)} |")
    L += ["", "CODE-15% format strata (`strata.*`, % unless stated):", "",
          "| stratum | 7.3 s | 10.2 s |", "|---|---|---|"]
    for band in DS.AGE_BANDS:
        L.append(f"| prevalence, age {band} | " + " | ".join(
            _cell_txt(g(f"strata.prevalence.CODE-15%.{f}.{band}", "share"), True, 2) for f in ("7.3s", "10.2s")) + " |")
    for sex in DS.SEXES:
        L.append(f"| prevalence, {sex} | " + " | ".join(
            _cell_txt(g(f"strata.prevalence.CODE-15%.{f}.{sex}", "share"), True, 2) for f in ("7.3s", "10.2s")) + " |")
    for lab in ("neg", "pos"):
        L.append(f"| age, {lab} (mean, years) | " + " | ".join(
            _cell_txt(g(f"strata.age.CODE-15%.{f}.{lab}", "mean"), False, 1) for f in ("7.3s", "10.2s")) + " |")
        for col in ("female", "RBBB", "LBBB", "AF", "normal_ecg", "near_normal_six"):
            L.append(f"| {col}, {lab} | " + " | ".join(
                _cell_txt(g(f"strata.{col}.CODE-15%.{f}.{lab}", "share"), True, 1) for f in ("7.3s", "10.2s")) + " |")
    L += ["", "## 2. Acquisition cells and the label (`acq.*`)", "", "| key | metric | value [95% CI] | n |",
          "|---|---|---|---|"]
    for r in sorted((r for r in rows if r["eval_set"].startswith("S9.shift:acq.")), key=lambda r: r["eval_set"]):
        key = r["eval_set"].split(":", 1)[1]
        pct = r["metric"] == "share"
        val = f"{int(r['value']):,}" if r["metric"] == "count" else _cell_txt(r, pct, 2 if pct else 3)
        L.append(f"| `{key}` | {r['metric']}{' (%)' if pct else ''} | {val} | {r.get('n_total')} |")
    # fingerprints
    cells = [c for c in PLAN]
    order = ["CODE-15%|7.3s|neg", "CODE-15%|10.2s|neg", "CODE-15%|7.3s|pos", "CODE-15%|10.2s|pos",
             "SaMi-Trop|7.3s", "SaMi-Trop|10.2s", "PTB-XL|10s"]
    cells = [c for c in order if c in cells]
    cks = [DS.cell_key(c.split("|")[0], c.split("|")[1],
                       1 if c.endswith("|pos") else (0 if c.endswith("|neg") else None)) for c in cells]
    L += ["", "## 3. Signal fingerprints (`fp.<feature>.<cell>`; median [q25, q75] over records)", "",
          "| feature | " + " | ".join(cks) + " |", "|---|" + "---|" * len(cks)]
    L.append("| n records | " + " | ".join(
        "--" if g(f"fp.n.{ck}", "count") is None else str(int(g(f"fp.n.{ck}", "count")["value"])) for ck in cks) + " |")
    for feat in FINGERPRINT_FEATURES:
        vals = []
        for ck in cks:
            md, q1, q3 = (g(f"fp.{feat}.{ck}", s) for s in ("median", "q25", "q75"))
            vals.append("--" if md is None else f"{md['value']:.4g} [{q1['value']:.3g}, {q3['value']:.3g}]")
        L.append(f"| {feat} | " + " | ".join(vals) + " |")
    for ind in ("notch60", "line120", "rr_ok"):
        L.append(f"| share {ind} (%) | " + " | ".join(_cell_txt(g(f"fp.{ind}.{ck}", "share"), True, 1) for ck in cks)
                 + " |")
    # c2st
    tasks = [t.name for t in DS.TASKS]
    L += ["", "## 4. Classifier two-sample tests (`c2st.<task>.<view>`, AUROC)", "",
          f"Summary views on the signal subset (model `{SUMMARY_PROBE_MODEL}`; mean over 3 probe seeds "
          "[mean of the seeds' 95% limits]):", "",
          "| task | raw | raw_device | raw_physio | pre |", "|---|---|---|---|---|"]
    for t in tasks:
        L.append(f"| {t} | " + " | ".join(seeds(f"c2st.{t}.{v}", "auroc") for v in
                                          ("raw", "raw_device", "raw_physio", "pre")) + " |")
    L += ["", "Frozen encoders on the signal subset (`c2st.<task>.cls`, split `all`; mean [min, max] over 3 CV seeds):",
          "", "| task | " + " | ".join(SUBSET_ENCODERS) + " |", "|---|" + "---|" * len(SUBSET_ENCODERS)]
    for t in tasks:
        L.append(f"| {t} | " + " | ".join(pooled(f"c2st.{t}.cls", "auroc", {e}, "all") for e in SUBSET_ENCODERS)
                 + " |")
    fold_models = {arm: {pat.format(k=k) for k in FOLDS} for arm, pat in FOLD_ENCODERS.items()}
    L += ["", "Fold encoders on their held-out reporting fold (`c2st.<task>.cls`, splits `outer_fold_<k>`; "
          "mean [min, max] over 5 folds x 3 probe seeds):", "",
          "| task | " + " | ".join(FOLD_ENCODERS) + " |", "|---|" + "---|" * len(FOLD_ENCODERS)]
    for t in tasks:
        L.append(f"| {t} | " + " | ".join(pooled(f"c2st.{t}.cls", "auroc", fold_models[a], "outer_fold_")
                                          for a in FOLD_ENCODERS) + " |")
    gkeys = sorted({r["eval_set"].split(":", 1)[1] for r in rows if r["eval_set"].startswith("S9.shift:groups.")})
    if gkeys:
        L += ["", f"Raw-summary feature groups (`groups.<task>.<group>`, AUROC, model `{SUMMARY_PROBE_MODEL}`; "
              "mean over 3 probe seeds [mean of the seeds' 95% limits]):", "",
              "| task | " + " | ".join(FEATURE_GROUPS) + " |", "|---|" + "---|" * len(FEATURE_GROUPS)]
        for t in GROUP_TASKS:
            L.append(f"| {t} | " + " | ".join(seeds(f"groups.{t}.{gn}", "auroc") for gn in FEATURE_GROUPS) + " |")
    # device
    dev_keys = sorted({r["eval_set"].split(":", 1)[1].rsplit(".", 1)[0] for r in rows
                       if r["eval_set"].startswith("S9.shift:device.")})
    if dev_keys:
        L += ["", "## 5. Device contrasts (`device.<task>.<view>`, AUROC)", "",
              "| task | pre | pre_noline | raw_noline | " + " | ".join(DEVICE_ENCODERS) + " |",
              "|---|---|---|---|" + "---|" * len(DEVICE_ENCODERS)]
        for dk in dev_keys:
            L.append(f"| {dk.split('.', 1)[1]} | "
                     + " | ".join(seeds(f"{dk}.{v}", "auroc") for v in DEVICE_VIEWS)
                     + " | " + " | ".join(pooled(f"{dk}.cls", "auroc", {e}, "all") for e in DEVICE_ENCODERS) + " |")
    # 120 Hz sub-chain over every 10.2 s record
    if any(r["eval_set"].startswith("S9.shift:line.") for r in rows):
        L += ["", "## 5b. The strong-120 Hz-line sub-chain over every 10.2 s record (`line.*`)", "",
              "| key | metric | value [95% CI] |", "|---|---|---|"]
        base = ("S9.shift:line.share120", "S9.shift:line.n120", "S9.shift:line.prevalence", "S9.shift:line.unreadable")
        for r in sorted((r for r in rows if r["eval_set"].startswith(base) and r["model"] == "dataset"),
                        key=lambda r: r["eval_set"]):
            key = r["eval_set"].split(":", 1)[1]
            val = f"{int(r['value']):,}" if r["metric"] == "count" else _cell_txt(r, True, 2)
            L.append(f"| `{key}` | {r['metric']}{' (%)' if r['metric'] == 'share' else ''} | {val} |")
        all_models = {arm: {mp.format(k=k) for k in FOLDS} for arm, (mp, _) in SCORE_RUNS.items()}
        L += ["", "Recipes' reporting-fold logit (AUROC; mean [min, max] over 5 folds x 3 head seeds):", "",
              "| key | " + " | ".join(SCORE_RUNS) + " |", "|---|" + "---|" * len(SCORE_RUNS)]
        lkeys = sorted({r["eval_set"].split(":", 1)[1] for r in rows
                        if r["eval_set"].startswith(("S9.shift:line.score_auroc", "S9.shift:line.sami_vs_codeneg"))
                        and r["model"] != "dataset"})
        for lk_ in lkeys:
            L.append(f"| `{lk_}` | " + " | ".join(pooled(lk_, "auroc", all_models[a], "outer_fold_")
                                                 for a in SCORE_RUNS) + " |")
    all_models = {arm: {mp.format(k=k) for k in FOLDS} for arm, (mp, _) in SCORE_RUNS.items()}
    # phenotype of the line records
    if any(r["eval_set"].startswith("S9.shift:line.pheno.") for r in rows):
        L += ["", "## 5c. Who carries the 120 Hz line (`line.pheno.<quantity>.<cell>.<with|without>120`)", "",
              "| quantity | " + " | ".join(f"{c} {t}" for c in LINE_CELLS for t in ("with", "without")) + " |",
              "|---|" + "---|" * (2 * len(LINE_CELLS))]
        for q, metric, pct, nd in (("records", "count", False, 0), ("age", "mean", False, 1),
                                   ("female", "share", True, 1), *((c, "share", True, 1) for c in PHENO_SHARES)):
            cells = []
            for c in LINE_CELLS:
                for t in ("with120", "without120"):
                    r = g(f"line.pheno.{q}.{c}.{t}", metric)
                    cells.append("--" if r is None else (f"{int(r['value']):,}" if metric == "count"
                                                         else _cell_txt(r, pct, nd)))
            L.append(f"| {q} ({metric}{', %' if pct else ''}) | " + " | ".join(cells) + " |")
    # the S4C analogues with and without the sub-chain
    if any(r["eval_set"].startswith("S9.shift:line.frame.") for r in rows):
        L += ["", "## 5d. S4C test-cohort analogues with and without the 120 Hz sub-chain "
              "(`line.frame.<set>.<all|noline>`, TPR@5% = Challenge score; mean [min, max] over 5 folds x 3 head "
              "seeds)", "", "| set | " + " | ".join(SCORE_RUNS) + " |", "|---|" + "---|" * len(SCORE_RUNS)]
        for es in ("L2_code_hard", "L2_sami_hard", "T3_test_composite"):
            for variant in FRAME_VARIANTS:
                key = f"line.frame.{es}.{variant}"
                L.append(f"| `{key}` | " + " | ".join(pooled(key, "tpr_at_5", all_models[a], "outer_fold_")
                                                     for a in SCORE_RUNS) + " |")
        sp = OUT_REPO / "line120_frames_summary.json"
        if sp.exists():
            j = json.loads(sp.read_text())
            L += ["", f"Fold-clustered paired differences (`line120_frames_summary.json`; {j['note']}; registered "
                      f"'all' values reproduce the S4C rows to {j.get('reproduction_max_abs_diff_all_vs_registered')}):",
                  "", "| difference | mean | 95% CI (t, 5 folds) | folds > 0 |", "|---|---|---|---|"]
            for name, c in j["differences"].items():
                ci = c.get("ci95")
                L.append(f"| `{name}` | {c.get('mean', float('nan')):+.3f} | "
                         + (f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "--") + f" | {c.get('n_positive_folds')}/"
                         f"{c.get('n_folds')} |")
    # the notch intervention
    if any(r["eval_set"].startswith("S9.shift:notch.") for r in rows):
        L += ["", "## 5e. Intervention: the line notched out of the raw record (`notch.<variant>.*`)", "",
              "Manipulation check (line records; median 120 Hz line ratio in dB, and share still >= 30 dB):", "",
              "| cell | before | " + " | ".join(f"after {v} | still >= 30 dB, {v}" for v in DS.NOTCH_SETS) + " |",
              "|---|---|" + "---|---|" * len(DS.NOTCH_SETS)]
        for c in LINE_CELLS:
            row = [_cell_txt(g(f"notch.none.pl120_ratio_db.{c}.line", "median"), False, 1)]
            for v in DS.NOTCH_SETS:
                row += [_cell_txt(g(f"notch.{v}.post_pl120_ratio_db.{c}.line", "median"), False, 1),
                        _cell_txt(g(f"notch.{v}.post_line120.{c}.line", "share"), True, 1)]
            L.append(f"| {c} | " + " | ".join(row) + " |")
        L += ["", "Recipes' logit (mean [min, max] over 5 folds x 3 head seeds):", "",
              "| key | " + " | ".join(SCORE_RUNS) + " |", "|---|" + "---|" * len(SCORE_RUNS)]
        nkeys = sorted({(r["eval_set"].split(":", 1)[1], r["metric"]) for r in rows
                        if r["eval_set"].startswith("S9.shift:notch.") and r["model"] != "dataset"
                        and ".probe." not in r["eval_set"]})
        for nk, metric in nkeys:
            L.append(f"| `{nk}` ({metric}) | " + " | ".join(pooled(nk, metric, all_models[a], "outer_fold_")
                                                           for a in SCORE_RUNS) + " |")
        L += ["", "Probe on frozen `anchor_good_disco` features, line vs no line within a cell (mean over 3 CV "
              "seeds [mean of the seeds' 95% limits]):", "",
              "| cell | " + " | ".join(("none",) + tuple(DS.NOTCH_SETS)) + " |", "|---|" + "---|" * (1 + len(DS.NOTCH_SETS))]
        for c in LINE_CELLS:
            L.append(f"| {c} | " + " | ".join(seeds(f"notch.{v}.probe.{c}", "auroc", model=FOLD_ENCODERS["anchor"])
                                              for v in ("none",) + tuple(DS.NOTCH_SETS)) + " |")
    # scores
    score_models ={arm: {mp.format(k=k) for k in FOLDS} for arm, (mp, _) in SCORE_RUNS.items()}
    L += ["", "## 6. The trained recipe's logit across the contrasts (`score.<task>`, AUROC; mean [min, max] over "
          "5 folds x 3 head seeds)", "", "| task | " + " | ".join(SCORE_RUNS) + " |",
          "|---|" + "---|" * len(SCORE_RUNS)]
    for t in tasks:
        L.append(f"| {t} | " + " | ".join(pooled(f"score.{t}", "auroc", score_models[a], "outer_fold_")
                                          for a in SCORE_RUNS) + " |")
    # exploratory
    L += ["", "## 7. Exploratory (not registered)", ""]
    for fn, title in (("c2st_exploratory_gbm.json", "Gradient boosting on the raw summaries (AUROC)"),
                      ("distances.json", "Energy distance and RBF-MMD in E1 fold-1 feature space"),
                      ("device_scores_exploratory.json", "Out-of-fold logit by 120 Hz line within a cell")):
        p = OUT_REPO / fn
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        L += [f"**{title}** (`results/experiments/dataset_shift/{fn}`; {j.get('note', '')}):", ""]
        rr = j["rows"]
        cols = list(rr[0].keys())
        L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rr:
            L.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
        L.append("")
    out = OUT_REPO / "summary.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] wrote {out}")
    return out


# ---------------------------------------------------------------------------


STAGES = ("profile", "acq", "strata", "sample", "signals", "fingerprints", "c2stsum", "c2st", "groups", "device",
          "linescan", "linecontrast", "linepheno", "lineframes", "notch", "notchprobe", "scores", "distances", "embed",
          "report")


def main(argv: Optional[list[str]] = None) -> int:
    _env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", action="append", choices=STAGES + ("all",), required=True)
    ap.add_argument("--workers", type=int, default=16, help="processes for the signal and probe stages (<= 16)")
    ap.add_argument("--dry-run", action="store_true", help="compute and write outputs; append nothing to the registry")
    ap.add_argument("--threads", type=int, default=12, help="torch threads of the notch stage's encoder passes")
    ap.add_argument("--notch-variants", nargs="+", default=list(DS.NOTCH_SETS), choices=list(DS.NOTCH_SETS),
                    help="notch sets of the notch stage (src/compass/dataset_shift.py NOTCH_SETS)")
    args = ap.parse_args(argv)
    stages = STAGES if "all" in args.stage else tuple(s for s in STAGES if s in args.stage)
    workers = max(1, min(int(args.workers), 16))
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    OUT_SHARED.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    sub = sf = None
    for st in stages:
        t0 = time.time()
        print(f"=== stage {st}", flush=True)
        if st == "profile":
            stage_profile(meta, args.dry_run)
        elif st == "acq":
            stage_acq(meta, args.dry_run, n_jobs=min(workers, 8))
        elif st == "strata":
            stage_strata(meta, args.dry_run)
        elif st == "sample":
            sub = stage_sample(meta)
        elif st == "signals":
            sf = stage_signals(sub if sub is not None else load_subset(), workers)
        elif st == "fingerprints":
            stage_fingerprints(sf if sf is not None else load_signal_features(), args.dry_run)
        elif st == "c2stsum":
            stage_c2st_summary(sf if sf is not None else load_signal_features(), args.dry_run, workers)
        elif st == "c2st":
            stage_c2st(sf if sf is not None else load_signal_features(), meta, args.dry_run, workers)
        elif st == "linescan":
            stage_linescan(meta, args.dry_run, workers)
        elif st == "linecontrast":
            stage_linecontrast(args.dry_run, n_jobs=min(workers, 8))
        elif st == "linepheno":
            stage_linepheno(meta, args.dry_run)
        elif st == "lineframes":
            stage_lineframes(meta, args.dry_run, workers)
        elif st == "notch":
            stage_notch(meta, args.dry_run, workers, max(1, min(int(args.threads), 16)), tuple(args.notch_variants))
        elif st == "notchprobe":
            stage_notchprobe(meta, args.dry_run, workers)
        elif st == "groups":
            stage_groups(sf if sf is not None else load_signal_features(), args.dry_run, workers)
        elif st == "device":
            stage_device(sf if sf is not None else load_signal_features(), args.dry_run, workers)
        elif st == "scores":
            stage_scores(meta, args.dry_run, n_jobs=min(workers, 8))
        elif st == "distances":
            stage_distances(meta)
        elif st == "embed":
            stage_embed(sf if sf is not None else load_signal_features())
        elif st == "report":
            stage_report()
        print(f"=== stage {st} done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
