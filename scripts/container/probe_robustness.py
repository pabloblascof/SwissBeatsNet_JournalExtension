"""One-shot robustness probe of a journal model folder (S4C_IMPROVE.md amendment A2, item 6).

::

    python -m scripts.container.probe_robustness --model model_v2 --device cpu
    python -m scripts.container.probe_robustness --model model_v2 --out results/container/robustness_model_v2.json

The hidden cohorts were never released, so their files may differ from the
training corpora in ways the container has never met. This writes variants of
a few real records (SaMi-Trop and CODE-15%) as WFDB files in a scratch folder
-- other sampling rates, shorter and longer records, a flat lead, all leads
flat, NaN samples, missing demographics, another gain and unit, lowercase or
reordered lead names, extra channels -- and scores them through
``JournalModel`` exactly as ``team_code.run_model`` does. Per variant it
reports the output logit (the output slot's, or the manifest's k-slot
``output`` combination when it declares one), the probability and label the
harness would receive, whether the record failed (``(0, 0.0)``), and the logit change
against the unmodified record.

It changes nothing; it only reports. A variant that fails, or whose logit
moves far from the original where it should not (a rate or gain change), is a
container finding to fix before registration.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import wfdb
from scipy import signal as sps

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.container import journal_model as JM  # noqa: E402

WFDB = REPO_ROOT / "data" / "wfdb"
STANDARD = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _load(record: Path) -> tuple[np.ndarray, int, list[str], list[str]]:
    sig, fields = wfdb.rdsamp(str(record))
    return sig.astype(np.float64), int(fields["fs"]), list(fields["sig_name"]), list(fields.get("comments") or [])


def _write(out_dir: Path, name: str, sig: np.ndarray, fs: float, names: list[str], comments: list[str], *,
           units: str = "mV", gain: float = 1000.0) -> str:
    n_ch = sig.shape[1]
    wfdb.wrsamp(name, fs=fs, units=[units] * n_ch, sig_name=list(names), p_signal=sig, fmt=["16"] * n_ch,
                adc_gain=[gain] * n_ch, baseline=[0] * n_ch, comments=list(comments), write_dir=str(out_dir))
    return str(out_dir / name)


def _resample(sig: np.ndarray, fs: int, new_fs: int) -> np.ndarray:
    g = math.gcd(int(fs), int(new_fs))
    return sps.resample_poly(sig, new_fs // g, fs // g, axis=0)


def variants(sig: np.ndarray, fs: int, names: list[str], comments: list[str]) -> dict[str, tuple]:
    """``name -> (signal, fs, names, comments, write kwargs, expect)``; ``expect`` says what a sound
    container should do: ``"same"`` (logit close to the original), ``"finite"`` (any finite score)."""
    n = len(sig)
    v: dict[str, tuple] = {"original": (sig, fs, names, comments, {}, "same")}
    for new_fs in (250, 300, 500, 600, 1000):  # the hidden cohorts use 300, 500, 600 and 1000 Hz
        if new_fs != fs:
            v[f"rate_{new_fs}hz"] = (_resample(sig, fs, new_fs), new_fs, names, comments, {}, "same")
    for secs in (5.0, 6.5):
        v[f"crop_{secs:g}s".replace(".", "p")] = (sig[: int(secs * fs)], fs, names, comments, {}, "finite")
    for secs in (12.0, 20.0, 60.0):
        reps = int(math.ceil(secs * fs / n))
        v[f"long_{secs:g}s"] = (np.tile(sig, (reps, 1))[: int(secs * fs)], fs, names, comments, {}, "finite")
    flat = sig.copy()
    flat[:, names.index("V1") if "V1" in names else 6] = 0.0
    v["flat_V1"] = (flat, fs, names, comments, {}, "finite")
    v["all_flat"] = (np.zeros_like(sig), fs, names, comments, {}, "finite")
    nan_lead = sig.copy()
    nan_lead[:, names.index("V2") if "V2" in names else 7] = np.nan
    v["nan_lead_V2"] = (nan_lead, fs, names, comments, {}, "finite")
    nan_burst = sig.copy()
    nan_burst[n // 3: n // 3 + max(1, fs // 10), names.index("II") if "II" in names else 1] = np.nan
    v["nan_burst_II_100ms"] = (nan_burst, fs, names, comments, {}, "finite")
    v["no_demographics"] = (sig, fs, names, [c for c in comments if not c.lower().startswith(("age", "sex"))],
                            {}, "same")
    v["gain_200"] = (sig, fs, names, comments, {"gain": 200.0}, "same")
    v["units_uV"] = (sig * 1000.0, fs, names, comments, {"units": "uV", "gain": 1.0}, "same")
    v["lowercase_names"] = (sig, fs, [s.replace("AV", "aV") for s in names], comments, {}, "same")
    perm = list(range(6, 12)) + list(range(6))
    v["precordial_first"] = (sig[:, perm], fs, [names[i] for i in perm], comments, {}, "same")
    extra = np.concatenate([sig, sig[:, :3]], axis=1)
    v["15_channels"] = (extra, fs, names + ["X", "Y", "Z"], comments, {}, "same")
    return v


def probe(model: JM.JournalModel, records: list[Path], work: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        sig, fs, names, comments = _load(rec)
        vs = variants(sig, fs, names, comments)
        paths: dict[str, str] = {}
        for vname, (s, f, nm, cm, kw, _) in vs.items():
            d = work / rec.stem
            d.mkdir(parents=True, exist_ok=True)
            try:
                paths[vname] = _write(d, f"{rec.stem}_{vname}", s, f, nm, cm, **kw)
            except Exception as e:  # noqa: BLE001 -- a variant WFDB cannot express is reported, not fatal
                rows.append(dict(record=rec.stem, variant=vname, error=f"write failed: {type(e).__name__}: {e}"))
        order = list(paths)
        n_failed0 = model.n_failed
        scores = model.predict([paths[k] for k in order])
        labels, probs = [], []
        for s in scores:
            logit = model.output_logit(s)
            ok = math.isfinite(logit)
            labels.append(int(model.manifest.binarization.label(logit)) if ok else 0)
            probs.append(float(JM._sigmoid(logit)) if ok else 0.0)
        base = model.output_logit(scores[order.index("original")]) if "original" in order else float("nan")
        for vname, s, lab, pr in zip(order, scores, labels, probs):
            logit = model.output_logit(s)
            expect = vs[vname][5]
            failed = not math.isfinite(logit)
            delta = logit - base if (math.isfinite(logit) and math.isfinite(base)) else float("nan")
            verdict = ("FAIL (record scored 0)" if failed else
                       "ok" if expect == "finite" or abs(delta) <= 0.25 else f"MOVED (|delta| > 0.25)")
            rows.append(dict(record=rec.stem, variant=vname, logit=logit, probability=pr, label=lab,
                             delta_vs_original=delta, expect=expect, verdict=verdict))
        model.n_failed = n_failed0  # the probe's deliberate failures must not trip the breaker for later records
    return rows


def rate_check(model: JM.JournalModel, records: list[Path], work: Path,
               rates: tuple[int, ...] = (300, 500, 600, 1000)) -> dict[str, dict[str, float]]:
    """Systematic logit offset per sampling rate: each record resampled to ``rates`` and scored, delta against
    its original. A block offset would move every resampled copy of a hidden cohort's negatives together."""
    paths, keys = [], []
    for rec in records:
        sig, fs, names, comments = _load(rec)
        d = work / f"rates_{rec.stem}"
        d.mkdir(parents=True, exist_ok=True)
        paths.append(_write(d, f"{rec.stem}_orig", sig, fs, names, comments))
        keys.append((rec.stem, "orig"))
        for r in rates:
            if r != fs:
                paths.append(_write(d, f"{rec.stem}_r{r}", _resample(sig, fs, r), r, names, comments))
                keys.append((rec.stem, r))
    logits = {k: model.output_logit(s) for k, s in zip(keys, model.predict(paths))}
    out = {}
    for r in rates:
        deltas = np.array([logits[(rec.stem, r)] - logits[(rec.stem, "orig")] for rec in records
                           if (rec.stem, r) in logits])
        out[f"{r}hz"] = dict(n=int(len(deltas)), mean=float(np.mean(deltas)), sd=float(np.std(deltas, ddof=1)),
                             max_abs=float(np.max(np.abs(deltas))))
    base = np.array([logits[(rec.stem, "orig")] for rec in records])
    out["original_logit_sd"] = dict(n=int(len(base)), mean=float(base.mean()), sd=float(base.std(ddof=1)), max_abs=0.0)
    return out


def pick_records(n_per_source: int) -> list[Path]:
    out = []
    for sub in ("samitrop", "code_15"):
        heas = sorted((WFDB / sub).glob("*.hea"))
        for h in heas:
            if len(out) >= n_per_source * (1 + (sub == "code_15")):
                break
            sig, fs, _, _ = _load(h.with_suffix(""))
            if len(sig) / fs >= 9.5:  # long records, like the hidden cohorts'
                out.append(h.with_suffix(""))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model_v2", help="journal model folder")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-per-source", type=int, default=2)
    ap.add_argument("--out", default=None, help="write the rows as JSON here")
    ap.add_argument("--keep", default=None, help="keep the variant records in this folder")
    ap.add_argument("--rates-only", action="store_true",
                    help="only the systematic rate check (300/500/600/1000 Hz) on --n-per-source records per source")
    a = ap.parse_args(argv)

    model = JM.JournalModel.load(REPO_ROOT / a.model if not Path(a.model).is_absolute() else a.model,
                                 device=a.device)
    # The probe fails records on purpose; the breaker exists for the harness, not for this report.
    model.breaker_first_n = 10**9
    model.breaker_max_fraction = 1.0
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="sbn_probe_"))
    if a.rates_only:
        try:
            summary = rate_check(model, pick_records(a.n_per_source), work)
        finally:
            if not a.keep:
                shutil.rmtree(work, ignore_errors=True)
        for k, v in summary.items():
            print(f"{k:>18}: n={v['n']} mean {v['mean']:+.4f} sd {v['sd']:.4f} max|d| {v['max_abs']:.4f}")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(dict(model=str(a.model), rate_check=summary), indent=1) + "\n")
        return 0
    try:
        rows = probe(model, pick_records(a.n_per_source), work)
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    width = max(len(r["variant"]) for r in rows)
    for r in rows:
        if "error" in r:
            print(f"{r['record']:>10} {r['variant']:<{width}}  {r['error']}")
            continue
        print(f"{r['record']:>10} {r['variant']:<{width}}  logit {r['logit']:+8.3f}  p {r['probability']:.3f}  "
              f"label {r['label']}  delta {r['delta_vs_original']:+7.3f}  {r['verdict']}")
    bad = [r for r in rows if "error" not in r and r["verdict"] != "ok"]
    print(f"\n{len(rows)} variants, {len(bad)} not ok: " + ", ".join(sorted({r['variant'] for r in bad})))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(model=str(a.model), rows=rows), indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
