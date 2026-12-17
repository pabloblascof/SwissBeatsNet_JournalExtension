"""Fit the S3.2 demographics baseline on ALL labelled training data and export it (registration-v3 draft, D-103).

The fold-wise recipe of ``configs/baselines/demographics.yaml`` (``src/baselines/run_baseline.py``), fitted once on every
labelled record with ``outer_fold >= 0`` (the same 366,185 records as ``model_v2c``), with the same functions:
``demographics_matrix`` -> ``impute_median`` -> ``fit_logreg``. Nothing is reimplemented on the fitting side.

The export is plain JSON (``demographics.json``): column names, imputation medians, scaler mean and scale, coefficients,
intercept and the binarisation threshold (95th percentile of the in-sample logits). The container evaluates
``logit = intercept + sum(coef * (x - mean) / scale)`` with numpy alone; :func:`logit_from_params` is that formula and
the export refuses to write unless it reproduces sklearn's ``decision_function`` on every training row.

**Nothing about this fit is a result.** No held-out data exists behind it and it writes no registry row.

::

    python -m scripts.container.fit_demographics_final --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIG = REPO_ROOT / "configs" / "baselines" / "demographics.yaml"
TOP_FRACTION = 0.05


def logit_from_params(p: dict, X: np.ndarray) -> np.ndarray:
    """The container's formula: median-impute non-finite cells, standardise, linear score."""
    X = np.asarray(X, dtype=np.float64)
    med = np.asarray(p["impute_median"], dtype=np.float64)
    X = np.where(np.isfinite(X), X, med[None, :])
    z = (X - np.asarray(p["scaler_mean"])[None, :]) / np.asarray(p["scaler_scale"])[None, :]
    return float(p["intercept"]) + z @ np.asarray(p["coef"], dtype=np.float64)


def features(age: float, sex_male: float) -> np.ndarray:
    """One record's ``[age, age^2, sex_male]`` row, NaN where missing (``demographics_matrix`` order)."""
    return np.array([[age, age * age if np.isfinite(age) else np.nan, sex_male]], dtype=np.float64)


def fit(out: Path) -> dict:
    from src import run as runmod
    from src.baselines.run_baseline import demographics_matrix, fit_logreg, impute_median, load_config, score_logreg

    cfg, text, config_sha = load_config(CONFIG)
    meta = runmod.load_world(cfg)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    y_all = np.full(len(meta), np.nan)
    y_all[meta.index.get_indexer(labelled.index)] = labelled["label"].astype(float).to_numpy()
    outer = meta["outer_fold"].to_numpy()
    rows = np.flatnonzero(np.isfinite(y_all) & (outer >= 0))
    X, names = demographics_matrix(meta, with_labels=False)
    X_fit, med = impute_median(X, rows)
    y = y_all[rows].astype(int)
    model = fit_logreg(X_fit[rows], y, seed=0, C=float(cfg["baseline"]["C"]))
    s_sk = score_logreg(model, X_fit[rows]).astype(np.float64)
    thr = float(np.quantile(s_sk, 1.0 - TOP_FRACTION))
    params = {
        "kind": "demographics_logreg", "recipe": "configs/baselines/demographics.yaml (S3.2)",
        "config_sha": config_sha, "label_policy": cfg["label_policy"], "columns": names,
        "impute_median": [float(v) for v in med],
        "scaler_mean": [float(v) for v in model["scaler"].mean_],
        "scaler_scale": [float(v) for v in model["scaler"].scale_],
        "coef": [float(v) for v in model["clf"].coef_.ravel()],
        "intercept": float(model["clf"].intercept_.ravel()[0]),
        "threshold_logit": thr, "binarization": f"top_fraction:{TOP_FRACTION} of in-sample training logits",
        "n_train": int(len(rows)), "n_train_pos": int(y.sum()),
        "n_train_by_source": {str(k): int(v) for k, v in meta.iloc[rows]["source"].value_counts().items()},
    }
    s_np = logit_from_params(params, X[rows])
    dmax = float(np.max(np.abs(s_np - s_sk)))
    if dmax > 1e-4:
        raise RuntimeError(f"numpy formula disagrees with sklearn by {dmax:.2e}; not exporting")
    # Shape of the ranking function (registration-v3 section 2, 'known property').
    ages = np.arange(18, 91, dtype=np.float64)
    curve = {sx: logit_from_params(params, np.stack([ages, ages ** 2, np.full_like(ages, sx)], 1)) for sx in (0.0, 1.0)}
    d = np.diff(curve[0.0])
    shape = {
        "monotone_increasing_18_90": bool(np.all(d > 0)), "monotone_decreasing_18_90": bool(np.all(d < 0)),
        "argmax_age_18_90": float(ages[int(np.argmax(curve[0.0]))]),
        "male_minus_female_logit": float(curve[1.0][0] - curve[0.0][0]),
        "logit_female_by_decade": {str(int(a)): float(v) for a, v in zip(ages, curve[0.0]) if int(a) % 10 == 0},
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "demographics.json").write_text(json.dumps(params, indent=2) + "\n")
    run = {"registered": False, "note": "all-folds fit; no held-out data; not a result",
           "numpy_vs_sklearn_max_abs_diff": dmax, "shape": shape,
           "demographics_json_sha256": hashlib.sha256((out / "demographics.json").read_bytes()).hexdigest(),
           "train_logit_quantiles": {q: float(np.quantile(s_sk, float(q))) for q in ("0.05", "0.5", "0.95")}}
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    (out / "config.yaml").write_text(text)
    return {**params, **run}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(fit(a.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
