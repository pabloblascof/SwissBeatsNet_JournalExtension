"""Fit the submitted model's head on ALL labelled training data (D-021).

Usage::

    python -m scripts.container.fit_final --config configs/anchor_rebaseline.yaml \\
        --seed 0 --device cuda:0 --out results/final/anchor_rebaseline_allfolds_s0 \\
        [--features-root data/cache/features] [--metadata data/cache/metadata.parquet]

    python -m scripts.container.export_model --out model/ \\
        --slot final=results/final/anchor_rebaseline_allfolds_s0 \\
        --output-slot final --binarization top_fraction:0.05

Why this exists. The organisers score one model, once (DECISIONS.md D-021).
Every configuration is chosen on its fold-wise ``src/run.py`` results, where
the head is fitted on four outer folds and scored on the fifth. The model that
goes into the container is that same recipe -- same config file, same
``HeadConfig``, same label policy, same cached features, same seed semantics --
fitted once on every labelled record of every outer fold (``outer_fold >= 0``).

What this reuses from ``src/run.py`` (nothing is reimplemented): config
loading and its sha, metadata + frozen splits, the label policy, the feature
memmap and its row-order hash guard, ``fit_head``/``predict_head``, the
``head.pt`` format (``save_head``), the prediction-frame contract and the
encoder provenance ``export_model`` resolves the encoder from.

What it refuses:

* a head config with ``select_metric`` set -- selection needs a held-out inner
  fold, so an all-folds fit could not reproduce it; the final model is the
  chosen *unselected* recipe;
* a config with explicit ``train_folds`` -- those name folds relative to a
  reporting fold, and the final fit trains on all of them by definition;
* a non-empty ``--out``, or an ``--out`` inside the config's ``results_root``
  (``results/runs`` holds fold-wise runs whose artefacts feed the registry).

**Nothing about this fit is a result.** It has no held-out data. It writes no
registry row, and ``run.json`` says so (``"registered": false``). Its only
external number is the one sequestered-test run, which is a human action.

Outputs in ``--out``: ``head.pt`` (``src/run.py::save_head`` format),
``config.yaml`` (verbatim source text), ``preds_train_all.parquet`` (scores of
every training row; ``export_model.threshold_from_preds`` takes the
``top_fraction`` quantile from it because its stem contains ``train``) and
``run.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import run as runmod  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402
from src.train.head import HeadConfig, fit_head, predict_head  # noqa: E402

PREDS_NAME = "train_all"  # -> preds_train_all.parquet; export_model prefers stems containing "train"

REGISTRY_NOTE = (
    "Final all-folds fit for the single sequestered-test run (DECISIONS.md D-021). The head was fitted on "
    "every labelled record of every outer fold, so no held-out data exists behind it: nothing about this fit "
    "is a result, and it must never be written to results/registry.jsonl. preds_train_all.parquet holds "
    "in-sample scores, used only to place the top-fraction operating point."
)


class FinalFitError(ValueError):
    """The config or the output folder cannot give an honest all-folds fit."""


def _check_out(out: Path, cfg: dict[str, Any]) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FinalFitError(f"{out} exists and is not an empty directory; refusing to overwrite a final fit")
    results_root = runmod._resolve(cfg["results_root"]).resolve()
    if out.resolve().is_relative_to(results_root):
        raise FinalFitError(
            f"--out {out} is inside results_root {results_root}, where fold-wise runs feed the registry; "
            "write the final fit elsewhere (e.g. results/final/<name>)")


def _check_recipe(cfg: dict[str, Any], head_cfg: HeadConfig, config_path: Path) -> None:
    if head_cfg.select_metric is not None:
        raise FinalFitError(
            f"{config_path}: head.select_metric={head_cfg.select_metric!r}. Selection needs a held-out inner "
            "fold, which an all-folds fit does not have, so this fit could not reproduce the recipe that was "
            "evaluated. The final model must be a chosen UNSELECTED recipe (select_metric: null).")
    if cfg.get("train_folds") is not None:
        raise FinalFitError(
            f"{config_path}: train_folds={cfg['train_folds']!r} names folds relative to a reporting fold; the "
            "final fit trains on every outer fold by definition. Use the config without train_folds.")


def fit_final(
    config_path: Path | str,
    seed: int,
    out: Path | str,
    device: str = "cpu",
    features_root: Optional[str] = None,
    metadata: Optional[str] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Fit the config's head on every labelled record with ``outer_fold >= 0``; write ``out``.

    Returns the ``run.json`` payload. Never touches the registry.
    """
    t0 = time.time()
    config_path, out = Path(config_path), Path(out)
    cfg, text, config_sha = runmod.load_config(config_path)
    overrides = {k: v for k, v in (("features_root", features_root), ("metadata", metadata)) if v is not None}
    cfg.update(overrides)
    head_cfg = HeadConfig.from_dict(cfg.get("head"))
    _check_recipe(cfg, head_cfg, config_path)
    _check_out(out, cfg)

    # Same world and label attachment as src/run.py::run.
    meta = runmod.load_world(cfg)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)

    outer = meta["outer_fold"].to_numpy()
    is_labelled = meta["label"].notna().to_numpy()
    keep = is_labelled & (outer >= 0)
    if head_cfg.train_sources is not None:  # S4C H1/H2: the recipe's head-training sources
        keep &= meta["source"].isin(list(head_cfg.train_sources)).to_numpy()
    rows = np.flatnonzero(keep)
    folds = sorted(int(f) for f in np.unique(outer[rows]))
    splits = json.loads(runmod._resolve(cfg["splits"]).read_text(encoding="utf-8"))
    n_outer = splits.get("n_outer")
    if n_outer is not None and folds != list(range(int(n_outer))):
        raise FinalFitError(f"labelled training rows cover outer folds {folds}, the splits declare {n_outer}")

    feats = runmod.open_features(cfg["features_root"], cfg["model"], cfg["feature_kind"])
    if feats.shape[0] != len(meta):
        raise ValueError(f"features have {feats.shape[0]} rows, metadata {len(meta)}: row order contract broken")
    records_check = runmod.check_records_hash(meta, runmod.feature_meta(cfg["features_root"], cfg["model"]))

    y = meta["label"].to_numpy()[rows].astype(int)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise FinalFitError(f"training rows hold {n_pos} positives of {len(y)}; check label policy and splits")
    train = meta.iloc[rows]
    summary: dict[str, Any] = {
        "kind": "final_allfolds_fit",
        "registered": False,
        "registry_note": REGISTRY_NOTE,
        "fit_id": f"{cfg['run_name']}_allfolds_s{seed}",
        "source_config": str(config_path),
        "config_sha": config_sha,
        "config_overrides": overrides,
        "run_name": cfg["run_name"], "task": cfg.get("task"),
        "model": str(cfg["model"]), "objective": str(cfg["objective"]), "beta": cfg["beta"],
        "seed": int(seed), "device": str(device),
        "label_policy": cfg["label_policy"], "feature_kind": str(cfg["feature_kind"]),
        "metadata": str(cfg["metadata"]), "splits": str(cfg["splits"]), "features_root": str(cfg["features_root"]),
        "train_rows": "every labelled record with outer_fold >= 0"
                      + (f" from sources {list(head_cfg.train_sources)}" if head_cfg.train_sources else ""),
        "outer_folds": folds,
        "n_train": int(len(rows)),
        "n_train_pos": n_pos,
        "n_train_by_fold": {str(k): int(v) for k, v in train["outer_fold"].value_counts().sort_index().items()},
        "n_train_by_source": {str(k): int(v) for k, v in train["source"].value_counts().sort_index().items()},
        "n_train_pos_by_source": {str(k): int(v) for k, v in
                                  train.groupby("source")["label"].sum().sort_index().items()},
        "n_labelled_unassigned_excluded": int((is_labelled & (outer < 0)).sum()),
        "records_check": records_check,
        "encoder": runmod.encoder_provenance(cfg),
        "head_file": "head.pt",
        "train_preds": f"preds_{PREDS_NAME}.parquet",
        "config_file": "config.yaml",
    }
    if verbose:
        print(json.dumps({k: summary[k] for k in ("fit_id", "n_train", "n_train_pos", "n_train_by_fold",
                                                   "n_train_by_source", "encoder")}, indent=2))

    view = runmod._RowView(feats, rows)
    t_fit = time.time()
    head, log = fit_head(view, y, head_cfg, seed, device, verbose=verbose,
                         **runmod.concept_inputs(meta, rows, head_cfg.erase),
                         **runmod.sampler_inputs(meta, rows, head_cfg.sampler))
    t_fit = time.time() - t_fit
    scores = predict_head(head, view, device)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(text, encoding="utf-8")
    runmod.save_head(out, head, head_cfg.kind, str(cfg["feature_kind"]))
    report.write_predictions(out, PREDS_NAME, runmod._pred_frame(meta, rows, scores))
    summary.update(head_log=log, git_sha=R.git_sha(), timestamp=R.utc_now(),
                   seconds_fit=t_fit, seconds_total=time.time() - t0)
    report.write_run_json(out, summary)  # last: its presence marks a complete fit
    if verbose:
        print(f"[fit_final] {summary['fit_id']}: n_train={summary['n_train']} n_train_pos={n_pos} "
              f"fit {t_fit:.1f}s total {summary['seconds_total']:.1f}s -> {out} (not registered)")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="head config evaluated fold-wise by src/run.py")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="output folder (must not exist or be empty)")
    ap.add_argument("--features-root", default=None, help="override the config's features_root")
    ap.add_argument("--metadata", default=None, help="override the config's metadata parquet")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    try:
        fit_final(a.config, a.seed, a.out, a.device, a.features_root, a.metadata, verbose=not a.quiet)
    except FinalFitError as e:
        print(f"fit_final: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
