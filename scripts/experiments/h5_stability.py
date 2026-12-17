"""H5's stability diagnostic: the mean |logit change| on inner fold 3 under fresh SynthAcq draws.

Source: S4C wave B (``docs/journal/S4C_IMPROVE.md`` amendment B2 item 2, D-078). The diagnostic is reported,
never decisive.

For a finished inner-fold-3 head run, every scored record is taken twice:

* ``score`` -- the clean logit, from ``preds_outer_fold_all.parquet``;
* the logit of the same head on the record's fresh diagnostic view. These are
  the ``diag1`` features of ``src.data.features_aug``: another salt than any
  training view, encoded by the run's own frozen encoder.

The row is ``S4C_stability_synthacq`` / ``mean_abs_dlogit`` = mean over records of ``|logit_view - logit_clean|``,
with a 1000x bootstrap over records. It is registered with the run's identity and
``notes`` ``task=S4C.stab``.

A score-ensemble pseudo-run (``ensemble_runs``) gets the same combination of its members' view logits as of
their clean ones, with the constants recorded in its ``run.json``: the raw mean (X1 ``cmens``, ``cmens_aug``),
the z-scored mean, or the ``x1_e3`` form (the registered recipe ``e3_cmens_e1`` and wave C's re-formed
candidates, S4C_IMPROVE C1 item 5's stability guard for W2). A member's diagnostic views are those of its own
encoder: ``run.json``'s ``encoder.id`` (a fine-tuning run's own encoder), else its config's ``model``.

Comparing H5 (``own_inner3_aug_*``) with its comparator on this row tells whether the augmented head is more
stable under the organisers' kind of perturbation. P1 (``src.compass.p1_runner``) exists only for outer-fold
runs, so it is not part of this inner-fold diagnostic.

    python -m scripts.experiments.h5_stability [--only 'own_inner3_*'] [--dry-run]

Idempotent: a run that already has the row is skipped.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval import metrics as M  # noqa: E402
from src.eval.report import ScalarResult, parallel_replicates  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "runs"
EVAL_SET, METRIC, TASK = "S4C_stability_synthacq", "mean_abs_dlogit", "S4C.stab"
IDENTITY = ("model", "objective", "beta", "split", "seed", "config_sha", "provisional")
_STAB = re.compile(rf"(?<!\w)task={re.escape(TASK)}(?![\w.])")


def load_head(run_dir: Path):
    from src.models import heads as H

    payload = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    try:
        head = H.EnsembleHead(n_leads=int(payload.get("n_leads", 12)), emb_dim=int(payload["emb_dim"]),
                              kind=str(payload.get("kind", "non_linear")))
        head.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, KeyError):
        head = H.build_head(**payload["spec"])
        head.load_state_dict(payload["state_dict"], strict=True)
    return head.eval()


def encoder_id(run_dir: Path) -> str:
    """The encoder whose diagnostic views a head run reads: ``run.json``'s ``encoder.id`` (for a fine-tuning run,
    the run's own fine-tuned encoder), else the config's ``model``."""
    from src import run as runmod

    rj = run_dir / "run.json"
    if rj.is_file():
        enc = json.loads(rj.read_text()).get("encoder")
        if isinstance(enc, dict) and enc.get("id"):
            return str(enc["id"])
    return str(runmod.load_config(run_dir / "config.yaml")[0]["model"])


def view_logits(run_dir: Path, records: np.ndarray, meta: pd.DataFrame, aug_root: Path,
                device: str = "cpu") -> np.ndarray:
    """The head's logits on the diagnostic view of ``records`` (one per record, in that order)."""
    from src.data import features_aug as FA
    from src.train.head import predict_head

    aug = FA.open_aug(encoder_id(run_dir), root=aug_root, prefix="diag")
    row_of = pd.Series(np.arange(len(meta)), index=meta["record"].to_numpy())
    rows = row_of.loc[records].to_numpy()
    pos = np.searchsorted(aug["rows"], rows)
    if not ((pos < len(aug["rows"])) & (aug["rows"][np.minimum(pos, len(aug["rows"]) - 1)] == rows)).all():
        raise ValueError(f"{run_dir.name}: scored records without a diagnostic view in {encoder_id(run_dir)}'s cache")
    order = np.argsort(pos, kind="stable")
    feats = np.asarray(aug["views"][0][pos[order]], dtype=np.float32)
    out = np.empty(len(rows), dtype=np.float64)
    out[order] = predict_head(load_head(run_dir), feats, device)
    return out


def combine_views(rj: dict[str, Any], views: list[np.ndarray]) -> np.ndarray:
    """A pseudo-run's combination applied to its members' view logits, with its recorded constants."""
    from scripts.experiments import ensemble_runs as ER

    ens = ER.ENSEMBLES.get(str(rj.get("ensemble")))
    consts = rj.get("zscore_constants")
    if ens is not None and ens.special == "x1_e3":
        if consts is None or len(consts) != 3 or len(views) != 3:
            raise ValueError(f"{rj.get('run_id')}: x1_e3 needs three members and their constants")
        (_, k0, k1) = consts
        z0, z1 = (views[1] - k0["mean"]) / k0["sd"], (views[2] - k1["mean"]) / k1["sd"]
        return (views[0] + (k0["mean"] + k0["sd"] * (z0 + z1) / 2.0)) / 2.0
    if consts is not None:
        return np.mean([(v - c["mean"]) / c["sd"] for v, c in zip(views, consts)], axis=0)
    return np.mean(views, axis=0)


def run_view_logits(run_dir: Path, records: np.ndarray, meta: pd.DataFrame, aug_root: Path,
                    device: str = "cpu") -> np.ndarray:
    rj = json.loads((run_dir / "run.json").read_text())
    if rj.get("kind") == "score_ensemble":
        views = [view_logits(RUNS / m, records, meta, aug_root, device) for m in rj["members"]]
        return combine_views(rj, views)
    return view_logits(run_dir, records, meta, aug_root, device)


def stability(clean: np.ndarray, view: np.ndarray, seed: int, n_bootstrap: int = M.N_BOOTSTRAP) -> ScalarResult:
    d = np.abs(np.asarray(view, dtype=np.float64) - np.asarray(clean, dtype=np.float64))
    point = float(d.mean())
    reps = np.asarray(parallel_replicates(lambda _b, rng: float(d[rng.integers(0, len(d), len(d))].mean()),
                                          n_bootstrap, seed), dtype=float)
    lo, hi = (float(v) for v in np.percentile(reps, [2.5, 97.5]))
    return ScalarResult(metric=METRIC, value=point, ci_low=min(lo, point), ci_high=max(hi, point),
                        n_total=int(len(d)),
                        notes=(f"{EVAL_SET}: mean |logit(fresh SynthAcq view) - logit(clean)| over the {len(d)} "
                               f"scored inner-fold records (src.data.features_aug diag1, salt "
                               f"distinct from every training view); interval {n_bootstrap}x bootstrap of records"))


def identity_of(run_id: str, rows: list[dict]) -> Optional[dict]:
    own = [r for r in rows if r.get("run_id") == run_id and r.get("eval_set") == "outer_fold_all"]
    if not own:
        return None
    r = max(own, key=lambda r: r["timestamp"])
    return {k: r.get(k) for k in IDENTITY} | {"policy": re.search(r"policy=(\S+)", r.get("notes") or "")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=["own_inner3_*"])
    ap.add_argument("--aug-root", default=str(REPO / "data" / "cache" / "features_aug"))
    ap.add_argument("--registry", default=None)
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from src import run as runmod
    from src.eval import registry as R
    from src.eval import report

    reg = Path(a.registry) if a.registry else None
    rows = list(R.read(reg))
    done = {r["run_id"] for r in rows if r.get("eval_set") == EVAL_SET}
    aug_root = Path(a.aug_root)
    have_diag = {d.name for d in aug_root.iterdir() if (d / "diag_rows.npy").is_file()} if aug_root.is_dir() else set()
    meta = runmod.load_world({"metadata": "data/cache/metadata.parquet", "splits": "configs/splits/frozen_splits.json"})
    todo = []
    for d in sorted(RUNS.iterdir()):
        if not any(fnmatch.fnmatch(d.name, p) for p in a.only) or d.name in done:
            continue
        if not (d / "run.json").is_file() or not (d / "preds_outer_fold_all.parquet").is_file():
            continue
        rj = json.loads((d / "run.json").read_text())
        members = rj.get("members") if rj.get("kind") == "score_ensemble" else [d.name]
        try:
            models = {encoder_id(RUNS / m) for m in members}
        except (FileNotFoundError, KeyError):
            continue
        if models <= have_diag:
            todo.append(d)
    print(f"[stability] {len(todo)} run(s) to score", flush=True)
    git = R.git_sha()
    for d in todo:
        if a.dry_run:
            print(f"[stability]   would score {d.name}")
            continue
        ident = identity_of(d.name, rows)
        if ident is None:
            print(f"[stability]   {d.name}: no registry identity; skipped")
            continue
        policy = ident.pop("policy")
        preds = pd.read_parquet(d / "preds_outer_fold_all.parquet")
        try:
            view = run_view_logits(d, preds["record"].to_numpy(), meta, aug_root, a.device)
        except Exception as e:  # noqa: BLE001 -- one run's failure (e.g. a head kind without views) skips that run
            print(f"[stability]   {d.name}: FAILED {type(e).__name__}: {e}; skipped", flush=True)
            continue
        res = stability(preds["score"].to_numpy(), view, seed=int(ident["seed"]), n_bootstrap=a.n_bootstrap)
        notes = f"task={TASK}" + (f" policy={policy.group(1)}" if policy else "")
        report.register_scalar(d.name, eval_set=EVAL_SET, result=res, notes=notes, registry_path=reg, git_sha=git,
                               **{k: ident[k] for k in IDENTITY})
        print(f"[stability]   {d.name}: registered over {res.n_total} records", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
