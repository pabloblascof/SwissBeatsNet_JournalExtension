"""Learning curves for the S4 own-encoder pretraining runs (DECISIONS.md D-048).

A cheap representation check at every checkpoint of a run with a held-out
inner fold (``val_inner_fold``): no head fit, no registry rows. For each
``ckpt/encoder_e<EEEE>.pt`` (and the final ``encoder.pt``) of a run, the
frozen encoder's per-lead CLS features (mask 0, float32, as
``src.data.features``) are computed for a fixed record set of fold ``k``'s
pool and two quantities are recorded in ``<run>/ckpt_eval.jsonl``:

* **Linear content probe** (``src.compass.representation.content_probe_scores``,
  the R1 design: twelve per-lead standardised logistic regressions, logits
  averaged), fitted on inner folds != ``j`` and scored on inner fold ``j``;
  AUROC (``src.eval.metrics.auroc``) on all test records, and on the
  test-like duration-aware frames of S1.8 without the 2% rebuild: CODE-15%
  records >= 8 s, positives restricted to near-normal (six-label, ``nn6``;
  ``normal_ecg``, ``nnecg``) vs every CODE-15% >= 8 s negative.
* **Centred geometry** (D-034 definitions, ``src.compass.representation``):
  lead-specific variance share, centred inter-lead cosine, anisotropy and
  effective rank of the test CLS features, centred on the training records'
  pooled mean.

The record set is fixed (seed :data:`ROW_SEED`): every positive of the pool
plus ``--train-neg`` / ``--test-neg`` negatives, so successive checkpoints and
the references are scored on identical rows. ``--reference ENCODER_ID``
scores a cached feature directory instead (``anchor_good_disco``, the
``none`` continued-pretraining encoders), written to
``results/runs/own_encoder_refs/ckpt_eval_<id>.json``.

Nothing here reads the reporting fold ``k``; the rows are asserted to lie in
its pool.

CLI::

    python -m scripts.experiments.own_encoder_ckpt_eval --run results/runs/<rid> --device cuda:0 [--watch]
    python -m scripts.experiments.own_encoder_ckpt_eval --reference anchor_good_disco
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.compass import representation as RP  # noqa: E402
from src.eval import metrics as M  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ROW_SEED = 20261001
REF_DIR = REPO / "results" / "runs" / "own_encoder_refs"
EPOCH_RE = re.compile(r"encoder_e(\d+)\.pt$")


def probe_rows(meta: pd.DataFrame, k: int, j: int, train_neg: int, test_neg: int) -> dict[str, np.ndarray]:
    """Fixed positional rows: (train, test) of fold ``k``'s pool split by inner fold ``j``."""
    lab = meta["label_any_positive"].to_numpy()
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    pool = (outer != k) & (outer >= 0) & ~np.isnan(lab)
    rng = np.random.default_rng(ROW_SEED)
    out = {}
    for name, sel, n_neg in (("train", pool & (inner != j), train_neg), ("test", pool & (inner == j), test_neg)):
        pos = np.flatnonzero(sel & (lab == 1))
        neg = np.flatnonzero(sel & (lab == 0))
        neg = rng.choice(neg, size=min(n_neg, len(neg)), replace=False)
        out[name] = np.sort(np.concatenate([pos, neg]))
    assert not (outer[out["train"]] == k).any() and not (outer[out["test"]] == k).any()
    assert not np.intersect1d(out["train"], out["test"]).size
    return out


@torch.no_grad()
def _cls_tokens(encoder, x: torch.Tensor) -> np.ndarray:
    """``x [B, 2250, 12]`` -> CLS (token 0) per lead ``[B, 12, 768]`` at mask 0, float32."""
    from src.objectives.model import encode_per_lead_tokens

    enc = encode_per_lead_tokens(encoder, x.permute(0, 2, 1).contiguous(), 0.0)
    return enc.tokens[:, :, 0, :].float().cpu().numpy()


def evaluate(z_train: np.ndarray, z_test: np.ndarray, meta: pd.DataFrame, rows: dict[str, np.ndarray]) -> dict:
    lab = meta["label_any_positive"].to_numpy()
    y_tr, y_te = lab[rows["train"]].astype(int), lab[rows["test"]].astype(int)
    t0 = time.time()
    scores, info = RP.content_probe_scores(z_train, y_tr, z_test, seed=0)
    te = meta.iloc[rows["test"]]
    code_long = (te["source"].to_numpy() == "CODE-15%") & (te["duration_s"].to_numpy() >= 8.0)
    out = {"content_auroc_all": float(M.auroc(y_te, scores)), "probe_converged": bool(info["converged"]),
           "probe_seconds": time.time() - t0, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
           "n_test_pos": int(y_te.sum())}
    for tag, col in (("nn6", "near_normal_six"), ("nnecg", "normal_ecg")):
        nn = te[col].to_numpy() == 1
        sel = code_long & ((y_te == 0) | nn)
        out[f"content_auroc_l2_{tag}"] = float(M.auroc(y_te[sel], scores[sel]))
        out[f"n_pos_l2_{tag}"] = int((y_te[sel] == 1).sum())
    mu = RP.pooled_mean(z_train)
    out["lead_specific_share"] = float(RP.lead_specific_share(z_test, mu))
    out["interlead_cosine_centred"] = float(np.mean(RP.centred_interlead_cosine(z_test, mu)[0]))
    out["anisotropy"] = float(RP.anisotropy(z_test, mu))
    sub = z_test[np.random.default_rng(0).choice(len(z_test), size=min(4000, len(z_test)), replace=False)]
    out["effective_rank_centred"] = float(RP.effective_rank((sub - mu).reshape(-1, sub.shape[-1])))
    return out


def load_meta() -> pd.DataFrame:
    cols = ["record", "source", "label_any_positive", "outer_fold", "inner_fold", "duration_s",
            "near_normal_six", "normal_ecg"]
    return pd.read_parquet(REPO / "data" / "cache" / "metadata.parquet", columns=cols)


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    out = []
    for p in sorted((run / "ckpt").glob("encoder_e*.pt")):
        m = EPOCH_RE.search(p.name)
        if m:
            out.append((int(m.group(1)), p))
    return out


def run_eval(run: Path, device: str, k: int, j: int, train_neg: int, test_neg: int, watch: bool, poll: int,
             keep_every: int = 0) -> None:
    from src.models.anchor import load_encoder_from_file
    from src.objectives import data as D

    meta = load_meta()
    rows = probe_rows(meta, k, j, train_neg, test_neg)
    sig = D.open_signal_cache(D.SIGNAL_CACHE, len(meta))
    log = run / "ckpt_eval.jsonl"
    while True:
        done = set()
        if log.exists():
            done = {json.loads(l)["ckpt"] for l in log.read_text().splitlines() if l.strip()}
        todo = [(e, p) for e, p in checkpoints(run) if p.name not in done]
        for epoch, path in todo:
            t0 = time.time()
            enc = load_encoder_from_file(path, device=device).eval()
            z_tr = np.concatenate([_cls_tokens(enc, torch.from_numpy(np.ascontiguousarray(sig[rows["train"][i:i + 64]])).to(device))
                                   for i in range(0, len(rows["train"]), 64)])
            z_te = np.concatenate([_cls_tokens(enc, torch.from_numpy(np.ascontiguousarray(sig[rows["test"][i:i + 64]])).to(device))
                                   for i in range(0, len(rows["test"]), 64)])
            del enc
            torch.cuda.empty_cache() if device.startswith("cuda") else None
            res = {"ckpt": path.name, "epoch": epoch, "encode_seconds": time.time() - t0,
                   **evaluate(z_tr, z_te, meta, rows), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            with log.open("a") as fh:
                fh.write(json.dumps(res) + "\n")
            print(f"[ckpt_eval] {run.name} e{epoch}: content {res['content_auroc_all']:.3f} "
                  f"l2_nn6 {res['content_auroc_l2_nn6']:.3f} share {res['lead_specific_share']:.3f}", flush=True)
            # Disk quota (2026-10-02): once scored, an intermediate encoder copy is
            # deleted unless it is a milestone (epoch % keep_every == 0) or the newest.
            newest = max(e for e, _ in checkpoints(run))
            if keep_every and epoch % keep_every and epoch != newest:
                path.unlink(missing_ok=True)
        if not watch or ((run / "encoder.pt").exists() and (run / "run.json").exists() and not todo):
            break
        time.sleep(poll)


def run_reference(encoder_id: str, k: int, j: int, train_neg: int, test_neg: int) -> dict:
    from src.data.features import open_features

    meta = load_meta()
    rows = probe_rows(meta, k, j, train_neg, test_neg)
    f = open_features(encoder_id)
    cls = f["cls"] if isinstance(f, dict) else f
    res = {"encoder_id": encoder_id, **evaluate(np.asarray(cls[rows["train"]]), np.asarray(cls[rows["test"]]), meta, rows)}
    REF_DIR.mkdir(parents=True, exist_ok=True)
    (REF_DIR / f"ckpt_eval_{encoder_id}_f{k}_inner{j}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=Path)
    g.add_argument("--reference")
    ap.add_argument("--outer-fold", type=int, default=0)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--train-neg", type=int, default=15000)
    ap.add_argument("--test-neg", type=int, default=10000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--poll", type=int, default=600)
    ap.add_argument("--keep-every", type=int, default=50,
                    help="keep encoder_e*.pt only every N epochs once scored (0 = keep all)")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    RP.limit_threads(a.threads)
    if a.reference:
        run_reference(a.reference, a.outer_fold, a.inner, a.train_neg, a.test_neg)
    else:
        run_eval(a.run, a.device, a.outer_fold, a.inner, a.train_neg, a.test_neg, a.watch, a.poll, a.keep_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
