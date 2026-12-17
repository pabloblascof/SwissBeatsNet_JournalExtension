"""Train one head of the S4X ``mgc`` arm (R3 design D2; library ``src/generative/mgc.py``).

::

    python -m scripts.experiments.mgc_train train --config configs/s4x/mgc.yaml --head diff --seed 0 --device cuda:0
    python -m scripts.experiments.mgc_train bench --config configs/s4x/mgc.yaml --device cuda:0 --out /tmp/bench.json

``train`` fits the head named ``--head`` in the config (``diff``: class-conditional
diffusion head; ``gauss``: R3's fixed-variance Gaussian control; ``gausscode`` /
``diffcode``: the same trained on CODE-15% rows only) on the labelled rows of
every outer fold but ``outer_fold`` minus inner fold ``seed % 4``, with early
stopping on that inner fold (``src.generative.mgc.SELECT_KEY``). The frozen
``good_disco`` encoder and decoder run in bf16 without gradient. Output:
``results/runs/s4x_mgc_head_<head>_f<k>_s<seed>/{head.pt, train_log.json,
config.yaml, train.json}``; ``head.pt`` is written last and is the done marker.

``bench`` is the GPU smoke: training throughput and peak memory, batched
scoring throughput, and single-record scoring latency, on real training-pool
records with an untrained head (timing only; nothing is registered).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generative import mgc as G  # noqa: E402

SCORE_KEYS = ("masks", "records_per_batch", "masked_copies", "token_chunk", "tau_sampling", "tau_bands", "amp",
              "num_workers")


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path) -> tuple[dict[str, Any], str, str]:
    text = resolve(path).read_text(encoding="utf-8")
    return yaml.safe_load(text), text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def head_train_config(cfg: dict[str, Any], head: str, **overrides) -> G.TrainConfig:
    if head not in cfg["heads"]:
        raise ValueError(f"unknown head {head!r}; config has {sorted(cfg['heads'])}")
    d = {**cfg.get("train", {}), **(cfg["heads"][head].get("train") or {})}
    d.update({k: v for k, v in overrides.items() if v is not None})
    return G.TrainConfig.from_dict(d)


def score_config(cfg: dict[str, Any], **overrides) -> G.ScoreConfig:
    d = {k: v for k, v in (cfg.get("score") or {}).items() if k in SCORE_KEYS}
    if "tau_bands" in d:
        d["tau_bands"] = tuple(float(v) for v in d["tau_bands"])
    d.update({k: v for k, v in overrides.items() if v is not None})
    return G.ScoreConfig(**d)


def head_dir(cfg: dict[str, Any], head: str, k: int, seed: int) -> Path:
    return resolve(cfg.get("results_root", "results/runs")) / f"s4x_mgc_head_{head}_f{k}_s{seed}"


def load_world(cfg: dict[str, Any]):
    """Metadata with the frozen splits and the policy label (NaN = dropped), as ``src.run`` builds it,
    plus the signal cache's row count after the row-order check."""
    from src.data.signals import read_cache_meta, records_sha256
    from src.run import load_world as run_world
    from src.run import select_labels

    meta = run_world({"metadata": cfg["metadata"], "splits": cfg["splits"]})
    labelled = select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    sig = resolve(cfg["signals"])
    cmeta = read_cache_meta(sig)
    if not cmeta.get("complete", False):
        raise ValueError(f"{sig} is incomplete; refusing to train or score on a partial cache")
    n = int(cmeta["shape"][0])
    if n != len(meta):
        raise ValueError(f"signal cache has {n} rows, metadata {len(meta)}")
    want = cmeta.get("records_sha256")
    have = records_sha256([str(r) for r in meta["record"].to_numpy()])
    if want is not None and want != have:
        raise ValueError("signal cache row order differs from metadata.parquet; rebuild one of them")
    return meta, sig, n, {"metadata_records_sha256": have, "signals_records_sha256": want}


def load_encoder(device: torch.device):
    """The shipped ``good_disco`` encoder (sha256-verified), frozen, in eval mode."""
    from src.models.anchor import load_anchor_encoder

    enc = load_anchor_encoder(device, verify=True)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.eval()


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def cmd_train(a: argparse.Namespace) -> int:
    cfg, text, sha = load_config(a.config)
    k = int(cfg.get("outer_fold", 0) if a.outer_fold is None else a.outer_fold)
    tc = head_train_config(cfg, a.head, max_steps=a.max_steps, max_epochs=a.max_epochs,
                           samples_per_epoch=a.samples_per_epoch)
    out = Path(a.out_dir) if a.out_dir else head_dir(cfg, a.head, k, a.seed)
    if (out / "head.pt").exists() and not a.force:
        print(f"[mgc] {out}/head.pt exists; pass --force to retrain", file=sys.stderr)
        return 1
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    meta, sig, n_rows, order = load_world(cfg)
    rows = G.plan_rows(meta, k, a.seed, train_sources=tc.train_sources)
    val_rows = rows["val"]
    if a.val_limit:
        rng = np.random.default_rng([a.seed, 17])
        val_rows = np.sort(rng.choice(val_rows, size=min(a.val_limit, len(val_rows)), replace=False))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(text, encoding="utf-8")
    info = {"head": a.head, "seed": a.seed, "outer_fold": k, "inner_fold": int(rows["inner_fold"][0]),
            "config_sha": sha, "n_train": int(len(rows["train"])), "n_val": int(len(val_rows)),
            "train_sources": tc.train_sources, "records_check": order, "device": str(device),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "train.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)
    encoder = load_encoder(device)
    log = G.train_head(encoder, sig, n_rows, meta, rows, tc, a.seed, device, out, score_cfg=score_config(cfg),
                       val_rows=val_rows, verbose=True)
    info.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds_total=log["seconds_total"],
                best_epoch=log.get("best_epoch"), steps=log["steps"])
    (out / "train.json").write_text(json.dumps(info, indent=2))
    print(f"[mgc] trained {a.head} seed {a.seed}: best epoch {log.get('best_epoch')}, "
          f"{log['seconds_total'] / 3600:.2f} h", flush=True)
    return 0


# ---------------------------------------------------------------------------
# bench (GPU smoke)
# ---------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def cmd_bench(a: argparse.Namespace) -> int:
    cfg, _text, _sha = load_config(a.config)
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta, sig, n_rows, _ = load_world(cfg)
    rows = G.plan_rows(meta, int(cfg.get("outer_fold", 0)), 0)
    encoder = load_encoder(device)
    mm = np.memmap(sig, dtype=np.float32, mode="r", shape=(n_rows, G.SEQ_LEN, G.N_LEADS))
    rng = np.random.default_rng(0)
    res: dict[str, Any] = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}

    def load(r):
        return torch.from_numpy(np.ascontiguousarray(np.asarray(mm[np.sort(r)]).transpose(0, 2, 1))).to(device)

    for kind in a.kinds.split(","):
        tc = head_train_config(cfg, "diff" if kind == "diffusion" else "gauss")
        head = G.PatchHead(kind, width=tc.width, depth=tc.depth).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
        gen = torch.Generator(device=device).manual_seed(0)
        lab = torch.as_tensor(np.nan_to_num(meta["label"].to_numpy(), nan=0).astype(np.int64), device=device)
        B = int(a.batch_records or tc.batch_records)
        torch.cuda.reset_peak_memory_stats(device)
        times = []
        for step in range(a.steps):
            r = rng.choice(rows["train"], size=B, replace=False)
            x = load(r)
            _sync(device)
            t0 = time.time()
            u = torch.rand((B, G.N_LEADS, G.N_PATCHES), generator=gen, device=device)
            mb = G.masked_tokens(encoder, x, u)
            y = lab[torch.as_tensor(np.sort(r), device=device)][mb.rec]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = G.token_loss(head, mb.x0, mb.z, y, gen, draws=tc.draws_per_token, lead=mb.lead)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            _sync(device)
            if step >= 3:
                times.append(time.time() - t0)
        res[f"{kind}_train"] = {"batch_records": B, "draws": tc.draws_per_token, "width": tc.width,
                                "ms_per_step": 1e3 * float(np.median(times)),
                                "records_per_s": B / float(np.median(times)),
                                "tokens_per_step": int(mb.x0.shape[0]),
                                "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30,
                                "n_params": int(sum(p.numel() for p in head.parameters()))}
        print(kind, "train", res[f"{kind}_train"], flush=True)
        head.eval()
        sc = score_config(cfg)
        for K in [int(v) for v in a.masks.split(",")]:
            torch.cuda.reset_peak_memory_stats(device)
            rpb = max(1, int(a.masked_copies) // K)
            r = np.sort(rng.choice(rows["val"], size=a.score_records, replace=False))
            recs = meta["record"].to_numpy()[r].tolist()
            _sync(device)
            t0 = time.time()
            for i in range(0, len(r), rpb):
                G.score_batch(encoder, head, load(r[i:i + rpb]), recs[i:i + rpb], sc, masks=K)
            _sync(device)
            dt = time.time() - t0
            lat = []
            for i in range(a.single):
                x1 = load(r[i:i + 1])
                _sync(device)
                t1 = time.time()
                G.score_batch(encoder, head, x1, recs[i:i + 1], sc, masks=K)
                _sync(device)
                lat.append(time.time() - t1)
            res[f"{kind}_score_K{K}"] = {"records_per_batch": rpb, "records_per_s": len(r) / dt,
                                         "ms_per_record_batched": 1e3 * dt / len(r),
                                         "single_record_ms_median": 1e3 * float(np.median(lat[2:])),
                                         "single_record_ms_p90": 1e3 * float(np.percentile(lat[2:], 90)),
                                         "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30}
            print(kind, "score K", K, res[f"{kind}_score_K{K}"], flush=True)
        del head, opt
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fit one head with inner-fold early stopping")
    t.add_argument("--config", required=True)
    t.add_argument("--head", required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--outer-fold", type=int, default=None)
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--out-dir", default=None, help="override the run directory (smoke runs)")
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--max-epochs", type=int, default=None)
    t.add_argument("--samples-per-epoch", type=int, default=None)
    t.add_argument("--val-limit", type=int, default=None, help="validate on a seeded subset (smoke runs only)")
    t.add_argument("--force", action="store_true")
    t.set_defaults(fn=cmd_train)
    b = sub.add_parser("bench", help="GPU smoke: throughput, memory, latency (untrained head)")
    b.add_argument("--config", required=True)
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--kinds", default="diffusion,gauss")
    b.add_argument("--steps", type=int, default=25)
    b.add_argument("--batch-records", type=int, default=None)
    b.add_argument("--masks", default="16")
    b.add_argument("--masked-copies", type=int, default=512, help="records x masks per forward when batched")
    b.add_argument("--score-records", type=int, default=512)
    b.add_argument("--single", type=int, default=30)
    b.add_argument("--out", default=None)
    b.set_defaults(fn=cmd_bench)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())
