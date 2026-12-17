"""S4C wave C, Track B W3 ``soup`` (amendment C1 item 7, D-089; R8 §3.3): one encoder, theta = 1/2 theta_E1 + 1/2 theta_M0.

For each fold k in 1-4:

1. **Average.** Every tensor of E1's ``encoder.pt`` (``own_mc_mse_per_lead_b1_f<k>_s0``; encoder *and* decoder, as
   ``save_encoder`` writes them) and arm M seed 0's (``own_m_mse_per_lead_b1_ext_s0``) is averaged in float64 and
   cast back to its stored dtype. E1 started from arm M seed 0, so the two share an initialisation. Integer
   buffers must be equal.
2. **Go/no-go, before any label is read** (a linear-mode-connectivity check). The masked-reconstruction loss of
   E1, arm M seed 0 and the soup on the 2,048 fixed validation records of E1's own pretraining
   (``configs/own_encoder/mc_mse.yaml`` for fold k: inner fold 3 of fold k's pool,
   ``pretrain_full.plan_signal_cache_rows``), with the same masks for all three
   (``pretrain_full.validation_losses``, masks fixed by its ``VAL_SEED``). **Go** iff on every fold the soup's
   loss does not exceed the worse of E1's and M0's. On a no-go nothing is written but the check, and W3 stops.
3. **Write** (go only): ``results/runs/own_soup_e1m0_f<k>_s0/encoder.pt`` in shared derived storage, with the
   sources' sha256s, and the per-fold head configs ``configs/own_encoder_heads/own_soup_e1m0_f<k>_s0_inner3_soup_s4c.yaml``:
   the anchor head recipe, one slot, run ids ``own_inner3_soup_f<k>_s<h>``.

The check is written to ``results/experiments/wavec_soup_gonogo.json``; stdout says GO or NO-GO per fold
only.

    SBN_BULK_STORE=shared python -m scripts.experiments.soup_encoder --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

FOLDS = (1, 2, 3, 4)
M0 = "own_m_mse_per_lead_b1_ext_s0"
MC_CONFIG = REPO / "configs" / "own_encoder" / "mc_mse.yaml"
OUT_JSON = REPO / "results" / "experiments" / "wavec_soup_gonogo.json"


def e1(k: int) -> str:
    return f"own_mc_mse_per_lead_b1_f{k}_s0"


def soup_id(k: int) -> str:
    return f"own_soup_e1m0_f{k}_s0"


def average_state(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``(a + b) / 2`` per tensor in float64, cast back to each tensor's dtype; integer tensors must agree."""
    if set(a) != set(b):
        raise ValueError(f"state dicts differ in keys: {sorted(set(a) ^ set(b))[:5]}")
    out = {}
    for k, x in a.items():
        y = b[k]
        if x.shape != y.shape:
            raise ValueError(f"{k}: shapes {tuple(x.shape)} != {tuple(y.shape)}")
        if x.is_floating_point():
            out[k] = ((x.double() + y.double()) / 2.0).to(x.dtype)
        else:
            if not torch.equal(x, y):
                raise ValueError(f"{k}: integer tensors differ; cannot average")
            out[k] = x.clone()
    return out


def load_payload(rid: str) -> dict[str, Any]:
    return torch.load(REPO / "results" / "runs" / rid / "encoder.pt", map_location="cpu", weights_only=False)


def build(payload: dict[str, Any], device: torch.device):
    from src.objectives.model import build_encoder

    mode = payload.get("mode") or ("per_lead" if int(payload["num_leads"]) == 1 else "joint")
    enc = build_encoder(mode, "random", arch=dict(payload["arch"]), seed=0)
    enc.load_state_dict(payload["state_dict"], strict=True)
    return enc.to(device)


def val_batch(k: int, device: torch.device) -> tuple[torch.Tensor, Any]:
    """The 2,048 fixed validation records of E1's pretraining on fold k (inner fold 3 of its pool)."""
    from src.objectives import data as D
    from src.objectives import pretrain as P
    from src.objectives import pretrain_full as F

    cfg = P.load_config(MC_CONFIG, seed=0, outer_fold=k)
    dataset = D.SignalCacheDataset(cfg.cache_path, allow_partial=cfg.allow_partial_cache)
    outer = P.resolve_outer_folds(cfg, len(dataset))
    inner = F.load_inner_folds(cfg.metadata_path)
    rows = F.plan_signal_cache_rows(cfg, outer, inner, dataset.usable)
    x = torch.stack([dataset[int(i)][0] for i in rows["val"]]).to(device)
    return x, cfg


def recon(enc, x: torch.Tensor, cfg) -> float:
    from src.objectives import pretrain_full as F

    return float(F.validation_losses(enc, x, cfg, rank=0, world=1)["val_recon"])


def head_config(k: int) -> Path:
    """The anchor head recipe on the soup's features, inner fold 3, run ids ``own_inner3_soup_f<k>_s<h>``."""
    from scripts.experiments import own_encoder_queue as Q

    cfg = yaml.safe_load(Q.BASE_HEAD.read_text(encoding="utf-8"))
    cfg.update({"run_name": "own_inner3_soup", "model": soup_id(k), "objective": "mse_align", "beta": 1.0,
                "task": "S4.C", "outer_fold": int(k), "inner_eval_fold": 3, "split_suffix": "c_soup"})
    hdr = ("# S4C wave C, Track B W3 `soup` (amendment C1 item 7, D-089; R8 §3.3): the anchor head recipe on the\n"
           f"# frozen features of {soup_id(k)} = 1/2 E1 + 1/2 arm M seed 0 (scripts/experiments/soup_encoder.py),\n"
           "# one slot, inner fold 3 of the fold's pool. Generated; regenerate, do not edit.\n")
    p = Q.HEAD_DIR / f"{soup_id(k)}_inner3_soup_s4c.yaml"
    p.write_text(hdr + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--folds", default=",".join(map(str, FOLDS)))
    a = ap.parse_args(argv)
    from scripts.experiments import own_encoder_queue as Q
    from src.models.anchor import sha256_of_file
    from src.objectives.model import save_encoder

    device = torch.device(a.device)
    folds = [int(x) for x in a.folds.split(",")]
    m0 = load_payload(M0)
    check: dict[str, Any] = {"what": "W3 soup go/no-go (C1 item 7; R8 §3.3): masked-reconstruction loss on E1's "
                                     "2,048 fixed validation records, identical masks; go iff soup <= max(E1, M0) "
                                     "on every fold", "folds": {}}
    soups = {}
    for k in folds:
        p1 = load_payload(e1(k))
        for key in ("arch", "num_leads"):
            if p1[key] != m0[key]:
                raise ValueError(f"fold {k}: {key} differs between {e1(k)} and {M0}")
        soup = {**{x: p1[x] for x in ("arch", "num_leads") if x in p1}, "mode": p1.get("mode", "per_lead"),
                "state_dict": average_state(p1["state_dict"], m0["state_dict"])}
        x, cfg = val_batch(k, device)
        losses = {name: recon(build(pl, device), x, cfg) for name, pl in (("e1", p1), ("m0", m0), ("soup", soup))}
        go = losses["soup"] <= max(losses["e1"], losses["m0"])
        check["folds"][str(k)] = {**losses, "n_val": int(x.shape[0]), "go": bool(go)}
        soups[k] = (soup, p1)
        print(f"[soup] fold {k}: {'GO' if go else 'NO-GO'}", flush=True)
        del x
        if device.type == "cuda":
            torch.cuda.empty_cache()
    check["go"] = all(v["go"] for v in check["folds"].values()) and len(check["folds"]) == len(FOLDS)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(check, indent=1) + "\n")
    if not check["go"]:
        print("[soup] NO-GO: W3 stops (C1 item 7); nothing written but the check", flush=True)
        return 2
    m0_sha = sha256_of_file(REPO / "results" / "runs" / M0 / "encoder.pt")
    for k, (soup, p1) in soups.items():
        rid = soup_id(k)
        run_dir = Q.link_run_dir(rid, store=Q.SHARED_ROOT / "results_runs")
        enc = build(soup, torch.device("cpu"))
        enc.arch = dict(soup["arch"])  # type: ignore[attr-defined]
        enc.mode = soup["mode"]  # type: ignore[attr-defined]
        save_encoder(enc, run_dir / "encoder.pt", run_id=rid, objective="soup", seed=0, outer_fold=k,
                     soup={"members": [e1(k), M0], "weights": [0.5, 0.5],
                           "member_sha256": [sha256_of_file(REPO / "results" / "runs" / e1(k) / "encoder.pt"), m0_sha]})
        (run_dir / "run.json").write_text(json.dumps({
            "run_id": rid, "kind": "weight_soup", "members": [e1(k), M0], "weights": [0.5, 0.5],
            "encoder_sha256": sha256_of_file(run_dir / "encoder.pt"), "gonogo": check["folds"][str(k)]["go"],
            "source": "scripts/experiments/soup_encoder.py (S4C wave C W3, D-089)"}, indent=1) + "\n")
        print(f"[soup] fold {k}: wrote {rid}/encoder.pt and {head_config(k).relative_to(REPO)}", flush=True)
    print("[soup] GO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
