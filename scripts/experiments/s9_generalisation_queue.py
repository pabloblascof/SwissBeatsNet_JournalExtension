"""S9.lodo / S9.overfit (DECISIONS.md D-097): configs and the job queue for the generalisation head runs.

::

    python -m scripts.experiments.s9_generalisation_queue            # write configs + queue, pre-link run folders
    python -m scripts.jobs.run_jobs scripts/jobs/queues/s9_generalisation.jsonl \\
        --gpus 1,2,4,5 --max-parallel-per-gpu 2 --cpu-budget 56 --min-free-gb 8

Every config is the registered head recipe (``configs/own_encoder_heads/own_mc_mse_per_lead_b1_f<k>_s0_outer_s4c.yaml``,
whose ``head`` and ``eval`` blocks equal the MIMIC-only encoder's ``own_m_mse_per_lead_b1_ext_s0_outer.yaml``) with
one change per family and ``eval.battery: false`` (the frames are added by the backfills and by
``scripts/experiments/s9_generalisation.py``):

* ``lodo_<code|sami|ptbxl>`` (S9.lodo): ``head.train_sources`` = the other two corpora; encoders M (MIMIC-only, one
  cache for every fold) and E1 (fold-wise).
* ``lc<fraction>`` (S9.overfit O-2): ``train_subsample.fraction`` with ``head.epochs = round(1 / fraction)`` at the
  anchor's constant learning rate (``warmup_epochs = schedule_epochs = CONSTANT_LR_EPOCHS``: the LinearLR factor
  stays 0.5 to within 1e-5), so the number of optimisation steps is the registered run's; E1.
* ``ep<3|10>`` (O-3): the full pool for 3 or 10 epochs at the same constant learning rate; E1.
* ``perm<within|all>`` (O-4): ``label_permutation`` ``within_source`` or ``all``; E1.

Run ids keep the ``own_outer_`` prefix, so the S4C and S1.9 backfills find them, and every config carries a
``split_suffix`` naming its family, so no row lands on a reporting-fold split. Run folders are pre-created in the
shared derived store behind a symlink at ``results/runs/<run_id>`` (storage rules; scratch is near full).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments.own_encoder_queue import BULK_STORE_ENV, bulk_store, link_bulk  # noqa: E402

CONFIG_DIR = REPO / "configs" / "s9_generalisation"
QUEUE_PATH = REPO / "scripts" / "jobs" / "queues" / "s9_generalisation.jsonl"
LOG_DIR = "logs/jobs/s9_generalisation"
FOLDS = (0, 1, 2, 3, 4)
HEAD_SEEDS = (0, 1, 2)
CONSTANT_LR_EPOCHS = 1_000_000

SOURCES = ("CODE-15%", "SaMi-Trop", "PTB-XL")
HOLDOUTS = {"code": "CODE-15%", "sami": "SaMi-Trop", "ptbxl": "PTB-XL"}
FRACTIONS = {"0p01": 0.01, "0p03": 0.03, "0p1": 0.1, "0p3": 0.3}
EPOCHS = (3, 10)
PERMUTATIONS = {"within": "within_source", "all": "all"}

#: encoder key -> (feature cache id for fold k, base config for fold k)
ENCODERS = {
    "M": (lambda k: "own_m_mse_per_lead_b1_ext_s0",
          lambda k: REPO / "configs" / "own_encoder_heads" / "own_m_mse_per_lead_b1_ext_s0_outer.yaml"),
    # fold 0's encoder is the D-064 pilot, whose outer config predates the S4C suffix (same head and eval blocks)
    "E1": (lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0",
           lambda k: REPO / "configs" / "own_encoder_heads"
           / (f"own_mc_mse_per_lead_b1_f{k}_s0_outer" + ("" if k == 0 else "_s4c") + ".yaml")),
}


def families() -> list[dict[str, Any]]:
    """One entry per (family variant, encoder): name, task, encoder key and the config edits."""
    out = []
    for enc in ("M", "E1"):
        for tag, held in HOLDOUTS.items():
            out.append({"family": f"lodo_{tag}", "task": "S9.lodo", "encoder": enc,
                        "head": {"train_sources": [s for s in SOURCES if s != held]}, "top": {}})
    for tag, f in FRACTIONS.items():
        out.append({"family": f"lc{tag}", "task": "S9.overfit", "encoder": "E1",
                    "head": {"epochs": int(round(1 / f)), "warmup_epochs": CONSTANT_LR_EPOCHS,
                             "schedule_epochs": CONSTANT_LR_EPOCHS},
                    "top": {"train_subsample": {"fraction": f}}})
    for e in EPOCHS:
        out.append({"family": f"ep{e}", "task": "S9.overfit", "encoder": "E1",
                    "head": {"epochs": e, "warmup_epochs": CONSTANT_LR_EPOCHS, "schedule_epochs": CONSTANT_LR_EPOCHS},
                    "top": {}})
    for tag, kind in PERMUTATIONS.items():
        out.append({"family": f"perm{tag}", "task": "S9.overfit", "encoder": "E1", "head": {},
                    "top": {"label_permutation": kind}})
    return out


def run_name(family: str, encoder_id: str) -> str:
    return f"own_outer_{family}_{encoder_id}"


def make_config(fam: dict[str, Any], k: int) -> tuple[str, dict[str, Any]]:
    """``(path relative to the repo, config)`` for one family on fold ``k``'s encoder."""
    enc_id_of, base_of = ENCODERS[fam["encoder"]]
    base = yaml.safe_load(base_of(k).read_text())
    enc_id = enc_id_of(k)
    cfg = {key: base[key] for key in ("objective", "beta", "label_policy", "splits", "metadata", "features_root",
                                      "feature_kind", "results_root", "registry_path", "provisional")}
    cfg.update(run_name=run_name(fam["family"], enc_id), task=fam["task"], model=enc_id, outer_fold=k)
    cfg["head"] = {**base["head"], **fam["head"]}
    cfg["eval"] = {**base["eval"], "battery": False}
    cfg.update(fam["top"])
    cfg["split_suffix"] = fam["family"]
    path = CONFIG_DIR / f"{cfg['run_name']}.yaml"
    return str(path.relative_to(REPO)), cfg


HEADER = ("# S9 generalisation head run (DECISIONS.md D-097), generated by\n"
          "# scripts/experiments/s9_generalisation_queue.py from the registered head recipe; regenerate, do not edit.\n")


def build(write: bool = True, link: bool = True) -> list[dict[str, Any]]:
    """Write the configs and return the queue's jobs (one per family x encoder x fold x head seed)."""
    jobs, seen = [], set()
    for fam in families():
        folds_needing_config = FOLDS
        for k in folds_needing_config:
            rel, cfg = make_config(fam, k)
            if write and rel not in seen:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                (REPO / rel).write_text(HEADER + yaml.safe_dump(cfg, sort_keys=False))
            seen.add(rel)
            for s in HEAD_SEEDS:
                run_id = f"{cfg['run_name']}_f{k}_s{s}"
                if link:
                    link_bulk(REPO / "results" / "runs" / run_id, bulk_store("runs"))
                # head-fit cost scales with optimisation steps: epochs x the share of the pool trained on
                steps = int(cfg["head"].get("epochs", 1)) * float(cfg.get("train_subsample", {}).get("fraction", 1.0))
                jobs.append({
                    "job_id": f"s9g_{run_id}",
                    "cmd": [".venv/bin/python", "-m", "src.run", "--config", rel, "--seed", str(s),
                            "--outer-fold", str(k), "--device", "cuda:0", "--quiet"],
                    "gpu_mem_gb": 4.0, "cpus": 8,
                    "done_marker": f"results/runs/{run_id}/run.json",
                    "log": f"{LOG_DIR}/{run_id}.log",
                    "depends_on": [], "tags": [fam["task"], fam["family"], fam["encoder"]], "kind": "head",
                    "gpu_hours_est": round(steps / 60.0 + 0.005, 3),  # ~1 GPU-min per epoch-equivalent + scoring
                })
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the job count and GPU estimate; write nothing")
    a = ap.parse_args(argv)
    os.environ.setdefault(BULK_STORE_ENV, "shared")
    jobs = build(write=not a.dry_run, link=not a.dry_run)
    est = sum(j["gpu_hours_est"] for j in jobs)
    print(f"[s9_generalisation_queue] {len(jobs)} jobs, ~{est:.1f} GPU-hours of head fitting")
    if not a.dry_run:
        QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        QUEUE_PATH.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        print(f"[s9_generalisation_queue] wrote {QUEUE_PATH.relative_to(REPO)} and {len({j['cmd'][4] for j in jobs})} "
              f"configs under {CONFIG_DIR.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
