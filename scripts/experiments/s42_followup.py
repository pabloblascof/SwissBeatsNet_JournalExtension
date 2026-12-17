"""S4.2 follow-up: is the synthesised-adversary L2 near-normal pattern real, and why?

Design, pre-declared before any new result: ``docs/journal/S42_FOLLOWUP.md`` (D-067 item 11, D-055).

``queue`` writes ``scripts/jobs/queues/s42_followup.jsonl``, the part-B replication through the S4X
evaluation contract (``s4x_queue.encoder_jobs``: features, 3 head seeds x {anchor head, + demographics},
representation):

* **B1** ``adv_synth_w0.1``: ``configs/objectives/adv_synth.yaml`` at ``--adv-weight 0.1`` (the registered
  S4.2 weight), new encoders on folds 1-4 x seeds 0-2; the existing fold-0 encoders
  ``adv_synth_per_lead_b0_w0.1_dann_f0_s*`` are re-scored through the contract (features recomputed);
* **B2** ``adv_synth_w0`` (aug-only): the same config at ``--adv-weight 0``, folds 0-4 x seeds 0-2.

Run ids follow ``PretrainConfig.default_run_id`` (``adv_synth_per_lead_b0_w{w:g}_dann_f{k}_s{s}``); the head
runs ``s4x_{anchorhead,demo}_<rid>_f<k>_s<h>`` carry the arm name as registry ``objective``, so
``s4x_report --arms adv_synth_w0.1,adv_synth_w0 --control none`` pairs them with the existing ``none``
controls. Priority order (the design note, section 5): pretraining fold-major on folds 1-4 interleaving B1
and B2, then B1 fold 0 (no pretraining), then each encoder's features, heads and representation; B2 fold 0
is a second queue, ``s42_followup_b2f0``, started only after the throughput stop rule. Pretraining goes through ``s4x_wave3 pretrain`` (symlinked run directory, crash-safe retry).
Every feature cache and run directory is symlinked to the shared derived store before any job writes
(scratch is full).

::

    python -m scripts.experiments.s42_followup queue [--dry-run]
    python -m scripts.jobs.run_jobs scripts/jobs/queues/s42_followup.jsonl --gpus 0,1,2,3,4,5,6,7 \\
        --min-free-gb 24 --max-parallel-per-gpu 2 --cpu-budget 20 --retry 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import s4x_queue as Q  # noqa: E402
from scripts.experiments import s4x_wave3 as W  # noqa: E402
from scripts.jobs.make_jobs import job  # noqa: E402

PY = ".venv/bin/python"
QNAME = "s42_followup"
CONFIG = "configs/objectives/adv_synth.yaml"
#: arm name (registry objective of the head runs) -> adversary weight.
ARMS: dict[str, float] = {"adv_synth_w0.1": 0.1, "adv_synth_w0": 0.0}
SEEDS = (0, 1, 2)
NEW_FOLDS = (1, 2, 3, 4)
#: Reservation of a pretraining job: the design note's ">= 24 GB free" placement rule (the driver's
#: --min-free-gb applies the same floor to every job).
PRETRAIN_MEM_GB = 24.0
PRETRAIN_HOURS = 3.0


def rid(weight: float, fold: int, seed: int) -> str:
    """``PretrainConfig.default_run_id`` of an ``adv_synth`` run with the DANN schedule."""
    return f"adv_synth_per_lead_b0_w{weight:g}_dann_f{fold}_s{seed}"


def pretrain_job(arm: str, fold: int, seed: int) -> dict:
    w = ARMS[arm]
    r = rid(w, fold, seed)
    j = job(f"pretrain_{r}", [PY, "-m", "src.objectives.pretrain", "--config", CONFIG, "--seed", str(seed),
                              "--outer-fold", str(fold), "--device", "cuda:0", "--adv-weight", f"{w:g}"],
            gpu_mem_gb=PRETRAIN_MEM_GB, cpus=6, done_marker=f"results/runs/{r}/encoder.pt", queue=QNAME,
            kind="pretrain", hours=PRETRAIN_HOURS, tags=["S4.2", "S42F", arm])
    return W._wrap_pretrain(j, QNAME)


def contract_jobs(arm: str, fold: int, seed: int, depends_on: Sequence[str] = ()) -> list[dict]:
    """Features, 3 head seeds x {anchor head, + demographics}, representation (``s4x_queue``)."""
    jobs = Q.encoder_jobs(rid(ARMS[arm], fold, seed), arm, 0.0, fold, depends_on=list(depends_on), queue=QNAME)
    return [dict(j, tags=sorted(set(j["tags"]) | {"S42F"}), log=f"logs/jobs/{QNAME}/{j['job_id']}.log")
            for j in jobs]


def build(seeds: Sequence[int] = SEEDS) -> list[dict]:
    """Queue ``s42_followup``: folds 1-4 (B1 and B2) and B1 fold 0, in the design note's priority order."""
    pre: list[dict] = []
    rest: list[dict] = []
    for k in NEW_FOLDS:
        for arm in ARMS:
            for s in seeds:
                p = pretrain_job(arm, k, s)
                pre.append(p)
                rest += contract_jobs(arm, k, s, depends_on=[p["job_id"]])
    fold0: list[dict] = []
    for s in seeds:  # B1 fold 0: existing encoders, scored through the contract
        if not W.encoder_exists(rid(ARMS["adv_synth_w0.1"], 0, s)):
            raise FileNotFoundError(f"missing fold-0 encoder {rid(0.1, 0, s)}")
        fold0 += contract_jobs("adv_synth_w0.1", 0, s)
    # All pretraining first (a free GPU starts the longest work), then the cheap fold-0 B1 scoring, then each
    # new encoder's downstream jobs as their pretraining finishes.
    return pre + fold0 + rest


def build_b2_fold0(seeds: Sequence[int] = SEEDS) -> list[dict]:
    """Queue ``s42_followup_b2f0``: B2 on fold 0. A separate queue because the stop rule (design note,
    section 5) drops it first; its driver is started only once the rule has been applied."""
    jobs: list[dict] = []
    for s in seeds:
        p = pretrain_job("adv_synth_w0", 0, s)
        jobs += [p, *contract_jobs("adv_synth_w0", 0, s, depends_on=[p["job_id"]])]
    return [dict(j, log=j["log"].replace(f"/{QNAME}/", f"/{QNAME}_b2f0/")) for j in jobs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue", help="write the part-B queue and create the off-volume symlinks")
    q.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    W.write_queue(build(), QNAME, dry_run=args.dry_run, store="shared")
    W.write_queue(build_b2_fold0(), f"{QNAME}_b2f0", dry_run=args.dry_run, store="shared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
