"""S4C wave C (amendment C1, D-089; R8 §3.3): the job queues for Track A's W1, W2 and W4 and Track B's soup.

Writes JSONL queues for ``scripts/jobs/run_jobs.py`` and pre-links every run folder, feature cache and
augmented-view cache to shared derived storage (coordinator, 2026-10-16: "shared derived only; scratch is
full; never the user volume").

* ``wavec_cpu`` -- W1 ``nlpw`` and W4 ``agematch``: the E1 (folds 1-4), arm M seed 0 and arm M seed 1 heads on
  inner fold 3, head seeds 0-2, on CPU (``--device cpu``; 72 runs). W1 first.
* ``wavec_gpu`` -- W2 ``ftw2_e1``: the 12 E1 fine-tuning runs (folds 1-4 x head seeds 0-2), then each
  fine-tuned encoder's fresh SynthAcq diagnostic view of its scored inner fold (``src.data.features_aug``,
  ``--views 0``) for the stability guard, and arm M seed 1's diagnostic views (the comparator's third member;
  E1 and arm M seed 0 have them since H5).

W5 ``layer9`` is not queued: it waits for the author's admission (C1 item 6).

    python -m scripts.experiments.wavec_queues [--dry-run]
    SBN_BULK_STORE=shared .venv/bin/python -m scripts.jobs.run_jobs scripts/jobs/queues/wavec_gpu.jsonl --gpus 0,1,2,3,4,5,6,7
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments import ftw_configs as FC  # noqa: E402
from scripts.experiments import own_encoder_queue as Q  # noqa: E402
from scripts.jobs.make_jobs import job  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
QUEUES = REPO / "scripts" / "jobs" / "queues"
PY = ".venv/bin/python"
FOLDS = (1, 2, 3, 4)
SEEDS = (0, 1, 2)
ARM_M = ("own_m_mse_per_lead_b1_ext_s0", "own_m_mse_per_lead_b1_ext_s1")
CPU_VARIANTS = ("nlpw", "agematch")  # W1, W4


def e1(k: int) -> str:
    return f"own_mc_mse_per_lead_b1_f{k}_s0"


def head_cfg(rid: str, variant: str) -> str:
    return f"configs/own_encoder_heads/{rid}_inner3_{variant}_s4c.yaml"


def cpu_jobs(shared: bool = True) -> list[dict]:
    jobs = []
    for variant in CPU_VARIANTS:
        for k in FOLDS:
            for h in SEEDS:
                for rid in (e1(k), *ARM_M):
                    hid = f"own_inner3_{variant}_{rid}_f{k}_s{h}"
                    if shared:
                        Q.link_run_dir(hid, store=Q.SHARED_ROOT / "results_runs")
                    jobs.append(job(hid, [PY, "-m", "src.run", "--config", head_cfg(rid, variant), "--seed", str(h),
                                          "--outer-fold", str(k), "--device", "cpu"],
                                    gpu_mem_gb=0, cpus=6, done_marker=f"results/runs/{hid}/run.json",
                                    queue="wavec_cpu", kind="wavec_head", hours=0.0, tags=["S4C.wavec", variant]))
    return jobs


def gpu_jobs(shared: bool = True) -> list[dict]:
    jobs, diag = [], []
    for h in SEEDS:
        for k, enc in FC.FTW2_ITEMS:
            rid = f"own_inner3_ftw2_{enc}_f{k}_s{h}"
            cfg = str(FC.path_ftw2(enc, k).relative_to(REPO))
            if shared:
                Q.link_run_dir(rid, store=Q.SHARED_ROOT / "results_runs")
                Q.link_features(rid, store=Q.SHARED_ROOT / "features")
            jobs.append(job(rid, [PY, "-m", "src.train.finetune", "--config", cfg, "--seed", str(h),
                                  "--outer-fold", str(k), "--device", "cuda:0"],
                            gpu_mem_gb=20, cpus=8, done_marker=f"results/runs/{rid}/run.json", queue="wavec_gpu",
                            kind="wavec_ftw2", hours=3.0, tags=["S4C.wavec", "ftw2"]))
            out = Q.link_bulk(REPO / "data" / "cache" / "features_aug" / rid, Q.SHARED_ROOT / "features_aug") \
                if shared else REPO / "data" / "cache" / "features_aug" / rid
            diag.append(job(f"diag_{rid}", [PY, "-m", "src.data.features_aug", "--encoder-id", rid, "--encoder-ckpt",
                                            f"results/runs/{rid}/encoder.pt", "--inner-folds", str(k), "--views", "0",
                                            "--diag-views", "1", "--device", "cuda:0", "--out-dir", str(out)],
                            gpu_mem_gb=8, cpus=8, done_marker=f"data/cache/features_aug/{rid}/meta.json",
                            done_marker_json={"complete": True}, queue="wavec_gpu", kind="wavec_diag", hours=0.2,
                            depends_on=[rid], tags=["S4C.wavec", "diag"]))
    m1 = ARM_M[1]
    out = Q.link_bulk(REPO / "data" / "cache" / "features_aug" / m1, Q.SHARED_ROOT / "features_aug") \
        if shared else REPO / "data" / "cache" / "features_aug" / m1
    diag.append(job(f"diag_{m1}", [PY, "-m", "src.data.features_aug", "--encoder-id", m1, "--encoder-ckpt",
                                   f"results/runs/{m1}/encoder.pt", "--inner-folds", ",".join(map(str, FOLDS)),
                                   "--views", "0", "--diag-views", "1", "--device", "cuda:0", "--out-dir", str(out)],
                    gpu_mem_gb=8, cpus=8, done_marker=f"data/cache/features_aug/{m1}/meta.json",
                    done_marker_json={"complete": True}, queue="wavec_gpu", kind="wavec_diag", hours=0.3,
                    tags=["S4C.wavec", "diag"]))
    return jobs + diag


def write(name: str, jobs: list[dict]) -> Path:
    p = QUEUES / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the job ids; write and link nothing")
    a = ap.parse_args(argv)
    os.environ[Q.BULK_STORE_ENV] = "shared"
    for name, fn in (("wavec_cpu", cpu_jobs), ("wavec_gpu", gpu_jobs)):
        jobs = fn(shared=not a.dry_run)
        if a.dry_run:
            print(name, len(jobs), [j["job_id"] for j in jobs][:4], "...")
            continue
        print(write(name, jobs).relative_to(REPO), len(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
