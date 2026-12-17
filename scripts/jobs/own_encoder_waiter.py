"""GPU waiter + watchdog for the S4 own-encoder programme (DECISIONS.md D-048).

Written after 2026-10-02, when every job on the host died at once (disk quota,
Errno 122) and another user's 8-GPU job then occupied the machine. It:

* places each pretraining job (in priority order) on GPUs that have been idle
  -- utilisation < ``--max-util`` % and memory < ``--max-mem-gb`` -- for
  ``--free-minutes`` consecutive one-minute samples, never on a busy GPU and
  never on one it already holds;
* starts the job with ``scripts/jobs/own_encoder_pretrain.sh`` (which resumes
  from ``ckpt/last.pt`` automatically and refuses to launch with < 100 GB free)
  and a checkpoint-probe watcher (``own_encoder_ckpt_eval``) on the job's first
  GPU;
* restarts a job from ``last.pt`` when its process is gone, or when its
  ``train_log.jsonl`` has not advanced for more than twice the expected epoch
  time plus a margin (``epoch_s``; a hang), after a start-up grace period;
* when a pretraining run has written ``run.json`` + ``encoder.pt``, writes its
  evaluation queue (``own_encoder_queue``: features on shared storage, the
  anchor head recipe x 3 seeds, the S2.3 probes) and runs it with
  ``run_jobs`` on the GPUs the job held, then releases them;
* gates arm M on ``MIMIC_CACHE_READY`` in ``logs/jobs/own_encoder/mimic_rebuild.log``;
* applies a GPU hand-off plan when a run's pretraining finishes (A7):
  ``--release JOB:GPUS:FILE`` appends GPUS to another driver's ``--gpus-file``
  (atomically) and never uses them again; ``--eval-gpus JOB:GPUS`` runs that
  job's evaluation on GPUS instead of every GPU it held; ``--widen
  TRIGGER:TARGET:GPUS`` stops TARGET at its next epoch boundary (STOP file)
  and resumes it on GPUS, if it has more than ``--widen-min-hours`` left.

S4C wave B (amendment B2, D-078) adds two things:
* ``kind = "command"`` jobs -- the H5 augmented-view feature caches
  (``src.data.features_aug``). They are placed exactly like pretraining jobs, in
  the same priority list, on GPUs no pretraining job of the waiter holds. Their
  completion is a JSON done marker, and their "evaluation" is the queue of H5
  head runs.
* ``widen_max``: a running job takes GPUs left free once nothing is pending.
  It stops at an epoch boundary and resumes on the larger world; world sizes
  divide the global batch by the micro-batch.

State: ``logs/jobs/own_encoder/waiter_state.json``; events:
``logs/jobs/own_encoder/waiter.log`` and ``waiter_events/<job>.<event>`` files
(for wake-up loops).

    setsid nohup .venv/bin/python -m scripts.jobs.own_encoder_waiter > /dev/null 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGDIR = ROOT / "logs" / "jobs" / "own_encoder"
STATE = LOGDIR / "waiter_state.json"
EVENTS = LOGDIR / "waiter_events"
PY = str(ROOT / ".venv" / "bin" / "python")
MIMIC_READY = LOGDIR / "mimic_rebuild.log"


@dataclass
class Job:
    name: str
    config: str
    seed: int
    run_id: str
    args: list[str]
    n_gpus: int
    epoch_s: float  # expected seconds per epoch on n_gpus
    ref_rps: float = 850.0  # records/s measured on 2 uncontended GPUs (A3/A5)
    needs_mimic: bool = False
    eval_args: list[str] = field(default_factory=list)  # own_encoder_queue arguments
    state: str = "pending"  # pending | running | evaluating | done | failed
    gpus: list[int] = field(default_factory=list)
    started: float = 0.0
    launches: int = 0
    eval_pid: int | None = None
    hold_until: float = 0.0
    relaunch_gpus: list[int] = field(default_factory=list)  # planned migration target (A7)
    evaluate: bool = True  # run the own_encoder_queue evaluation when pretraining ends
    probe: bool = True  # run the checkpoint learning-curve probe beside the training
    kind: str = "pretrain"  # "pretrain" (own_encoder_pretrain.sh) | "command" (cmd; done when done_marker is complete)
    cmd: list[str] = field(default_factory=list)
    done_marker: str = ""
    match: str = ""  # pgrep -f regex of a command job's process
    widen_max: int = 0  # B2: take free GPUs up to this many once nothing is pending (0 = never)
    eval_cpu: int = 16  # the evaluation queue's run_jobs --cpu-budget
    eval_per_gpu: int = 2  # ... and --max-parallel-per-gpu
    #: files (repo-relative) that must all exist before the job is placed: a RELEASE_* file written when the
    #: wave-A read-out picks the choice the job serves, plus any input the job reads (B2 item 4)
    gate: list[str] = field(default_factory=list)
    prelink: str = ""  # a command job's output to pre-link in shared storage ("features_aug" or "")


def default_jobs() -> list[Job]:
    common_eval = ["--folds", "0", "--inner", "3"]
    jobs = [
        Job("cpilot_mse", "configs/own_encoder/cpilot_mse.yaml", 0, "own_cpilot_mse_per_lead_b1_f0_s0",
            ["--outer-fold", "0", "--micro-batch", "128"], 2, 260, eval_args=["--objective", "mse_align", "--beta", "1.0", *common_eval]),
        Job("cpilot_none", "configs/own_encoder/cpilot_none.yaml", 0, "own_cpilot_none_per_lead_b0_f0_s0",
            ["--outer-fold", "0", "--micro-batch", "128"], 2, 260, eval_args=["--objective", "none", "--beta", "0", *common_eval]),
        Job("m_none", "configs/own_encoder/m_none.yaml", 0, "own_m_none_per_lead_b0_ext_s0", [], 2, 890, ref_rps=890.0,
            needs_mimic=True, eval_args=["--objective", "none", "--beta", "0", "--folds", "0,1,2,3,4", "--inner", "3",
                                         "--inner-folds", "0"]),
        Job("m_mse", "configs/own_encoder/m_mse.yaml", 0, "own_m_mse_per_lead_b1_ext_s0", [], 2, 890, ref_rps=890.0,
            needs_mimic=True, eval_args=["--objective", "mse_align", "--beta", "1.0", "--folds", "0,1,2,3,4",
                                         "--inner", "3", "--inner-folds", "0"]),
    ]
    # Phase 3 (D-051): arm C scaled to folds 1-4 with the pilot's exact protocol (fold-k pool minus inner
    # fold 3, MSE alignment, 300 epochs; fold 0 is the pilot encoder), then the M -> C pilot on fold 0.
    for k in (1, 2, 3, 4):
        jobs.append(Job(f"c_f{k}", "configs/own_encoder/cpilot_mse.yaml", 0, f"own_cpilot_mse_per_lead_b1_f{k}_s0",
                        ["--outer-fold", str(k), "--micro-batch", "128"], 2, 470, ref_rps=900.0,
                        eval_args=["--objective", "mse_align", "--beta", "1.0", "--folds", str(k)]))
    # D-067: the final encoder (arm C recipe on every training record) for registration-v2. Its
    # downstream is fit_final + export (scripts/container), not the evaluation queue; no fold to probe.
    jobs.append(Job("final_c", "configs/own_encoder/final_c_mse.yaml", 0, "own_final_c_mse_per_lead_b1_all_s0",
                    [], 4, 600, ref_rps=1700.0, evaluate=False, probe=False))
    # S4C_IMPROVE.md wave A (D-073, amendment A1): encoder variants, evaluated with the anchor head recipe on
    # inner fold 3 (selection) and the outer fold (confirmation); registry task S4.C.
    for k in range(5):  # E2 cm_joint: random init, 50/50 MIMIC + fold-k pool minus inner fold 3, arm C budget
        jobs.append(Job(f"e2_f{k}", "configs/own_encoder/cm_joint.yaml", 0, f"own_cm_joint_per_lead_b1_f{k}_s0",
                        ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=460.0,
                        eval_args=["--objective", "mse_align", "--beta", "1.0", "--folds", str(k), "--inner", "3",
                                   "--task", "S4.C"]))
    for k in (1, 2, 3, 4):  # E1 mc: MIMIC-MSE continued 60 epochs on fold k's pool minus inner fold 3 (fold 0 = pilot)
        jobs.append(Job(f"e1_f{k}", "configs/own_encoder/mc_mse.yaml", 0, f"own_mc_mse_per_lead_b1_f{k}_s0",
                        ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=460.0,
                        eval_args=["--objective", "mse_align", "--beta", "1.0", "--folds", str(k), "--inner", "3",
                                   "--task", "S4.C"]))
    jobs.append(Job("mc_f0", "configs/own_encoder/mc_mse.yaml", 0, "own_mc_mse_per_lead_b1_f0_s0",
                    ["--outer-fold", "0", "--micro-batch", "128"], 1, 470, ref_rps=470.0,
                    eval_args=["--objective", "mse_align", "--beta", "1.0", "--folds", "0", "--inner", "3"]))
    # S4C wave B, amendment B2 (D-078), in its GPU priority order (item 4): E1r, H5 feature caches (arm C, arm M),
    # then E3's seed-1 MIMIC encoder (DDP, widened when GPUs free up). Wave-A heads and the E1/E2 encoders above
    # come first: a later job waits while an earlier one is pending, and no job shares a GPU with another of
    # the waiter's running jobs.
    s4c = ["--objective", "mse_align", "--beta", "1.0"]
    for k in range(5):  # E1r mc_replay25: E1 + 25% MIMIC replay per micro-batch, all five folds
        jobs.append(Job(f"e1r_f{k}", "configs/own_encoder/mc_replay25.yaml", 0, f"own_mc_replay25_per_lead_b1_f{k}_s0",
                        ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=460.0,
                        eval_args=[*s4c, "--folds", str(k), "--inner", "3", "--task", "S4.C"]))
    h5 = [(f"h5f_c_f{k}", f"own_cpilot_mse_per_lead_b1_f{k}_s0", str(k)) for k in range(5)]
    h5.append(("h5f_m", "own_m_mse_per_lead_b1_ext_s0", "0,1,2,3,4"))
    for name, rid, folds in h5:  # H5 aug: two SynthAcq views of each inner-protocol training row, one fresh view
        wide = name == "h5f_m"  # arm M: 15 head runs on one GPU
        jobs.append(Job(name, "", 0, rid, [], 1, 1e9, evaluate=True, probe=False, kind="command",
                        prelink="features_aug", eval_cpu=32 if wide else 16, eval_per_gpu=4 if wide else 2,
                        cmd=[PY, "-m", "src.data.features_aug", "--encoder-id", rid, "--encoder-ckpt",
                             f"results/runs/{rid}/encoder.pt", "--inner-folds", folds, "--views", "2",
                             "--diag-views", "1", "--device", "cuda:0"],
                        done_marker=f"data/cache/features_aug/{rid}/meta.json",
                        match=f"src.data.features_aug --encoder-id {rid} ",
                        eval_args=[*s4c, "--folds", folds, "--inner", "3", "--no-outer", "--no-features", "--no-repr",
                                   "--head-variant", "aug", "--task", "S4.C"]))
    # H6 attnpool (amendment B3): token caches after the H5 features, before the seed-1 MIMIC encoder; the head
    # runs are I/O-bound and are capped by the wave-B driver (at most 4 at once against shared NFS)
    for k in range(5):
        jobs.append(token_job(f"h6t_c_f{k}", f"own_cpilot_mse_per_lead_b1_f{k}_s0", ["--pool-folds", str(k)]))
    jobs.append(token_job("h6t_m", "own_m_mse_per_lead_b1_ext_s0", ["--all"]))
    jobs.append(Job("m_mse_s1", "configs/own_encoder/m_mse_seed1.yaml", 1, "own_m_mse_per_lead_b1_ext_s1", [], 2, 900,
                    ref_rps=890.0, needs_mimic=True, widen_max=8, eval_cpu=32,
                    eval_args=[*s4c, "--folds", "0,1,2,3,4", "--inner", "3", "--task", "S4.C"]))
    jobs += after_readout_jobs(s4c)
    return jobs


def release_file(name: str) -> str:
    return f"logs/jobs/own_encoder/RELEASE_{name}"


def token_job(name: str, rid: str, rows: list[str], gate: list[str] | None = None) -> Job:
    """An H6 token-cache job (``src.data.features_tokens``): forward passes only, written to shared storage."""
    return Job(name, "", 0, rid, [], 1, 1e9, evaluate=False, probe=False, kind="command", prelink="features_tokens",
               cmd=[PY, "-m", "src.data.features_tokens", "--encoder-id", rid, "--encoder-ckpt",
                    f"results/runs/{rid}/encoder.pt", *rows, "--device", "cuda:0"],
               done_marker=f"data/cache/features_tokens/{rid}/meta.json",
               match=f"src.data.features_tokens --encoder-id {rid} ", gate=list(gate or []))


def after_readout_jobs(s4c: list[str]) -> list[Job]:
    """B2 items 1 and 4: the wave-B runs that wait for the wave-A choice.

    Each family is gated by a ``RELEASE_<family>`` file. Whoever runs the read-out writes it for the choice;
    a family never released never runs. The order sets the GPU order among them:

    * E3's cases 3 and 2 first, as the long pole: a second pretraining seed of a fold-specific recipe, or
      M->C from the seed-1 MIMIC encoder;
    * then H5 on E1/E2;
    * then H6's token caches on E1/E2 (amendment B3);
    * then FTw.

    Families: ``E3_c`` (base arm C or an arm C head variant), ``E3_e2``, ``E3_e1``, ``H5_e1``, ``H5_e2``,
    ``H6_e1``, ``H6_e2``, ``FTW_c``, ``FTW_m``, ``FTW_e1``, ``FTW_e2``, ``FTW_h1``, ``FTW_h2``. Head-only compositions on a head-variant
    choice are launched by the wave-B driver (``RELEASE_HV_<h1|h2|h3>``).
    """
    from scripts.experiments.ftw_configs import FAMILIES as FTW_FAMILIES
    from scripts.experiments.ftw_configs import path_for, tag

    out: list[Job] = []
    fold_eval = lambda k: [*s4c, "--folds", str(k), "--inner", "3", "--task", "S4.C"]  # noqa: E731
    for k in range(5):  # E3 case 3 on base arm C: arm C's recipe, pretraining seed 1
        out.append(Job(f"e3c_c_f{k}", "configs/own_encoder/cpilot_mse.yaml", 1, f"own_cpilot_mse_per_lead_b1_f{k}_s1",
                       ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=450.0,
                       eval_args=fold_eval(k), gate=[release_file("E3_c")]))
    for k in range(5):  # E3 case 3 on E2: cm_joint, pretraining seed 1
        out.append(Job(f"e3c_e2_f{k}", "configs/own_encoder/cm_joint.yaml", 1, f"own_cm_joint_per_lead_b1_f{k}_s1",
                       ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=460.0,
                       eval_args=fold_eval(k), gate=[release_file("E3_e2")]))
    for k in (1, 2, 3, 4):  # E3 case 2 on E1: M->C continued from the seed-1 MIMIC encoder
        out.append(Job(f"e3c_e1_f{k}", "configs/own_encoder/mc_mse_m1.yaml", 0, f"own_mc_mse_m1_per_lead_b1_f{k}_s0",
                       ["--outer-fold", str(k), "--micro-batch", "128"], 1, 900, ref_rps=460.0,
                       eval_args=fold_eval(k),
                       gate=[release_file("E3_e1"), "results/runs/own_m_mse_per_lead_b1_ext_s1/encoder.pt"]))
    for fam, ks, enc in (("e1", (1, 2, 3, 4), lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0"),
                         ("e2", range(5), lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0")):
        for k in ks:  # H5 on E1 / E2: their augmented-view caches, then the aug heads
            rid = enc(k)
            out.append(Job(f"h5f_{fam}_f{k}", "", 0, rid, [], 1, 1e9, evaluate=True, probe=False, kind="command",
                           prelink="features_aug",
                           cmd=[PY, "-m", "src.data.features_aug", "--encoder-id", rid, "--encoder-ckpt",
                                f"results/runs/{rid}/encoder.pt", "--inner-folds", str(k), "--views", "2",
                                "--diag-views", "1", "--device", "cuda:0"],
                           done_marker=f"data/cache/features_aug/{rid}/meta.json",
                           match=f"src.data.features_aug --encoder-id {rid} ",
                           eval_args=[*s4c, "--folds", str(k), "--inner", "3", "--no-outer", "--no-features",
                                      "--no-repr", "--head-variant", "aug", "--task", "S4.C"],
                           gate=[release_file(f"H5_{fam}"), f"results/runs/{rid}/encoder.pt"]))
    for fam, ks, enc in (("e1", (1, 2, 3, 4), lambda k: f"own_mc_mse_per_lead_b1_f{k}_s0"),
                         ("e2", range(5), lambda k: f"own_cm_joint_per_lead_b1_f{k}_s0")):
        for k in ks:  # H6 on E1 / E2 (amendment B3): token caches; the driver runs the heads
            out.append(token_job(f"h6t_{fam}_f{k}", enc(k), ["--pool-folds", str(k)],
                                 gate=[release_file(f"H6_{fam}"), f"results/runs/{enc(k)}/encoder.pt"]))
    for fam, items in FTW_FAMILIES.items():  # FTw: fine-tune + WiSE + re-encode + battery, one job per run
        for k, enc, variant in items:  # variant: B2.1's train_sources on an H1 / H2 choice
            cfg = str(path_for(enc, k, variant).relative_to(ROOT))
            for h in range(3):
                rid = f"own_inner3_ftw_{tag(enc, variant)}_f{k}_s{h}"
                out.append(Job(f"ftw_{fam}_f{k}_s{h}", cfg, h, rid, [], 1, 1e9, evaluate=False, probe=False,
                               kind="command", done_marker=f"results/runs/{rid}/run.json",
                               cmd=[PY, "-m", "src.train.finetune", "--config", cfg, "--seed", str(h),
                                    "--outer-fold", str(k), "--device", "cuda:0", "--quiet"],
                               match=f"src.train.finetune --config {cfg} --seed {h} --outer-fold {k} ",
                               gate=[release_file(f"FTW_{fam}"), f"results/runs/{enc}/encoder.pt"]))
    return out


def log(msg: str) -> None:
    line = f"[waiter {time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (LOGDIR / "waiter.log").open("a") as fh:
        fh.write(line + "\n")


def event(job: Job, what: str) -> None:
    EVENTS.mkdir(parents=True, exist_ok=True)
    (EVENTS / f"{job.name}.{what}").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")


def gpu_sample() -> dict[int, tuple[float, float, float]]:
    """``{index: (utilisation %, used GB, free GB)}``."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
    res = {}
    for line in out.strip().splitlines():
        i, u, m, f = (x.strip() for x in line.split(","))
        res[int(i)] = (float(u), float(m) / 1024.0, float(f) / 1024.0)
    return res


def recent_rate(job: Job, n: int = 30) -> float | None:
    f = run_dir(job) / "train_log.jsonl"
    if not f.exists():
        return None
    lines = f.read_text().splitlines()[-n:]
    vals = sorted(json.loads(l)["records_per_s"] for l in lines if l.strip())
    return vals[len(vals) // 2] if len(vals) >= 10 else None


def outer_fold_of(job: Job) -> str | None:
    return job.args[job.args.index("--outer-fold") + 1] if "--outer-fold" in job.args else None


def pattern(job: Job) -> str:
    """pgrep/pkill -f regex for this run's processes (folds can share a config)."""
    if job.kind == "command":
        return job.match
    base = f"pretrain_full --config {job.config} --seed {job.seed}"
    k = outer_fold_of(job)
    return base if k is None else f"{base}( --resume)? --outer-fold {k}( |$)"


def alive(pat: str) -> bool:
    return subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0


def kill(pat: str) -> None:
    subprocess.run(["pkill", "-TERM", "-f", pat])
    time.sleep(30)
    subprocess.run(["pkill", "-KILL", "-f", pat])


def run_dir(job: Job) -> Path:
    return ROOT / "results" / "runs" / job.run_id


def finished(job: Job) -> bool:
    if job.kind == "command":  # a JSON marker: its "complete" flag when it has one, else its existence
        try:
            return bool(json.loads((ROOT / job.done_marker).read_text()).get("complete", True))
        except (OSError, ValueError):
            return False
    d = run_dir(job)
    return (d / "run.json").exists() and (d / "encoder.pt").exists()


def progress_mtime(job: Job) -> float:
    f = run_dir(job) / "train_log.jsonl"
    return f.stat().st_mtime if f.exists() else 0.0


def launch_command(job: Job, gpus: list[int]) -> None:
    """A ``kind = "command"`` job (B2: H5 feature caches): pre-link its output in shared storage, then run it."""
    from scripts.experiments.own_encoder_queue import link_features_aug, link_features_tokens

    links = {"features_aug": link_features_aug, "features_tokens": link_features_tokens}
    out = links[job.prelink](job.run_id) if job.prelink else "(run-managed)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)), OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MPLCONFIGDIR="/tmp/mpl_own")
    with (LOGDIR / f"{job.name}.log").open("a") as fh:
        fh.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S')} gpus={gpus} out={out}\n")
        fh.flush()
        subprocess.Popen(["nice", "-n", "5", *job.cmd], cwd=ROOT, env=env, stdout=fh, stderr=fh,
                         start_new_session=True)


def launch(job: Job, gpus: list[int]) -> None:
    g = ",".join(map(str, gpus))
    if job.kind == "command":
        launch_command(job, gpus)
        job.state, job.gpus, job.started, job.launches = "running", gpus, time.time(), job.launches + 1
        log(f"launch {job.name} on GPUs {g} (launch #{job.launches})")
        event(job, f"launch{job.launches}")
        return
    subprocess.Popen(["setsid", "nohup", str(ROOT / "scripts" / "jobs" / "own_encoder_pretrain.sh"), g, job.config,
                      str(job.seed), *job.args], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    job.state, job.gpus, job.started, job.launches = "running", gpus, time.time(), job.launches + 1
    log(f"launch {job.name} on GPUs {g} (launch #{job.launches})")
    event(job, f"launch{job.launches}")
    probe = f"own_encoder_ckpt_eval --run results/runs/{job.run_id}"
    if job.probe and not alive(probe):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[0]), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                   MKL_NUM_THREADS="4", MPLCONFIGDIR="/tmp/mpl_own")
        with (LOGDIR / f"ckpt_eval_{job.name}.log").open("a") as fh:
            subprocess.Popen(["nice", "-n", "5", PY, "-m", "scripts.experiments.own_encoder_ckpt_eval", "--run",
                              f"results/runs/{job.run_id}", "--device", "cuda:0", "--watch", "--poll", "900",
                              "--threads", "4", "--outer-fold", outer_fold_of(job) or "0"],
                             cwd=ROOT, env=env, stdout=fh, stderr=fh, start_new_session=True)


def start_eval(job: Job) -> None:
    q = ROOT / "scripts" / "jobs" / "queues" / f"own_eval_{job.name}.jsonl"
    r = subprocess.run([PY, "-m", "scripts.experiments.own_encoder_queue", "--encoders", job.run_id,
                        *job.eval_args, "--out", str(q)], cwd=ROOT, capture_output=True, text=True)
    log(f"eval queue for {job.name}: {r.stdout.strip()} {r.stderr.strip()[-300:]}")
    if r.returncode:
        job.state = "failed"
        return
    with (LOGDIR / f"runner_own_eval_{job.name}.log").open("a") as fh:
        p = subprocess.Popen(["nice", "-n", "5", PY, "-m", "scripts.jobs.run_jobs", str(q), "--gpus",
                              ",".join(map(str, job.gpus)), "--max-parallel-per-gpu", str(job.eval_per_gpu),
                              "--cpu-budget", str(job.eval_cpu), "--retry", "1"],
                             cwd=ROOT, stdout=fh, stderr=fh, start_new_session=True)
    job.eval_pid, job.state = p.pid, "evaluating"
    event(job, "pretrain_done")


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # reap if it is our child
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass
    return Path(f"/proc/{pid}").exists() and "Z" not in Path(f"/proc/{pid}/stat").read_text().split()[2]


def append_gpus_file(path: Path, gpus: list[int]) -> list[int]:
    """Append ``gpus`` (unique, order kept) to a ``run_jobs --gpus-file`` list, atomically."""
    try:
        cur = [int(t) for t in path.read_text().replace(" ", "").strip().split(",") if t != ""]
    except (OSError, ValueError):
        cur = []
    new = cur + [g for g in gpus if g not in cur]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(",".join(map(str, new)) + "\n")
    os.replace(tmp, path)
    return new


def remaining_hours(job: Job) -> float | None:
    """Hours left at the recent step rate (``None`` when the log is too short)."""
    import yaml

    f = run_dir(job) / "train_log.jsonl"
    rate = recent_rate(job)
    if not f.exists() or not rate:
        return None
    last = json.loads(f.read_text().splitlines()[-1])
    if last["epoch"] <= 0:
        return None
    cfg = yaml.safe_load((ROOT / job.config).read_text())
    records_per_epoch = last["step"] / last["epoch"] * int(cfg["batch_size"])
    return max(float(cfg["epochs"]) - last["epoch"], 0.0) * records_per_epoch / rate / 3600.0


def parse_plan(release: list[str], eval_gpus: list[str], widen: list[str]) -> dict:
    def gl(t: str) -> list[int]:
        return [int(x) for x in t.split(",") if x != ""]
    plan = {"release": {}, "eval_gpus": {}, "widen": []}
    for r in release:
        job, gpus, path = r.split(":", 2)
        plan["release"][job] = (gl(gpus), Path(path) if Path(path).is_absolute() else ROOT / path)
    for e in eval_gpus:
        job, gpus = e.split(":", 1)
        plan["eval_gpus"][job] = gl(gpus)
    for w in widen:
        trig, target, gpus = w.split(":", 2)
        plan["widen"].append((trig, target, gl(gpus)))
    return plan


def apply_handoff(job: Job, jobs: list[Job], plan: dict, excluded: set[int], min_hours: float) -> None:
    """The A7 plan for ``job`` whose pretraining has just finished."""
    if job.name in plan["release"]:
        gpus, path = plan["release"][job.name]
        new = append_gpus_file(path, gpus)
        excluded.update(gpus)
        log(f"{job.name} finished: released GPUs {gpus} to {path} (now {new}); the waiter no longer uses them")
        event(job, "released")
    if job.name in plan["eval_gpus"]:
        job.gpus = list(plan["eval_gpus"][job.name])
    by_name = {j.name: j for j in jobs}
    for trig, target, gpus in plan["widen"]:
        t = by_name.get(target)
        if trig != job.name or t is None:
            continue
        if t.state != "running" or not alive(pattern(t)):
            log(f"widen {target} -> {gpus}: {target} is not training ({t.state}); skipped")
            continue
        left = remaining_hours(t)
        if left is not None and left <= min_hours:
            log(f"widen {target} -> {gpus}: only {left:.1f} h left; skipped")
            continue
        t.relaunch_gpus = list(gpus)
        (run_dir(t) / "STOP").write_text(f"widen to GPUs {gpus} after {job.name} finished\n")
        log(f"widen {target} -> GPUs {gpus}: STOP written ({'?' if left is None else f'{left:.1f}'} h left); "
            "it resumes there at its next epoch boundary")
        event(t, "widen_requested")


def gate_open(job: Job) -> bool:
    return all((ROOT / g).exists() for g in job.gate)


def cancel_requested(job: Job) -> bool:
    """``logs/jobs/own_encoder/CANCEL_<name>``: stop the job for good (a running pretraining run ends at its
    next epoch boundary through STOP and keeps its checkpoint; a command job is killed; a pending one is
    dropped). Used when the wave-A choice leaves a started job serving no case (B2; DECISIONS.md)."""
    return (LOGDIR / f"CANCEL_{job.name}").exists()


def waiting(job: Job) -> bool:
    """Pending, released and not cancelled: holds back later jobs and widening."""
    return job.state == "pending" and gate_open(job) and not cancel_requested(job)


def held_gpus(jobs: list[Job]) -> set[int]:
    """GPUs of the waiter's running jobs, including GPUs reserved for a planned relaunch (widen / migration)."""
    return {g for j in jobs if j.state == "running" for g in (*j.gpus, *j.relaunch_gpus)}


def allowed_worlds(job: Job) -> list[int]:
    """World sizes that keep the global batch exact: divisors of ``batch_size / micro_batch``."""
    import yaml

    cfg = yaml.safe_load((ROOT / job.config).read_text())
    micro = int(job.args[job.args.index("--micro-batch") + 1]) if "--micro-batch" in job.args else int(cfg["micro_batch"])
    q = int(cfg["batch_size"]) // micro
    return [w for w in range(1, q + 1) if q % w == 0]


def widen_target(have: int, n_free: int, widen_max: int, worlds: list[int]) -> int:
    """The largest allowed world above ``have`` reachable with ``n_free`` more GPUs (0: none)."""
    return max((w for w in worlds if have < w <= min(widen_max, have + n_free)), default=0)


def save(jobs: list[Job], streak: dict[int, int], excluded: set[int] | None = None) -> None:
    STATE.write_text(json.dumps({"jobs": [asdict(j) for j in jobs], "free_streak_min": streak,
                                 "excluded_gpus": sorted(excluded or []),
                                 "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["memory", "idle"], default="memory",
                    help="memory (A5, 2026-10-05): >= --min-free-gb free; idle: < max-util %% and < max-mem-gb")
    ap.add_argument("--min-free-gb", type=float, default=24.0)
    ap.add_argument("--m-gpus", type=int, default=2, help="GPUs per arm-M run (2 or 4; global batch unchanged)")
    ap.add_argument("--free-minutes", type=int, default=3)
    ap.add_argument("--max-util", type=float, default=10.0)
    ap.add_argument("--max-mem-gb", type=float, default=8.0)
    ap.add_argument("--grace-s", type=float, default=1200.0)
    ap.add_argument("--max-launches", type=int, default=6)
    ap.add_argument("--only", default="", help="comma-separated job names (default all)")
    ap.add_argument("--release", action="append", default=[], metavar="JOB:GPUS:FILE",
                    help="when JOB's pretraining finishes, append GPUS to FILE and stop using them (A7)")
    ap.add_argument("--eval-gpus", action="append", default=[], metavar="JOB:GPUS",
                    help="run JOB's evaluation on GPUS instead of every GPU it held (A7)")
    ap.add_argument("--widen", action="append", default=[], metavar="TRIGGER:TARGET:GPUS",
                    help="when TRIGGER finishes, move TARGET to GPUS at its next epoch boundary (A7)")
    ap.add_argument("--widen-min-hours", type=float, default=1.0)
    ap.add_argument("--allowed-gpus", default="", help="only ever place runs on these GPUs (default: all)")
    a = ap.parse_args(argv)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    jobs = default_jobs()
    for j in jobs:  # arm M may be widened once the pilot has released its GPUs
        if j.name.startswith("m_"):
            j.n_gpus = a.m_gpus
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j.name in keep]
    if STATE.exists():  # carry over GPU holdings and counters from a previous waiter
        prev = {d["name"]: d for d in json.loads(STATE.read_text())["jobs"]}
        for j in jobs:
            if j.name in prev:
                for k in ("state", "gpus", "started", "launches", "eval_pid", "hold_until", "relaunch_gpus"):
                    if k in prev[j.name]:
                        setattr(j, k, prev[j.name][k])
    for j in jobs:  # adopt runs that are already training (e.g. after a waiter restart)
        if j.state in ("pending", "running") and alive(pattern(j)):
            pids = subprocess.run(["pgrep", "-f", pattern(j)], capture_output=True, text=True).stdout.split()
            gpus: set[int] = set()
            for pid in pids:
                try:
                    env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                except OSError:
                    continue
                for kv in env:
                    if kv.startswith(b"CUDA_VISIBLE_DEVICES="):
                        gpus |= {int(x) for x in kv.split(b"=", 1)[1].decode().split(",") if x}
            j.state, j.gpus, j.started = "running", sorted(gpus), time.time()
            log(f"adopted running {j.name} on GPUs {j.gpus}")
    plan = parse_plan(a.release, a.eval_gpus, a.widen)
    excluded: set[int] = set(json.loads(STATE.read_text()).get("excluded_gpus", [])) if STATE.exists() else set()
    if a.allowed_gpus:
        allowed = {int(x) for x in a.allowed_gpus.split(",") if x != ""}
        excluded |= {g for g in range(16) if g not in allowed}
    if plan["release"] or plan["widen"] or plan["eval_gpus"]:
        log(f"hand-off plan: {plan}; excluded GPUs {sorted(excluded)}")
    streak: dict[int, int] = {}
    avoid: set[int] = set()  # GPUs a job was too slow on; deprioritised
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    log(f"start: jobs {[ (j.name, j.state) for j in jobs]}")
    while not stop["flag"]:
        try:
            sample = gpu_sample()
        except Exception as e:  # noqa: BLE001
            log(f"nvidia-smi failed: {e}")
            time.sleep(60)
            continue
        held = held_gpus(jobs)  # evaluation queues co-locate
        for g, (u, m, fr) in sample.items():
            if a.policy == "memory":  # A5: usable when >= min_free_gb is free, co-location allowed
                ok = fr >= a.min_free_gb
            else:
                ok = u < a.max_util and m < a.max_mem_gb
            streak[g] = streak.get(g, 0) + 1 if (ok and g not in held and g not in excluded) else 0
        now = time.time()
        for j in jobs:
            if cancel_requested(j) and j.state in ("pending", "running"):
                if j.state == "pending":
                    j.state = "cancelled"
                    log(f"{j.name}: cancelled while pending")
                    event(j, "cancelled")
                    continue
                if alive(pattern(j)):
                    if j.kind == "command":
                        kill(pattern(j))
                    elif not (run_dir(j) / "STOP").exists():
                        (run_dir(j) / "STOP").write_text("cancelled (CANCEL file)\n")
                        log(f"{j.name}: cancel requested; STOP written, it ends at its next epoch boundary")
                    continue
                j.state, j.gpus, j.relaunch_gpus = "cancelled", [], []
                log(f"{j.name}: cancelled; its GPUs are free")
                event(j, "cancelled")
                continue
            if j.state == "running":
                if finished(j) and not alive(pattern(j)):
                    log(f"{j.name} pretraining finished")
                    apply_handoff(j, jobs, plan, excluded, a.widen_min_hours)
                    if j.evaluate:
                        start_eval(j)
                    else:
                        j.state, j.gpus = "done", []
                        event(j, "pretrain_done")
                    continue
                if not alive(pattern(j)):
                    if now - j.started < 300:
                        continue  # launcher still resolving the run id
                    done_f = LOGDIR / f"pretrain_{j.run_id}.log.done"
                    if not done_f.exists():
                        done_f = LOGDIR / f"pretrain_{Path(j.config).stem}_s{j.seed}.log.done"
                    rc = done_f.read_text().strip() if done_f.exists() else "?"
                    if j.relaunch_gpus:  # A7: the planned move, co-location with our own evaluation intended
                        target, j.relaunch_gpus = list(j.relaunch_gpus), []
                        log(f"{j.name} stopped (launcher rc={rc}); resuming it on GPUs {target} as planned")
                        launch(j, target)
                        continue
                    log(f"{j.name} process gone (launcher rc={rc}); releasing GPUs {j.gpus} for a relaunch")
                    event(j, f"died{j.launches}")
                    avoid.update(j.gpus)  # e.g. OOM next to another user's job
                    j.state, j.gpus = "pending", []
                    if rc == "3":  # refused: disk space
                        j.hold_until = now + 1800
                    continue
                if j.kind == "command":
                    continue  # no train_log: the rate and hang watchdogs are the pretraining runs'
                rate = recent_rate(j)
                alternatives = [g for g, st in streak.items()
                                if st >= a.free_minutes and g not in held and g not in avoid and g not in j.gpus]
                if (now - j.started > a.grace_s and rate is not None and rate < j.ref_rps / 3
                        and now - progress_mtime(j) < 600 and len(alternatives) < j.n_gpus):
                    if now - j.hold_until > 3600:  # reuse as "last logged" stamp while running
                        log(f"{j.name}: {rate:.0f} records/s < 1/3 of {j.ref_rps:.0f} on GPUs {j.gpus}, but no "
                            "freer GPUs exist; keeping it running")
                        j.hold_until = now
                elif (now - j.started > a.grace_s and rate is not None and rate < j.ref_rps / 3
                        and now - progress_mtime(j) < 600):
                    log(f"{j.name}: {rate:.0f} records/s < 1/3 of {j.ref_rps:.0f} on GPUs {j.gpus}; "
                        "moving to the next freest GPUs")
                    event(j, f"slow{j.launches}")
                    avoid.update(j.gpus)
                    kill(pattern(j))
                    j.state, j.gpus = "pending", []
                    continue
                stale = now - max(progress_mtime(j), j.started)
                if now - j.started > a.grace_s and stale > 2 * j.epoch_s + 600:
                    log(f"{j.name}: train_log stale for {stale:.0f}s (> 2 x {j.epoch_s:.0f}s + 600); restarting")
                    event(j, f"hang{j.launches}")
                    kill(pattern(j))
                    j.state, j.gpus = "pending", []
            elif j.state == "evaluating":
                if not pid_alive(j.eval_pid):
                    log(f"{j.name} evaluation queue finished; releasing GPUs {j.gpus}")
                    j.state, j.gpus = "done", []
                    event(j, "eval_done")
        held = held_gpus(jobs)
        for j in jobs:
            if j.state != "pending" or now < j.hold_until or not gate_open(j):
                continue  # a gated job waits for its RELEASE file and inputs without holding back later jobs
            if j.needs_mimic and not (MIMIC_READY.exists() and "MIMIC_CACHE_READY" in MIMIC_READY.read_text()):
                continue
            if j.launches >= a.max_launches:
                j.state = "failed"
                log(f"{j.name}: {j.launches} launches, giving up")
                event(j, "failed")
                continue
            free = sorted((g for g, s in streak.items() if s >= a.free_minutes and g not in held),
                          key=lambda g: (g in avoid, -sample[g][2], g))
            if len(free) < j.n_gpus:
                break  # priority order: later jobs wait for earlier ones
            gpus = free[: j.n_gpus]
            held |= set(gpus)
            for g in gpus:
                streak[g] = 0
            if finished(j):
                if j.evaluate:
                    j.gpus, j.state = gpus, "running"
                    start_eval(j)
                else:
                    j.state = "done"
                    held -= set(gpus)
            else:
                launch(j, gpus)
        if not any(waiting(j) for j in jobs):  # B2: widen on free GPUs once nothing released is waiting
            for j in jobs:
                if (j.state != "running" or j.kind != "pretrain" or j.widen_max <= len(j.gpus) or j.relaunch_gpus
                        or now - j.started < a.grace_s):
                    continue
                free = sorted((g for g, st in streak.items()
                               if st >= a.free_minutes and g not in held and g not in avoid),
                              key=lambda g: (-sample[g][2], g))
                target = widen_target(len(j.gpus), len(free), j.widen_max, allowed_worlds(j))
                if not target:
                    continue
                left = remaining_hours(j)
                if left is not None and left <= a.widen_min_hours:
                    continue
                j.relaunch_gpus = list(j.gpus) + free[: target - len(j.gpus)]
                held |= set(j.relaunch_gpus)
                (run_dir(j) / "STOP").write_text(f"widen to GPUs {j.relaunch_gpus} (free GPUs, B2)\n")
                log(f"widen {j.name} -> GPUs {j.relaunch_gpus}: STOP written "
                    f"({'?' if left is None else f'{left:.1f}'} h left); it resumes there at its next epoch boundary")
                event(j, "widen_requested")
        save(jobs, streak, excluded)
        if all(j.state in ("done", "failed", "cancelled") for j in jobs):
            log("all jobs done")
            break
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
