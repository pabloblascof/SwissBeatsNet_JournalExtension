"""S4X wave 3 (docs/journal/S4X_DESIGN.md section 6): configs, queues, off-volume storage, pretraining wrapper.

::

    python -m scripts.experiments.s4x_wave3 configs                  # configs/s4x/anchor_dsb{,_demo}.yaml
    python -m scripts.experiments.s4x_wave3 queue --stage 1          # scripts/jobs/queues/s4x_wave3.jsonl
    python -m scripts.experiments.s4x_wave3 queue --stage 2 --arms tcmae_sigreg[,tcmae_e30] \\
        [--pretrain-gpus 0,1,4,5,6,7 --other-gpus 2,3]
    python -m scripts.experiments.s4x_wave3 pretrain --run-id RID -- --config ... --seed S --outer-fold K ...
    python -m scripts.experiments.s4x_wave3 report [--md-dir results/experiments]
    python -m scripts.experiments.s4x_wave3 slot-check [--folds 0]  # registered rule, D-038 form
    python -m scripts.experiments.s4x_wave3 compute                 # slot-hours and train hours so far
    python -m scripts.experiments.s4x_wave3 relay --stage1-pid PID  # freed GPUs -> stage-2 driver

Arms (pre-declared, section 6)
------------------------------
* **W3-1 ``tcmae_e30``** -- ``configs/s4x/tcmae_e30.yaml`` (tcmae, 30 epochs). Control ``none_e30``: the
  existing 30-epoch ``none`` encoders of D-025 (``none_per_lead_b0_e30_f0_s{0,1,2}``, built by
  ``configs/objectives/none.yaml --epochs 30``), re-evaluated through the S4X contract under the
  objective name ``none_e30`` (head runs ``s4x_{anchorhead|demo}_<rid>_f0_s<h>``), so
  ``scripts/experiments/s4x_report.py --arms tcmae_e30 --control none_e30`` pairs them.
* **W3-2 ``tcmae_sigreg``** -- ``configs/s4x/tcmae_sigreg.yaml`` (``src/objectives/s4x_combo.py``).
  Control: the existing ``none`` encoders (``--control none``).
* **W3-3 ``dsb``** -- head only: the anchor recipe with ``head.sampler: duration_stratified``
  (``src/train/head.py``), ``anchor_dsb`` and its demographics variant ``anchor_dsb_demo`` (D-028),
  five folds x three head seeds from the start, paired with ``anchor_rebaseline_f<k>_s<h>`` and
  ``anchor_demo_f<k>_s<h>`` (``s4x_report.py --head-pairs``; clustered by fold).

Stage 1 is fold 0 for W3-1/W3-2 (``s4x_queue`` contract: 3 pretraining seeds x 3 head seeds x {anchor
head, + demographics}) and all of W3-3. Stage 2 (folds 1-4 x 3 pretraining seeds) is built only for the
arms that pass stage 1 (WORKS / SCREEN PASS), with their controls on the same folds; for ``tcmae_e30``
that means new 30-epoch ``none`` encoders on folds 1-4 (``none_per_lead_b0_e30_f<k>_s<s>``).

Storage (user-volume quota, memory note "storage-layout-rules"). No large output of this wave lives on
the user volume: ``queue`` points every feature cache (``data/cache/features/<rid>``), pretraining run
directory and head run directory (``results/runs/<id>``) at an off-volume store through a symlink created
*before* any job runs. New outputs go to scratch (``data/scratch/<same path>``)
while the plan leaves scratch >= 300 GB free, else to ``data/raw/derived/
swissbeatsnet_250hz/{features,runs}/`` (author's instruction, 2026-10-06; stage 1 was placed on the shared
store before it). A path that already exists (a real directory or a symlink) is left as it is.

``pretrain`` wraps ``src.objectives.pretrain`` for a symlinked run directory: ``run_jobs``'s
``clean_on_retry`` refuses paths that resolve outside the repository, so a retry would hit the runner's
non-empty-directory guard. The wrapper empties the run directory itself when it holds no
``encoder.pt`` (a crashed attempt; the runner has no resume), then runs the trainer in-process.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments import s4x_queue as Q  # noqa: E402
from scripts.jobs.make_jobs import job  # noqa: E402

PY = ".venv/bin/python"
#: Off-volume stores (memory note "storage-layout-rules"; author's instruction 2026-10-06): new bulky
#: outputs go to scratch, mirroring the repository layout, while scratch keeps >= MIN_SCRATCH_FREE_GB free;
#: otherwise to the shared derived store. Stage 1 was placed on the shared store before that instruction.
SCRATCH = Path("data/scratch")
STORE = Path("data/derived/swissbeatsnet_250hz")
MIN_SCRATCH_FREE_GB = 300.0
#: Expected size of one output (GB): a 366,185-row CLS + mean feature cache (2 x 13.5 GB), a pretraining run
#: directory (encoder.pt 0.46 GB + log + aux), a head run directory (head.pt + predictions).
SIZE_GB = {"features": 27.0, "pretrain": 0.6, "head": 0.05}
QUEUE_DIR = REPO / "scripts" / "jobs" / "queues"
QNAME = {1: "s4x_wave3", 2: "s4x_wave3_stage2"}
BASE = REPO / "configs" / "anchor_rebaseline.yaml"
CFG_DIR = REPO / "configs" / "s4x"
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
DEMO_LINE = ("# uses demographics concat, standard practice shared with the 2025 winning entries "
             "(DECISIONS.md D-028)\n")

#: Representation arms: name -> (pretraining config, control objective, est. hours per pretraining run).
ARMS: dict[str, tuple[str, str, float]] = {
    "tcmae_e30": ("configs/s4x/tcmae_e30.yaml", "none_e30", 9.0),
    "tcmae_sigreg": ("configs/s4x/tcmae_sigreg.yaml", "none", 3.5),
}
#: The 30-epoch ``none`` control (D-025): its encoders' run ids and how a missing one is trained.
E30_CONTROL = "none_e30"
E30_HOURS = 8.0


def e30_control_rid(fold: int, seed: int) -> str:
    return f"none_per_lead_b0_e30_f{fold}_s{seed}"


def encoder_exists(rid: str) -> bool:
    return (REPO / "results" / "runs" / rid / "encoder.pt").exists()


#: W3-3 head families: run_name -> (demographics, split_suffix, control run_name).
DSB: dict[str, tuple[bool, str, str]] = {
    "anchor_dsb": (False, "dsb", "anchor_rebaseline"),
    "anchor_dsb_demo": (True, "dsb_demo", "anchor_demo"),
}


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #


def offvolume(repo_path: Path, store_dir: Path) -> str:
    """Point ``repo_path`` at ``store_dir/<name>`` (created empty) unless it already exists.

    Returns ``linked`` (symlink created), ``symlink`` (already a symlink; its target is created if
    missing) or ``local`` (a real file or directory already there: left alone)."""
    repo_path = Path(repo_path)
    if repo_path.is_symlink():
        Path(os.path.realpath(repo_path)).mkdir(parents=True, exist_ok=True)
        return "symlink"
    if repo_path.exists():
        return "local"
    target = Path(store_dir) / repo_path.name
    target.mkdir(parents=True, exist_ok=True)
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    repo_path.symlink_to(target, target_is_directory=True)
    return "linked"


def bulky_outputs(jobs: Sequence[dict]) -> list[tuple[Path, str]]:
    """``(repo path, size class)`` for every large output of ``jobs``: feature caches
    (``data/cache/features/<rid>``), pretraining and head run directories (``results/runs/<id>``). The
    representation jobs' run directories are a few KB and stay in the repository."""
    out: list[tuple[Path, str]] = []
    for j in jobs:
        marker = Path(j["done_marker"])
        if j["kind"] == "features":
            out.append((REPO / marker.parent, "features"))
        elif j["kind"] == "pretrain":
            out.append((REPO / marker.parent, "pretrain"))
        elif j["kind"] in ("obj_head", "head"):
            out.append((REPO / marker.parent, "head"))
    return out


def plan_storage(jobs: Sequence[dict], scratch_free_gb: float) -> list[tuple[Path, Path]]:
    """``(repo path, store dir)`` per bulky output. A path that does not exist yet goes to scratch (same
    relative layout as the repository) while the scratch space left after every earlier reservation of
    this plan stays >= ``MIN_SCRATCH_FREE_GB``; otherwise to the shared store (``features/``, ``runs/``).
    Paths that already exist keep whatever they point to (their store dir is informational)."""
    out: list[tuple[Path, Path]] = []
    reserved = 0.0
    for path, size_class in bulky_outputs(jobs):
        shared = STORE / ("features" if size_class == "features" else "runs")
        if path.exists() or path.is_symlink():
            out.append((path, shared))
            continue
        size = SIZE_GB[size_class]
        if scratch_free_gb - reserved - size >= MIN_SCRATCH_FREE_GB:
            reserved += size
            out.append((path, SCRATCH / path.parent.relative_to(REPO)))
        else:
            out.append((path, shared))
    return out


def scratch_free_gb() -> float:
    try:
        return shutil.disk_usage(SCRATCH).free / 2**30
    except OSError:
        return 0.0


def offvolume_paths(jobs: Sequence[dict], free_gb: Optional[float] = None) -> list[tuple[Path, Path]]:
    return plan_storage(jobs, scratch_free_gb() if free_gb is None else free_gb)


#: ``auto``: scratch first above the floor, else shared; ``shared``: every new output on the shared store
#: (author's instruction of 2026-10-09 while scratch is full).
STORES = ("auto", "shared")


def prepare_storage(jobs: Sequence[dict], dry_run: bool = False, store: str = "auto") -> dict[str, int]:
    if store not in STORES:
        raise ValueError(f"store must be one of {STORES}, got {store!r}")
    counts: dict[str, int] = {}
    plan = offvolume_paths(jobs, free_gb=0.0 if store == "shared" else None)
    for path, target in plan:
        where = "scratch" if SCRATCH in target.parents or target == SCRATCH else "shared"
        if dry_run:
            what = "symlink" if path.is_symlink() else ("local" if path.exists() else f"would-link-{where}")
        else:
            what = offvolume(path, target)
            what = f"{what}-{where}" if what == "linked" else what
        counts[what] = counts.get(what, 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Configs (W3-3)
# --------------------------------------------------------------------------- #


def dsb_config(name: str) -> dict[str, Any]:
    demo, suffix, _ctl = DSB[name]
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    cfg["head"]["demographics"] = bool(demo)
    cfg["head"]["sampler"] = "duration_stratified"
    cfg.update({"run_name": name, "task": "S5", "model": "anchor_good_disco", "objective": "mse_align",
                "beta": 1.0, "split_suffix": suffix})
    return cfg


def write_configs() -> list[Path]:
    out = []
    for name, (demo, _suffix, ctl) in DSB.items():
        hdr = (f"# S4X wave 3, W3-3 ({name}): the anchor's features and head recipe with the duration-stratified\n"
               f"# class-balanced sampler (head.sampler: duration_stratified -- classes balanced within the < 8 s and\n"
               f"# >= 8 s strata; docs/journal/S4X_DESIGN.md section 6). Paired with {ctl}_f<k>_s<h>.\n"
               f"# Generated from configs/anchor_rebaseline.yaml by scripts/experiments/s4x_wave3.py; "
               f"regenerate, do not edit.\n" + (DEMO_LINE if demo else ""))
        p = CFG_DIR / f"{name}.yaml"
        text = hdr + yaml.safe_dump(dsb_config(name), sort_keys=False)
        if p.exists() and p.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{p} exists with different content; a changed config changes its config_sha. "
                               "Delete it deliberately if the change is intended.")
        p.write_text(text, encoding="utf-8")
        out.append(p)
    return out


# --------------------------------------------------------------------------- #
# Queues
# --------------------------------------------------------------------------- #


def _wrap_pretrain(j: dict, qname: str) -> dict:
    """``s4x_queue``'s pretraining job through :func:`run_pretrain` (no ``clean_on_retry``)."""
    rid = Path(j["done_marker"]).parent.name
    cmd = list(j["cmd"])
    if cmd[:3] != [PY, "-m", "src.objectives.pretrain"]:
        raise AssertionError(f"unexpected pretraining command {cmd}")
    j = dict(j, cmd=[PY, "-m", "scripts.experiments.s4x_wave3", "pretrain", "--run-id", rid, "--", *cmd[3:]],
             log=f"logs/jobs/{qname}/{j['job_id']}.log")
    j.pop("clean_on_retry", None)
    return j


def _relog(jobs: list[dict], qname: str) -> list[dict]:
    return [dict(j, log=f"logs/jobs/{qname}/{j['job_id']}.log") for j in jobs]


def arm_jobs(arm: str, fold: int, seeds: Sequence[int], qname: str) -> tuple[list[dict], list[dict]]:
    """``(pretraining jobs, downstream jobs)`` of a representation arm on one fold, from the S4X contract."""
    config, _control, hours = ARMS[arm]
    built = Q.build(arm, REPO / config, list(seeds), fold, hours)
    pre = [_wrap_pretrain(j, qname) for j in built if j["kind"] == "pretrain"]
    rest = _relog([j for j in built if j["kind"] != "pretrain"], qname)
    return pre, rest


def e30_control_jobs(fold: int, seeds: Sequence[int], qname: str) -> tuple[list[dict], list[dict]]:
    """The ``none_e30`` control through the contract; pretraining only for encoders that do not exist."""
    pre, rest = [], []
    for s in seeds:
        rid = e30_control_rid(fold, s)
        deps: list[str] = []
        if not encoder_exists(rid):
            pj = job(f"pretrain_{rid}", [PY, "-m", "src.objectives.pretrain", "--config", "configs/objectives/none.yaml",
                                         "--seed", str(s), "--outer-fold", str(fold), "--device", "cuda:0",
                                         "--epochs", "30", "--beta", "0"],
                     gpu_mem_gb=18, cpus=6, done_marker=f"results/runs/{rid}/encoder.pt", queue=qname,
                     kind="pretrain", hours=E30_HOURS, tags=["S4X", E30_CONTROL])
            pre.append(_wrap_pretrain(pj, qname))
            deps = [pj["job_id"]]
        rest += _relog(Q.encoder_jobs(rid, E30_CONTROL, 0.0, fold, depends_on=deps), qname)
    return pre, rest


def dsb_jobs(qname: str, folds: Sequence[int] = FOLDS, seeds: Sequence[int] = SEEDS) -> list[dict]:
    jobs = []
    for k in folds:  # fold-major, so a partial wave already holds whole folds
        for name, (demo, _suffix, _ctl) in DSB.items():
            for s in seeds:
                rid = f"{name}_f{k}_s{s}"
                jobs.append(job(rid, [PY, "-m", "src.run", "--config", f"configs/s4x/{name}.yaml", "--seed", str(s),
                                      "--outer-fold", str(k), "--device", "cuda:0"],
                                gpu_mem_gb=4, cpus=8, done_marker=f"results/runs/{rid}/run.json", queue=qname,
                                kind="head", hours=0.3, tags=["S5", "S4X", "wave3", "dsb", "demo" if demo else "anchorhead"]))
    return jobs


def stage1_jobs() -> list[dict]:
    """Priority order: pretraining (one 30-epoch run first, then the three short combo runs, then the other
    two 30-epoch runs: with one pretraining per GPU this keeps the 2-GPU makespan at its minimum and lets
    W3-2 finish first), the none_e30 control's features, the W3-3 heads, then the arms' downstream jobs."""
    qn = QNAME[1]
    e30_pre, e30_rest = arm_jobs("tcmae_e30", 0, SEEDS, qn)
    co_pre, co_rest = arm_jobs("tcmae_sigreg", 0, SEEDS, qn)
    ctl_pre, ctl_rest = e30_control_jobs(0, SEEDS, qn)
    if ctl_pre:
        raise RuntimeError("stage 1 expects the existing fold-0 none_e30 encoders (D-025)")
    ctl_feat = [j for j in ctl_rest if j["kind"] == "features"]
    ctl_other = [j for j in ctl_rest if j["kind"] != "features"]
    return ([e30_pre[0], *co_pre, *e30_pre[1:]] + ctl_feat + ctl_other + dsb_jobs(qn) + co_rest + e30_rest)


def stage2_jobs(arms: Sequence[str], folds: Sequence[int] = (1, 2, 3, 4), qname: Optional[str] = None) -> list[dict]:
    """Folds 1-4 x 3 pretraining seeds for the passing arms (+ the 30-epoch control where needed); the
    ``none`` control of W3-2 exists on every fold (D-037 confirmation). ``qname`` names the queue (its
    log directory); W3-2's confirmation used the default, W3-1's ``s4x_wave3_stage2_e30``."""
    qn = qname or QNAME[2]
    pre: list[dict] = []
    rest: list[dict] = []
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; one of {sorted(ARMS)}")
    for k in folds:
        for arm in arms:
            p, r = arm_jobs(arm, k, SEEDS, qn)
            pre += p
            rest += r
            if ARMS[arm][1] == E30_CONTROL:
                p, r = e30_control_jobs(k, SEEDS, qn)
                pre += p
                rest += r
    return pre + rest


def pin_gpus(jobs: list[dict], pretrain_gpus: Optional[Sequence[int]] = None,
             other_gpus: Optional[Sequence[int]] = None) -> list[dict]:
    """Set ``run_jobs``'s per-job ``gpus`` field: pretraining on ``pretrain_gpus`` (e.g. freshly freed,
    uncontended GPUs), every other job on ``other_gpus``. ``None`` leaves a kind unpinned."""
    out = []
    for j in jobs:
        allowed = pretrain_gpus if j["kind"] == "pretrain" else other_gpus
        out.append(dict(j, gpus=sorted({int(g) for g in allowed})) if allowed else dict(j))
    return out


def write_queue(jobs: list[dict], qname: str, dry_run: bool = False, store: str = "auto") -> Path:
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate job ids")
    counts = prepare_storage(jobs, dry_run=dry_run, store=store)
    path = QUEUE_DIR / f"{qname}.jsonl"
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for j in jobs:
                fh.write(json.dumps(j, sort_keys=True) + "\n")
    est = sum(j["gpu_hours_est"] for j in jobs)
    print(f"[s4x_wave3] {path}{' (dry run)' if dry_run else ''}: {len(jobs)} jobs, ~{est:.1f} job-h "
          f"(pretraining {sum(j['gpu_hours_est'] for j in jobs if j['kind'] == 'pretrain'):.1f}); storage {counts}")
    return path


# --------------------------------------------------------------------------- #
# GPU relay between the stage-1 and stage-2 drivers
# --------------------------------------------------------------------------- #

#: GPUs the stage-1 driver keeps; anything else written into its GPU file is passed on to stage 2.
RELAY_KEEP = (2, 3)


def gpu_list(text: Optional[str]) -> list[int]:
    """Every integer in a GPU file's text (comma, space or newline separated), sorted and unique."""
    import re

    return sorted({int(t) for t in re.findall(r"\d+", text or "")})


def relay_step(s1_text: str, s2_text: str, stage1_alive: bool,
               keep: Sequence[int] = RELAY_KEEP) -> tuple[str, str]:
    """One relay decision: ``(new stage-1 file text, new stage-2 file text)``.

    GPUs other than ``keep`` that appear in the stage-1 file (the own-encoder side appends freed GPUs
    there) move to the stage-2 file, and the stage-1 file is reset to ``keep``: the stage-1 driver keeps
    2,3 only, so its remaining jobs never share a GPU with stage-2 pretraining. Once the stage-1 driver
    has exited, ``keep`` joins the stage-2 set (stage 2's features and heads are pinned to 2,3)."""
    s1, s2 = set(gpu_list(s1_text)), set(gpu_list(s2_text))
    extra = s1 - set(keep)
    s2 |= extra
    if not stage1_alive:
        s2 |= set(keep)
    fmt = lambda g: ",".join(str(x) for x in sorted(g))  # noqa: E731
    return (fmt(set(keep) & s1 or set(keep)) if extra else s1_text), (fmt(s2) if s2 else s2_text)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_relay(stage1_pid: int, s1_path: Path, s2_path: Path, queue: Path, driver_args: list[str],
              log: Path, poll: float = 5.0, max_polls: Optional[int] = None) -> int:
    """Relay loop (module docstring). Launches the stage-2 driver (detached) the first time the stage-2
    file names a GPU; returns when that driver has exited (its exit code), or after ``max_polls``."""
    import subprocess
    import time

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    driver = None
    polls = 0
    while max_polls is None or polls < max_polls:
        polls += 1
        a = alive(stage1_pid)
        s1 = s1_path.read_text(encoding="utf-8").strip() if s1_path.exists() else ""
        s2 = s2_path.read_text(encoding="utf-8").strip() if s2_path.exists() else ""
        n1, n2 = relay_step(s1, s2, a)
        if n1 != s1 and s1_path.exists():
            _atomic_write(s1_path, n1)
            print(f"[relay {time.strftime('%H:%M:%S')}] stage-1 GPUs {s1!r} -> {n1!r}", flush=True)
        if n2 != s2:
            _atomic_write(s2_path, n2)
            print(f"[relay {time.strftime('%H:%M:%S')}] stage-2 GPUs {s2!r} -> {n2!r}", flush=True)
        if driver is None and gpu_list(n2):
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(REPO / PY), "-m", "scripts.jobs.run_jobs", str(queue), "--gpus",
                   ",".join(str(g) for g in gpu_list(n2)), "--gpus-file", str(s2_path), *driver_args]
            driver = subprocess.Popen(cmd, cwd=str(REPO), stdout=open(log, "a"), stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
            print(f"[relay {time.strftime('%H:%M:%S')}] started stage-2 driver pid {driver.pid}: {' '.join(cmd)}",
                  flush=True)
        if driver is not None and driver.poll() is not None:
            print(f"[relay {time.strftime('%H:%M:%S')}] stage-2 driver exited {driver.returncode}", flush=True)
            return int(driver.returncode)
        time.sleep(poll)
    return 0


# --------------------------------------------------------------------------- #
# Pretraining wrapper
# --------------------------------------------------------------------------- #


def clean_partial_run(run_dir: Path) -> list[str]:
    """Empty ``run_dir`` (through its symlink) when it holds no ``encoder.pt``; returns what was removed.
    Only a directory under ``results/runs`` is touched."""
    run_dir = Path(run_dir)
    if run_dir.parent.resolve() != (REPO / "results" / "runs").resolve():
        raise ValueError(f"{run_dir} is not a results/runs directory")
    if not run_dir.exists() or (run_dir / "encoder.pt").exists():
        return []
    removed = []
    for child in sorted(Path(os.path.realpath(run_dir)).iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed.append(child.name)
    return removed


def run_pretrain(run_id: str, argv: list[str]) -> int:
    run_dir = REPO / "results" / "runs" / run_id
    if (run_dir / "encoder.pt").exists():
        print(f"[s4x_wave3] {run_id}: encoder.pt exists; nothing to do", flush=True)
        return 0
    removed = clean_partial_run(run_dir)
    if removed:
        print(f"[s4x_wave3] {run_id}: removed a previous attempt's {removed}", flush=True)
    from src.objectives import pretrain

    pretrain.main([*argv, "--run-id", run_id])
    return 0


# --------------------------------------------------------------------------- #
# Single-slot check (REGISTRATION.md section 3 in its D-038 form) and compute
# --------------------------------------------------------------------------- #

#: D-038 form of the registered rule: primary L2 near-normal, the P3-type guard on L2_hard, P5 worst group.
SLOT_SETS = {"primary": "L2_P2_near_normal", "guard": "L2_hard", "p5": "P5_worst_group"}
ANCHOR_RUNS = r"anchor_rebaseline_f{fold}_s\d+"


def _folds_re(folds: Sequence[int]) -> str:
    return "(?:" + "|".join(str(int(k)) for k in sorted(set(folds))) + ")"


def _latest(rows: list[dict], pattern: str) -> dict[str, dict[str, dict]]:
    """``{eval_set: {run_id: row}}`` (tpr_at_5) for run ids fully matching ``pattern``; latest row wins."""
    import re

    pat = re.compile(rf"^{pattern}$")
    out: dict[str, dict[str, dict]] = {}
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        if r.get("metric") == "tpr_at_5" and r.get("eval_set") in SLOT_SETS.values() and pat.match(r["run_id"]):
            out.setdefault(r["eval_set"], {})[r["run_id"]] = r
    return out


def slot_check(candidates: dict[str, str], rows: Optional[list[dict]] = None,
               folds: Sequence[int] = (0,)) -> dict[str, Any]:
    """The registered single-slot rule in its D-038 form, for wave-3 candidates (run-id regexes) pooled
    over ``folds`` (fold 0 as in D-038; all five as in D-043).

    A candidate qualifies when the mean of its runs' ``L2_P2_near_normal`` ``ci_low`` exceeds the anchor's
    point estimate (mean of its runs on the same folds), its ``L2_hard`` mean is not below the anchor's
    mean ``ci_low``, and its ``P5_worst_group`` mean is not below the anchor's mean -- the convention that
    reproduces D-038 and D-043 (``scripts/paper/handoff_tables.py::selection``). Registry rows only."""
    import numpy as np

    if rows is None:
        from src.eval.registry import read

        rows = list(read())
    a = _latest(rows, ANCHOR_RUNS.format(fold=_folds_re(folds)))

    def stats(d: dict[str, dict[str, dict]]) -> Optional[dict[str, dict[str, float]]]:
        if not all(d.get(es) for es in SLOT_SETS.values()):
            return None
        return {k: {"mean": float(np.mean([r["value"] for r in d[es].values()])),
                    "ci_low_mean": float(np.mean([r["ci_low"] for r in d[es].values()])), "n": len(d[es])}
                for k, es in SLOT_SETS.items()}

    anchor = stats(a)
    out: dict[str, Any] = {"folds": sorted(set(folds)), "anchor": anchor, "candidates": {}, "qualifiers": []}
    for name, pattern in candidates.items():
        st = stats(_latest(rows, pattern))
        if anchor is None or st is None:
            out["candidates"][name] = {"note": "no rows"}
            continue
        ok = (st["primary"]["ci_low_mean"] > anchor["primary"]["mean"]
              and st["guard"]["mean"] >= anchor["guard"]["ci_low_mean"]
              and st["p5"]["mean"] >= anchor["p5"]["mean"])
        out["candidates"][name] = {**st, "qualifies": bool(ok)}
        if ok:
            out["qualifiers"].append(name)
    return out


def wave3_candidates(folds: Sequence[int] = (0,)) -> dict[str, str]:
    """Run-id patterns of every wave-3 configuration on ``folds`` (both head types where they exist)."""
    f = _folds_re(folds)
    out = {}
    for arm in ARMS:
        for head in ("anchorhead", "demo"):
            out[f"{arm}/{head}"] = rf"s4x_{head}_{arm}_per_lead_b0_f{f}_s\d+_f{f}_s\d+"
    for name in DSB:
        out[name] = rf"{name}_f{f}_s\d+"
    return out


def compute(status_dir: Path = REPO / "scripts" / "jobs" / "status") -> dict[str, Any]:
    """Slot-hours by job kind from the wave-3 status files (wall clock per job, as section 17 of the
    experiments handoff counts them) and the pretraining ``train_seconds`` of finished runs."""
    out: dict[str, Any] = {}
    for stage, qn in QNAME.items():
        p = status_dir / f"{qn}.json"
        if not p.exists():
            continue
        st = json.loads(p.read_text(encoding="utf-8"))
        kinds: dict[str, float] = {}
        train_h = 0.0
        for jid, j in st["jobs"].items():
            kinds[j["kind"]] = kinds.get(j["kind"], 0.0) + float(j.get("wall_s") or 0.0) / 3600.0
            if j["kind"] == "pretrain" and j["state"] in ("done", "skipped"):
                rj = REPO / "results" / "runs" / jid[len("pretrain_"):] / "run.json"
                if rj.exists():
                    train_h += float(json.loads(rj.read_text())["train_seconds"]) / 3600.0
        out[qn] = {"slot_h_by_kind": {k: round(v, 2) for k, v in sorted(kinds.items())},
                   "slot_h": round(sum(kinds.values()), 2), "pretrain_train_h": round(train_h, 2),
                   "counts": st.get("counts")}
    return out


# --------------------------------------------------------------------------- #
# Read-out
# --------------------------------------------------------------------------- #


#: S1.9 frames (D-052 items 2-3, D-058) read beside the pre-declared rule: the provenance-clean co-primary
#: (CODE-only positives), the duration-controlled P3/P5 rebuilds; ``s19_report.ARM_METRICS`` plus P5 mean.
S19_EXTRA = [("L2_P5_mean_group", "tpr_at_5")]


def s19_head_pairs_section(pairs: Sequence[tuple[str, str]], rows: Optional[list[dict]] = None) -> list[str]:
    """``s19_report.arm_section`` for head-only arms: pairs by (fold, head seed), clustered by fold, with the
    tie counts and exact sign-flip p (``s19_report.exactness``). Registry rows only (the S1.9 backfill)."""
    from scripts.experiments import s19_report as S19
    from scripts.experiments import s4x_report as R

    if rows is None:
        rows = list(R.read(R.REGISTRY_PATH))
    lines = ["# Provenance-clean frames (S1.9; D-052, D-058) -- beside the pre-declared rule, never part of it", ""]
    for arm, control in pairs:
        a, c = R.collect_runs(rows, arm), R.collect_runs(rows, control)
        lines += [f"## {arm} − {control} (pairs by fold and head seed; clusters = folds)", "",
                  "| eval_set / metric | arm | control | diff | cluster 95% (p) | fold 95% (p) "
                  "| pairs / clusters / folds | exact sign-flip p cluster / fold (min fold) | zero pairs "
                  "| zero clusters / folds | fold means |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in list(S19.ARM_METRICS) + S19_EXTRA:
            av, cv = a.get(m, {}), c.get(m, {})
            lines.append(f"| {m[0]} / {m[1]} | {S19._arm_cells(R.paired(av, cv, 'pair'))} | "
                         f"{S19._exact_cells(S19.exactness(av, cv, 'pair'))} |")
        lines.append("")
    return lines


def report(md_dir: Optional[Path] = None, folds: Optional[set[int]] = None, tag: str = "stage1") -> str:
    from scripts.experiments import s19_report as S19
    from scripts.experiments import s4x_report as R

    rows = list(R.read(R.REGISTRY_PATH))
    s19 = ["# Provenance-clean frames (S1.9; D-052, D-058) -- beside the pre-declared rule, never part of it", ""]
    parts = [R.report(["tcmae_e30"], control=E30_CONTROL, folds=folds) + "\n\n" + "\n".join(
                 s19 + S19.arm_section(rows, ["tcmae_e30"], E30_CONTROL,
                                       metrics=tuple(S19.ARM_METRICS) + tuple(S19_EXTRA), folds=folds)),
             R.report(["tcmae_sigreg"], control="none", folds=folds) + "\n\n" + "\n".join(
                 s19 + S19.arm_section(rows, ["tcmae_sigreg"], "none",
                                       metrics=tuple(S19.ARM_METRICS) + tuple(S19_EXTRA), folds=folds)),
             R.head_pairs_report([(name, ctl) for name, (_d, _s, ctl) in DSB.items()]) + "\n\n" + "\n".join(
                 s19_head_pairs_section([(name, ctl) for name, (_d, _s, ctl) in DSB.items()], rows))]
    if md_dir is not None:
        md_dir.mkdir(parents=True, exist_ok=True)
        for text, stem in zip(parts, (f"tcmae_e30_{tag}", f"tcmae_sigreg_{tag}", "dsb")):
            (md_dir / f"s4x_w3_{stem}.md").write_text(text + "\n", encoding="utf-8")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["pretrain"]:
        ap = argparse.ArgumentParser(prog="s4x_wave3 pretrain")
        ap.add_argument("--run-id", required=True)
        if "--" not in argv:
            ap.error("pass the src.objectives.pretrain arguments after --")
        cut = argv.index("--")
        a = ap.parse_args(argv[1:cut])
        return run_pretrain(a.run_id, argv[cut + 1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs")
    q = sub.add_parser("queue")
    q.add_argument("--stage", type=int, choices=(1, 2), default=1)
    q.add_argument("--arms", default="", help="stage 2: comma-separated passing arms")
    q.add_argument("--pretrain-gpus", default="", help="pin pretraining jobs to these GPUs (run_jobs 'gpus')")
    q.add_argument("--other-gpus", default="", help="pin every other job to these GPUs")
    q.add_argument("--queue-name", default=None, help="stage 2: queue name (default s4x_wave3_stage2)")
    q.add_argument("--store", choices=STORES, default="auto",
                   help="auto: scratch above the 300 GB floor, else shared; shared: always the shared store")
    q.add_argument("--dry-run", action="store_true", help="print the plan; write no queue, create no symlink")
    r = sub.add_parser("report")
    r.add_argument("--md-dir", type=Path, default=None)
    r.add_argument("--folds", default=None, help="W3-1/W3-2 folds (default: all found)")
    r.add_argument("--tag", default="stage1")
    rl = sub.add_parser("relay", help="hand freed GPUs to the stage-2 driver (module docstring)")
    rl.add_argument("--stage1-pid", type=int, required=True)
    rl.add_argument("--stage1-gpus-file", type=Path, default=REPO / "logs" / "jobs" / f"{QNAME[1]}.gpus")
    rl.add_argument("--stage2-gpus-file", type=Path, default=REPO / "logs" / "jobs" / f"{QNAME[2]}.gpus")
    rl.add_argument("--driver-log", type=Path, default=REPO / "logs" / "jobs" / f"{QNAME[2]}.log")
    rl.add_argument("--driver-args", default="--max-parallel-per-gpu 3 --gpu-mem-gb 40 --cpu-budget 32 "
                                              "--retry 1 --poll-interval 10")
    sc = sub.add_parser("slot-check")
    sc.add_argument("--folds", default="0", help="comma-separated folds pooled (0 as D-038; 0,1,2,3,4 as D-043)")
    sub.add_parser("compute")
    a = ap.parse_args(argv)
    if a.cmd == "configs":
        for p in write_configs():
            print(p.relative_to(REPO))
        return 0
    if a.cmd == "queue":
        def ints(text: str) -> Optional[list[int]]:
            return [int(g) for g in text.split(",") if g] or None

        pins = dict(pretrain_gpus=ints(a.pretrain_gpus), other_gpus=ints(a.other_gpus))
        if a.stage == 1:
            write_queue(pin_gpus(stage1_jobs(), **pins), QNAME[1], dry_run=a.dry_run, store=a.store)
        else:
            arms = [x for x in a.arms.split(",") if x]
            if not arms:
                ap.error("stage 2 needs --arms")
            qn = a.queue_name or QNAME[2]
            if (QUEUE_DIR / f"{qn}.jsonl").exists() and not a.dry_run and a.queue_name is None:
                ap.error(f"{qn}.jsonl exists (an earlier confirmation); pass --queue-name for a new one")
            write_queue(pin_gpus(stage2_jobs(arms, qname=qn), **pins), qn, dry_run=a.dry_run, store=a.store)
        return 0
    if a.cmd == "report":
        folds = {int(f) for f in a.folds.split(",")} if a.folds else None
        print(report(a.md_dir, folds, a.tag))
        return 0
    if a.cmd == "relay":
        return run_relay(a.stage1_pid, a.stage1_gpus_file, a.stage2_gpus_file, QUEUE_DIR / f"{QNAME[2]}.jsonl",
                         a.driver_args.split(), a.driver_log)
    if a.cmd == "slot-check":
        folds = [int(f) for f in a.folds.split(",") if f]
        print(json.dumps(slot_check(wave3_candidates(folds), folds=folds), indent=1))
        return 0
    if a.cmd == "compute":
        print(json.dumps(compute(), indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
