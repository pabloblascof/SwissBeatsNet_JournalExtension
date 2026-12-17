"""A multi-GPU job queue for this branch's sweeps, standard library only.

Why this exists: the S0.1 / S3 / S4.1 / S6.2 sweeps are hundreds of
independent ``python -m ...`` invocations that each want one GPU, a few CPUs
and a log file. Running them by hand loses track of what finished; a
scheduler like Slurm is not available on this host. This driver reads a JSONL
queue (written by ``scripts/jobs/make_jobs.py``), places jobs on the least
loaded GPU, records every outcome in a status JSON, retries failures, honours
``depends_on`` between jobs and skips whatever already has its done marker,
so the same queue can be re-launched after an interruption and only the
missing work runs.

Queue format -- one JSON object per line::

    {"job_id": "rebaseline_f0_s0",
     "cmd": ["python", "-m", "src.run", "--config", "...", "--seed", "0"],
     "gpu_mem_gb": 4.0, "cpus": 8,
     "done_marker": "results/runs/anchor_rebaseline_f0_s0/run.json",
     "log": "logs/jobs/rebaseline/rebaseline_f0_s0.log",
     "depends_on": ["other_job_id", ...],      # optional
     "tags": ["rebaseline"],                   # optional, for --only-tag
     "done_marker_json": {"complete": true},   # optional: marker must be JSON
                                               #   with these key/value pairs
     "clean_on_retry": ["results/runs/x"],     # optional: removed before a
                                               #   re-attempt (see below)
     "gpus": [0, 1]}                           # optional: the only GPUs this job
                                               #   may be placed on (see below)

Placement rules, in order: a job is *skipped* when its ``done_marker`` is
satisfied (the file exists and, when ``done_marker_json`` is given, parses as
JSON containing every listed key with the listed value) -- this is checked
before dependencies, so finished work is never blocked by an unfinished or
failed dependency; it is *eligible* when every ``depends_on`` job is done or
skipped (a failed dependency blocks it permanently and counts as a failure);
it *runs* when a GPU has
fewer than ``--max-parallel-per-gpu`` of our jobs, our reserved memory on that
GPU plus ``gpu_mem_gb`` fits under the GPU's capacity, ``nvidia-smi`` (when
present and not disabled) reports at least ``gpu_mem_gb`` free -- or at least
``--min-free-gb`` when that is larger (a floor for sharing GPUs with other
users' jobs: a job is never placed where it would leave them less headroom) --
and the CPU budget has ``cpus`` left. Jobs are considered in queue order, so an early job
that cannot be placed does not stop a later one that can (the queue is a
priority order, not a barrier). The least loaded GPU is the one running the
fewest of our jobs, ties broken by least reserved memory then lowest index.

A job with ``gpus`` is placed only on those of the driver's current GPUs; while
none of them is in the set it waits (with ``--gpus-file`` the set may still
grow), and without ``--gpus-file`` such a job is blocked as unplaceable. A job
without ``gpus`` may go to any GPU, as before.

Every child gets ``CUDA_VISIBLE_DEVICES=<gpu>``, ``OMP_NUM_THREADS=<cpus>``
(and the MKL/OpenBLAS equivalents), ``MPLCONFIGDIR``, ``<root>/.venv/bin``
prepended to ``PATH`` when that directory exists, and ``cwd`` = the repo root;
a relative ``cmd[0]`` containing a slash (``.venv/bin/python``) is resolved
against the root so the queue pins its interpreter. stdout and stderr go to
the job's log (appended, with a header per attempt). A relative
``done_marker``/``log`` is resolved against the repo root.

Outcomes: exit 0 with the done marker satisfied is ``done``; exit 0 *without*
it is ``failed`` (the producer did not write what its dependents need), and is
not retried. A non-zero exit is retried up to ``--retry`` times; before each
re-attempt the job's ``clean_on_retry`` paths are removed when they resolve
inside the root (for producers such as ``src.objectives.pretrain`` that refuse
a non-empty run directory), never when the done marker is already satisfied.
The status file ``scripts/jobs/status/<queue-name>.json`` is rewritten on
every poll. SIGTERM / SIGINT terminate the children (their whole process
group, then SIGKILL after a grace period), record ``killed`` and exit 130.
The exit code is 1 if any job failed or was blocked, else 0.

CLI::

    python scripts/jobs/run_jobs.py scripts/jobs/queues/rebaseline.jsonl \\
        --gpus 0,1,2 --max-parallel-per-gpu 2 --cpu-budget 48 --retry 1
    python scripts/jobs/run_jobs.py QUEUE --dry-run            # plan only
    python scripts/jobs/run_jobs.py QUEUE --only-tag pretrain  # subset by tag
    python scripts/jobs/run_jobs.py QUEUE --gpus 2,3 --gpus-file logs/jobs/QUEUE.gpus

``--gpus-file`` (optional) is re-read at every poll: a comma-separated list
of GPU indices that replaces the current set, so a running driver can be
given more (or fewer) GPUs without being restarted -- restarting would
terminate its running jobs. While the file is missing or unparsable the
current set is kept. Jobs already running keep their GPU; a GPU dropped from
the set only stops receiving new jobs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATUS_DIR = REPO_ROOT / "scripts" / "jobs" / "status"

STATES = ("pending", "running", "done", "failed", "skipped", "blocked", "killed")
FINAL_OK = ("done", "skipped")


class QueueError(ValueError):
    """The queue file is malformed: bad JSON, missing fields, duplicate or unknown job ids."""


@dataclass
class Job:
    """One queue line plus its runtime bookkeeping."""

    job_id: str
    cmd: list[str]
    gpu_mem_gb: float
    cpus: int
    done_marker: Path
    log: Path
    depends_on: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    kind: str = ""
    done_marker_json: Optional[dict[str, Any]] = None
    clean_on_retry: list[Path] = field(default_factory=list)
    gpus: Optional[list[int]] = None
    # runtime
    state: str = "pending"
    gpu: Optional[int] = None
    attempts: int = 0
    returncode: Optional[int] = None
    start: Optional[float] = None
    end: Optional[float] = None
    wall_s: float = 0.0
    proc: Optional[subprocess.Popen] = None
    reason: Optional[str] = None

    def status(self) -> dict[str, Any]:
        return {
            "state": self.state, "gpu": self.gpu, "attempts": self.attempts,
            "returncode": self.returncode, "start": self.start, "end": self.end,
            "wall_s": round(self.wall_s, 3), "log": str(self.log), "done_marker": str(self.done_marker),
            "depends_on": list(self.depends_on), "tags": list(self.tags), "kind": self.kind,
            "gpu_mem_gb": self.gpu_mem_gb, "cpus": self.cpus, "reason": self.reason,
            "done_marker_json": self.done_marker_json, "clean_on_retry": [str(p) for p in self.clean_on_retry],
            "allowed_gpus": self.gpus,
        }

    def marker_satisfied(self) -> bool:
        """``done_marker`` exists and, when ``done_marker_json`` is set, is JSON
        whose top level carries every required key with the required value.
        A marker that is missing, unparsable or contradicts the predicate is
        not satisfied (e.g. ``src.data.features`` writes ``meta.json`` with
        ``complete: false`` after a partial run)."""
        if not self.done_marker.exists():
            return False
        if not self.done_marker_json:
            return True
        try:
            payload = json.loads(self.done_marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        return all(k in payload and payload[k] == v for k, v in self.done_marker_json.items())


# ---------------------------------------------------------------------------
# Queue loading
# ---------------------------------------------------------------------------


def _resolve(p: str | Path, root: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else root / p


def parse_job(obj: dict[str, Any], root: Path) -> Job:
    """Validate one queue line; ``QueueError`` names the offending field."""
    for key in ("job_id", "cmd", "gpu_mem_gb", "cpus", "done_marker", "log"):
        if key not in obj:
            raise QueueError(f"job {obj.get('job_id', '?')!r} lacks required field {key!r}")
    cmd = obj["cmd"]
    if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) for c in cmd):
        raise QueueError(f"job {obj['job_id']!r}: cmd must be a non-empty list of strings")
    deps = obj.get("depends_on") or []
    tags = obj.get("tags") or []
    clean = obj.get("clean_on_retry") or []
    if not isinstance(deps, list) or not isinstance(tags, list) or not isinstance(clean, list):
        raise QueueError(f"job {obj['job_id']!r}: depends_on, tags and clean_on_retry must be lists")
    marker_json = obj.get("done_marker_json")
    if marker_json is not None and not isinstance(marker_json, dict):
        raise QueueError(f"job {obj['job_id']!r}: done_marker_json must be an object")
    allowed = obj.get("gpus")
    if allowed is not None and (not isinstance(allowed, list) or not allowed
                                or not all(isinstance(g, int) and not isinstance(g, bool) for g in allowed)):
        raise QueueError(f"job {obj['job_id']!r}: gpus must be a non-empty list of GPU indices")
    return Job(
        job_id=str(obj["job_id"]), cmd=list(cmd), gpu_mem_gb=float(obj["gpu_mem_gb"]),
        cpus=int(obj["cpus"]), done_marker=_resolve(obj["done_marker"], root),
        log=_resolve(obj["log"], root), depends_on=[str(d) for d in deps],
        tags=[str(t) for t in tags], kind=str(obj.get("kind", "")),
        done_marker_json=dict(marker_json) if marker_json else None,
        clean_on_retry=[_resolve(str(c), root) for c in clean],
        gpus=[int(g) for g in allowed] if allowed is not None else None,
    )


def load_queue(path: Path, root: Path = REPO_ROOT) -> list[Job]:
    """Read a JSONL queue, in order; unique ids, every dependency present and acyclic."""
    jobs: list[Job] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise QueueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
            job = parse_job(obj, root)
            if job.job_id in seen:
                raise QueueError(f"{path}:{lineno}: duplicate job_id {job.job_id!r}")
            seen.add(job.job_id)
            jobs.append(job)
    for job in jobs:
        for dep in job.depends_on:
            if dep not in seen:
                raise QueueError(f"job {job.job_id!r} depends on unknown job {dep!r}")
            if dep == job.job_id:
                raise QueueError(f"job {job.job_id!r} depends on itself")
    _check_acyclic(jobs)
    return jobs


def _check_acyclic(jobs: list[Job]) -> None:
    by_id = {j.job_id: j for j in jobs}
    colour: dict[str, int] = {}

    def visit(jid: str, stack: list[str]) -> None:
        c = colour.get(jid, 0)
        if c == 1:
            raise QueueError(f"dependency cycle: {' -> '.join(stack + [jid])}")
        if c == 2:
            return
        colour[jid] = 1
        for dep in by_id[jid].depends_on:
            visit(dep, stack + [jid])
        colour[jid] = 2

    for j in jobs:
        visit(j.job_id, [])


def filter_tags(jobs: list[Job], only_tags: list[str]) -> list[Job]:
    """Keep jobs carrying any of ``only_tags``. Dependencies on dropped jobs are
    replaced by a check of the dropped job's done marker (satisfied if it
    exists, otherwise the dependent job is blocked at launch time). A kept job
    whose own marker is already satisfied is never blocked this way."""
    if not only_tags:
        return jobs
    wanted = set(only_tags)
    kept = [j for j in jobs if wanted & set(j.tags)]
    dropped = {j.job_id: j for j in jobs if not (wanted & set(j.tags))}
    for j in kept:
        own_done = j.marker_satisfied()
        for dep in list(j.depends_on):
            if dep in dropped:
                j.depends_on.remove(dep)
                if not own_done and not dropped[dep].marker_satisfied():
                    j.reason = (j.reason or "") + f"dependency {dep} excluded by --only-tag and not done; "
                    j.state = "blocked"
                    j.end = time.time()
    return kept


# ---------------------------------------------------------------------------
# GPU / CPU accounting
# ---------------------------------------------------------------------------


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def query_gpu_memory(indices: list[int]) -> dict[int, tuple[float, float]]:
    """``{index: (free_gb, total_gb)}`` from nvidia-smi; ``{}`` when it is missing or fails."""
    if not nvidia_smi_available():
        return {}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return {}
    result: dict[int, tuple[float, float]] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx, free_mib, total_mib = int(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        if idx in indices:
            result[idx] = (free_mib / 1024.0, total_mib / 1024.0)
    return result


class Scheduler:
    """Holds the queue, the resource state and the launch/poll logic."""

    def __init__(self, jobs: list[Job], gpus: list[int], *, max_parallel_per_gpu: int, cpu_budget: int,
                 retry: int, poll_interval: float, status_path: Path, root: Path = REPO_ROOT,
                 use_smi: bool = True, gpu_capacity_gb: Optional[float] = None, queue_name: str = "queue",
                 verbose: bool = True, grace_s: float = 10.0, gpus_file: Optional[Path] = None,
                 min_free_gb: float = 0.0) -> None:
        self.jobs = jobs
        self.by_id = {j.job_id: j for j in jobs}
        self.gpus = list(gpus)
        self.max_parallel = max_parallel_per_gpu
        self.cpu_budget = cpu_budget
        self.retry = retry
        self.poll_interval = poll_interval
        self.status_path = status_path
        self.root = root
        self.use_smi = use_smi and nvidia_smi_available()
        self.gpu_capacity_gb = gpu_capacity_gb
        self.min_free_gb = float(min_free_gb or 0.0)
        self.queue_name = queue_name
        self.verbose = verbose
        self.grace_s = grace_s
        self.started = time.time()
        self.stop_requested = False
        self.smi_total: dict[int, float] = {}
        if self.use_smi:
            self.smi_total = {k: v[1] for k, v in query_gpu_memory(self.gpus).items()}
        self.gpus_file = Path(gpus_file) if gpus_file is not None else None
        self.refresh_gpus()

    def refresh_gpus(self) -> None:
        """Replace the GPU set from ``--gpus-file`` when it holds a valid, different list."""
        if self.gpus_file is None:
            return
        try:
            text = self.gpus_file.read_text(encoding="utf-8").strip()
        except OSError:
            return
        try:
            gpus = parse_gpus(text)
        except (ValueError, argparse.ArgumentTypeError):
            self.say(f"ignoring {self.gpus_file}: not a GPU list ({text[:40]!r})")
            return
        if gpus == self.gpus:
            return
        self.say(f"gpus {self.gpus} -> {gpus} (from {self.gpus_file})")
        self.gpus = gpus
        if self.use_smi:
            self.smi_total.update({k: v[1] for k, v in query_gpu_memory(gpus).items()})

    # -- resource views -----------------------------------------------------

    def running(self) -> list[Job]:
        return [j for j in self.jobs if j.state == "running"]

    def gpu_load(self, gpu: int) -> tuple[int, float]:
        run = [j for j in self.running() if j.gpu == gpu]
        return len(run), sum(j.gpu_mem_gb for j in run)

    def cpus_in_use(self) -> int:
        return sum(j.cpus for j in self.running())

    def capacity(self, gpu: int) -> Optional[float]:
        if self.gpu_capacity_gb is not None:
            return self.gpu_capacity_gb
        return self.smi_total.get(gpu)

    def pick_gpu(self, job: Job, smi_free: dict[int, tuple[float, float]]) -> Optional[int]:
        """Least loaded GPU that fits ``job``; ``None`` if none does right now."""
        candidates = []
        for gpu in self.gpus:
            if job.gpus is not None and gpu not in job.gpus:
                continue
            n, reserved = self.gpu_load(gpu)
            if n >= self.max_parallel:
                continue
            cap = self.capacity(gpu)
            if cap is not None and reserved + job.gpu_mem_gb > cap:
                continue
            if gpu in smi_free and smi_free[gpu][0] < max(job.gpu_mem_gb, self.min_free_gb):
                continue
            candidates.append((n, reserved, gpu))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][2]

    # -- dependency / marker checks ----------------------------------------

    def deps_state(self, job: Job) -> str:
        """``ok`` when every dependency is done/skipped, ``failed`` when one can never
        complete, ``wait`` otherwise."""
        for dep in job.depends_on:
            d = self.by_id[dep]
            if d.state in ("failed", "blocked", "killed"):
                return "failed"
            if d.state not in FINAL_OK:
                return "wait"
        return "ok"

    # -- launching ----------------------------------------------------------

    def env_for(self, job: Job, gpu: int) -> dict[str, str]:
        env = dict(os.environ)
        venv_bin = self.root / ".venv" / "bin"
        if venv_bin.is_dir():
            # Pin the project's interpreter for bare ``python`` commands: the
            # driver may be started from a shell whose PATH finds another one.
            env["PATH"] = str(venv_bin) + os.pathsep + env.get("PATH", "")
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = str(job.cpus)
        env.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{os.environ.get('USER', 'user')}")
        env["SBN_JOB_ID"] = job.job_id
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def resolve_cmd(self, job: Job) -> list[str]:
        """``cmd`` with a relative, slash-containing ``cmd[0]`` (``.venv/bin/python``)
        made absolute against the root; a bare name is left to PATH lookup."""
        cmd = list(job.cmd)
        head = Path(cmd[0])
        if not head.is_absolute() and len(head.parts) > 1:
            cmd[0] = str(self.root / head)
        return cmd

    def clean_for_retry(self, job: Job) -> list[Path]:
        """Remove the job's ``clean_on_retry`` paths (files or trees) so a producer
        that refuses a non-empty run directory can start over. Only paths that
        resolve strictly inside the root are touched; nothing is removed when
        the done marker is already satisfied. Returns what was removed."""
        if job.marker_satisfied():
            return []
        root = self.root.resolve()
        removed: list[Path] = []
        for p in job.clean_on_retry:
            rp = p.resolve()
            if rp == root or root not in rp.parents:
                self.say(f"refuse  {job.job_id}: clean_on_retry path {p} is not inside {root}")
                continue
            if rp.is_dir() and not rp.is_symlink():
                # NFS keeps unlinked-but-open files as .nfs* entries; retry
                # a few times before giving up on the clean, and never let a
                # failed clean take the whole driver down.
                for attempt in range(5):
                    try:
                        shutil.rmtree(rp)
                        break
                    except OSError as exc:  # pragma: no cover - timing dependent
                        if attempt == 4:
                            print(f"[run_jobs] WARNING: could not remove {rp}: {exc}", flush=True)
                        else:
                            time.sleep(2)
                removed.append(p)
            elif rp.exists() or rp.is_symlink():
                rp.unlink()
                removed.append(p)
        return removed

    def launch(self, job: Job, gpu: int) -> None:
        job.log.parent.mkdir(parents=True, exist_ok=True)
        job.attempts += 1
        job.gpu = gpu
        job.start = time.time()
        job.end = None
        job.returncode = None
        job.state = "running"
        with open(job.log, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== [{self.queue_name}] {job.job_id} attempt {job.attempts} gpu={gpu} "
                     f"{time.strftime('%Y-%m-%dT%H:%M:%S')} =====\n$ {' '.join(job.cmd)}\n")
            fh.flush()
            job.proc = subprocess.Popen(
                self.resolve_cmd(job), cwd=str(self.root), env=self.env_for(job, gpu),
                stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
            )
        self.say(f"start   {job.job_id} on gpu {gpu} (attempt {job.attempts}, cpus {job.cpus}, "
                 f"{job.gpu_mem_gb:g} GB)")

    def reap(self) -> None:
        for job in self.running():
            assert job.proc is not None
            rc = job.proc.poll()
            if rc is None:
                continue
            job.end = time.time()
            job.wall_s += job.end - (job.start or job.end)
            job.returncode = rc
            job.proc = None
            if rc == 0 and job.marker_satisfied():
                job.state = "done"
                self.say(f"done    {job.job_id} ({job.wall_s:.1f}s)")
            elif rc == 0:
                # The producer claims success but its dependents' input is not
                # there (or, with done_marker_json, is incomplete): a marker
                # mismatch, not a transient error, so no retry.
                job.state = "failed"
                what = "not satisfied" if job.done_marker_json else "missing"
                job.reason = f"exit 0 but done_marker {job.done_marker} {what}"
                self.say(f"FAILED  {job.job_id}: {job.reason}")
            elif job.attempts <= self.retry:
                job.state = "pending"
                removed = self.clean_for_retry(job)
                job.reason = f"attempt {job.attempts} exited {rc}; retrying"
                if removed:
                    job.reason += " after removing " + ", ".join(str(p) for p in removed)
                self.say(f"retry   {job.job_id} exited {rc} (attempt {job.attempts}/{self.retry + 1})"
                         + (f"; removed {len(removed)} path(s)" if removed else ""))
            else:
                job.state = "failed"
                job.reason = f"exited {rc} after {job.attempts} attempt(s)"
                self.say(f"FAILED  {job.job_id} exited {rc} after {job.attempts} attempt(s); log {job.log}")

    def schedule(self) -> None:
        smi_free = query_gpu_memory(self.gpus) if self.use_smi else {}
        for job in self.jobs:
            if job.state != "pending":
                continue
            if job.marker_satisfied():
                # Finished work is finished whatever its dependencies did.
                job.state = "skipped"
                job.end = time.time()
                job.reason = f"done_marker satisfied: {job.done_marker}"
                self.say(f"skipped {job.job_id} ({job.done_marker})")
                continue
            dep = self.deps_state(job)
            if dep == "failed":
                job.state = "blocked"
                job.end = time.time()
                job.reason = "dependency failed: " + ", ".join(
                    d for d in job.depends_on if self.by_id[d].state in ("failed", "blocked", "killed"))
                self.say(f"BLOCKED {job.job_id}: {job.reason}")
                continue
            if dep == "wait":
                continue
            if self.cpus_in_use() + job.cpus > self.cpu_budget:
                continue
            gpu = self.pick_gpu(job, smi_free)
            if gpu is None:
                continue
            self.launch(job, gpu)
            if gpu in smi_free:
                # The child has not allocated yet; debit its reservation from
                # the snapshot so the next job in this pass sees it.
                free, total = smi_free[gpu]
                smi_free[gpu] = (free - job.gpu_mem_gb, total)

    # -- status -------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        c = {s: 0 for s in STATES}
        for j in self.jobs:
            c[j.state] += 1
        return c

    def write_status(self) -> None:
        now = time.time()
        payload = {
            "queue": self.queue_name, "started": self.started, "updated": now,
            "elapsed_s": round(now - self.started, 1), "gpus": self.gpus,
            "max_parallel_per_gpu": self.max_parallel, "cpu_budget": self.cpu_budget, "retry": self.retry,
            "counts": self.counts(), "n_jobs": len(self.jobs),
            "jobs": {j.job_id: j.status() for j in self.jobs},
        }
        for j in self.jobs:
            if j.state == "running" and j.start is not None:
                payload["jobs"][j.job_id]["wall_s"] = round(j.wall_s + now - j.start, 3)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def say(self, msg: str) -> None:
        if self.verbose:
            print(f"[run_jobs {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # -- termination --------------------------------------------------------

    def terminate_children(self) -> None:
        procs = [(j, j.proc) for j in self.running() if j.proc is not None]
        for _, p in procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.time() + self.grace_s
        for _, p in procs:
            try:
                p.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                p.wait()
        for j, p in procs:
            j.end = time.time()
            j.wall_s += j.end - (j.start or j.end)
            j.returncode = p.returncode
            j.state = "killed"
            j.reason = "terminated by run_jobs signal handler"
            j.proc = None

    def request_stop(self, signum: int, _frame: Any) -> None:
        self.say(f"received signal {signum}; terminating {len(self.running())} running job(s)")
        self.stop_requested = True

    # -- main loop ----------------------------------------------------------

    def finished(self) -> bool:
        return all(j.state not in ("pending", "running") for j in self.jobs)

    def run(self) -> int:
        old = {s: signal.signal(s, self.request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            self.write_status()
            while True:
                self.reap()
                if self.stop_requested:
                    self.terminate_children()
                    for j in self.jobs:
                        if j.state == "pending":
                            j.state = "killed"
                            j.reason = "queue stopped by signal before launch"
                    self.write_status()
                    return 130
                self.refresh_gpus()
                self.schedule()
                self.write_status()
                if self.finished():
                    break
                if not self.running() and not any(j.state == "pending" for j in self.jobs):
                    break
                if not self.running():
                    # Pending jobs but nothing runs: any that no static budget
                    # could ever hold is blocked now (the others may only be
                    # throttled by nvidia-smi free memory and keep polling).
                    stuck = [j for j in self.jobs if j.state == "pending" and self.deps_state(j) == "ok"
                             and self.unplaceable(j)]
                    if stuck:
                        for j in stuck:
                            j.state = "blocked"
                            j.end = time.time()
                            j.reason = "unplaceable: exceeds --cpu-budget or every GPU's capacity"
                            self.say(f"BLOCKED {j.job_id}: {j.reason}")
                        self.write_status()
                        continue
                time.sleep(self.poll_interval)
        finally:
            for s, h in old.items():
                signal.signal(s, h)
            self.write_status()
        c = self.counts()
        self.say(f"finished: {c['done']} done, {c['skipped']} skipped, {c['failed']} failed, "
                 f"{c['blocked']} blocked, {c['killed']} killed; status {self.status_path}")
        return 1 if (c["failed"] or c["blocked"] or c["killed"]) else 0

    def unplaceable(self, job: Job) -> bool:
        """True when ``job`` could never be placed even with nothing running:
        more CPUs than the budget, or more memory than every GPU's static
        capacity (transient nvidia-smi pressure does not count)."""
        if job.cpus > self.cpu_budget:
            return True
        gpus = [g for g in self.gpus if job.gpus is None or g in job.gpus]
        if not gpus:
            return self.gpus_file is None  # with a GPU file the allowed GPUs may still be added
        return not any((self.capacity(g) is None or job.gpu_mem_gb <= self.capacity(g)) for g in gpus)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_gpus(text: str) -> list[int]:
    gpus = [int(t) for t in text.replace(" ", "").split(",") if t != ""]
    if not gpus:
        raise argparse.ArgumentTypeError("--gpus needs at least one index")
    if len(set(gpus)) != len(gpus):
        raise argparse.ArgumentTypeError("--gpus has repeated indices")
    return gpus


def dry_run_report(jobs: list[Job], gpus: list[int]) -> str:
    lines = [f"{len(jobs)} job(s) on gpus {gpus}"]
    for j in jobs:
        if j.state == "blocked":
            what = "BLOCKED"
        elif j.marker_satisfied():
            what = "skip   "
        else:
            what = "run    "
        deps = f" after {','.join(j.depends_on)}" if j.depends_on else ""
        lines.append(f"  {what} {j.job_id}  [{j.gpu_mem_gb:g} GB, {j.cpus} cpu]{deps}\n"
                     f"           $ {' '.join(j.cmd)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("queue", help="JSONL queue file (its stem names the status file)")
    ap.add_argument("--gpus", type=parse_gpus, default=[0], help="CUDA device indices, e.g. 0,1,2")
    ap.add_argument("--gpus-file", default=None,
                    help="optional file re-read every poll whose comma-separated GPU list replaces the current "
                         "set (missing/unparsable: keep the current set; running jobs keep their GPU)")
    ap.add_argument("--max-parallel-per-gpu", type=int, default=1)
    ap.add_argument("--cpu-budget", type=int, default=os.cpu_count() or 8, help="total CPUs to reserve from")
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="per-GPU capacity for reservation accounting (default: nvidia-smi total, else unlimited)")
    ap.add_argument("--min-free-gb", type=float, default=0.0,
                    help="place a job only on a GPU with at least max(gpu_mem_gb, this) GB free per nvidia-smi")
    ap.add_argument("--retry", type=int, default=0, help="re-launch a failed job up to N times")
    ap.add_argument("--only-tag", action="append", default=[], help="run only jobs with this tag (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; launch nothing")
    ap.add_argument("--poll-interval", type=float, default=5.0, help="seconds between polls")
    ap.add_argument("--status-dir", default=str(DEFAULT_STATUS_DIR))
    ap.add_argument("--root", default=str(REPO_ROOT), help="cwd for the jobs and base for relative paths")
    ap.add_argument("--no-smi", action="store_true", help="never call nvidia-smi (tests, CPU hosts)")
    ap.add_argument("--grace", type=float, default=10.0, help="seconds between SIGTERM and SIGKILL on stop")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root).resolve()
    queue_path = Path(args.queue)
    try:
        jobs = load_queue(queue_path, root)
    except (QueueError, OSError) as exc:
        print(f"[run_jobs] ERROR: {exc}", file=sys.stderr)
        return 2
    jobs = filter_tags(jobs, args.only_tag)
    if not jobs:
        print("[run_jobs] nothing to do (empty queue or no job matches --only-tag)")
        return 0
    if args.dry_run:
        print(dry_run_report(jobs, args.gpus))
        return 0
    status_path = Path(args.status_dir) / f"{queue_path.stem}.json"
    sched = Scheduler(
        jobs, args.gpus, max_parallel_per_gpu=args.max_parallel_per_gpu, cpu_budget=args.cpu_budget,
        retry=args.retry, poll_interval=args.poll_interval, status_path=status_path, root=root,
        use_smi=not args.no_smi, gpu_capacity_gb=args.gpu_mem_gb, queue_name=queue_path.stem,
        verbose=not args.quiet, grace_s=args.grace,
        gpus_file=Path(args.gpus_file) if args.gpus_file else None, min_free_gb=args.min_free_gb,
    )
    return sched.run()


if __name__ == "__main__":
    sys.exit(main())
