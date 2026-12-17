"""scripts/jobs/run_jobs.py and scripts/jobs/make_jobs.py.

The driver is exercised on echo/sleep/false commands with two fake GPUs
(``--no-smi`` so nvidia-smi is never consulted); every artefact goes to
``tmp_path``. The generator writes its queues and derived configs to
``tmp_path`` and the queues are re-read through the driver's loader, so the
two halves are checked against each other.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from scripts.jobs import make_jobs as MJ
from scripts.jobs import run_jobs as RJ

REPO = Path(__file__).resolve().parents[1]
SH = "/bin/sh"


def write_queue(path: Path, jobs: list[dict]) -> Path:
    with open(path, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    return path


def mk(job_id, cmd, root: Path, *, gpu=1.0, cpus=1, marker=None, deps=None, tags=None, **extra) -> dict:
    return {
        "job_id": job_id, "cmd": cmd, "gpu_mem_gb": gpu, "cpus": cpus,
        "done_marker": str(root / "markers" / f"{marker or job_id}.done"),
        "log": str(root / "logs" / f"{job_id}.log"), "depends_on": deps or [], "tags": tags or [], **extra,
    }


def touch_cmd(root: Path, job_id: str, extra: str = "") -> list[str]:
    """A shell command that writes the job's own done marker (and runs ``extra`` first)."""
    marker = root / "markers" / f"{job_id}.done"
    return [SH, "-c", f"{extra}{'; ' if extra else ''}mkdir -p {marker.parent} && "
                      f"echo gpu=$CUDA_VISIBLE_DEVICES omp=$OMP_NUM_THREADS > {marker}"]


def run(queue: Path, tmp_path: Path, *extra: str) -> tuple[int, dict]:
    rc = RJ.main([str(queue), "--gpus", "0,1", "--no-smi", "--poll-interval", "0.05", "--grace", "1",
                  "--status-dir", str(tmp_path / "status"), "--root", str(tmp_path), "--quiet", *extra])
    status = json.loads((tmp_path / "status" / f"{queue.stem}.json").read_text())
    return rc, status


# ---------------------------------------------------------------------------
# run_jobs
# ---------------------------------------------------------------------------


def test_happy_path_two_gpus_env_and_status(tmp_path):
    jobs = [mk(f"j{i}", touch_cmd(tmp_path, f"j{i}", "sleep 0.3"), tmp_path, cpus=2) for i in range(4)]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc, st = run(q, tmp_path, "--max-parallel-per-gpu", "1", "--cpu-budget", "4")
    assert rc == 0
    assert st["counts"]["done"] == 4 and st["counts"]["failed"] == 0
    gpus = [st["jobs"][f"j{i}"]["gpu"] for i in range(4)]
    assert set(gpus) == {0, 1}, "least-loaded placement should use both fake GPUs"
    for i in range(4):
        m = (tmp_path / "markers" / f"j{i}.done").read_text().split()
        assert m[0] == f"gpu={gpus[i]}" and m[1] == "omp=2"
        log = (tmp_path / "logs" / f"j{i}.log").read_text()
        assert "attempt 1" in log and st["jobs"][f"j{i}"]["wall_s"] >= 0.25
    # max-parallel 1 per GPU with two GPUs: never more than two overlapping.
    starts = sorted(st["jobs"][f"j{i}"]["start"] for i in range(4))
    ends = sorted(st["jobs"][f"j{i}"]["end"] for i in range(4))
    assert starts[2] >= ends[0] - 1e-3


def test_skip_on_marker_retry_and_failure_exit(tmp_path):
    (tmp_path / "markers").mkdir()
    (tmp_path / "markers" / "already.done").write_text("x")
    counter = tmp_path / "count.txt"
    # Fails the first time, succeeds on the retry.
    flaky = [SH, "-c", f"n=$(cat {counter} 2>/dev/null || echo 0); echo $((n+1)) > {counter}; "
                       f"test $n -ge 1 && mkdir -p {tmp_path}/markers && touch {tmp_path}/markers/flaky.done"]
    jobs = [
        mk("already", ["false"], tmp_path),
        mk("flaky", flaky, tmp_path),
        mk("broken", ["false"], tmp_path),
        mk("ok", touch_cmd(tmp_path, "ok"), tmp_path),
    ]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc, st = run(q, tmp_path, "--retry", "1")
    assert rc == 1
    assert st["jobs"]["already"]["state"] == "skipped" and st["jobs"]["already"]["attempts"] == 0
    assert st["jobs"]["flaky"]["state"] == "done" and st["jobs"]["flaky"]["attempts"] == 2
    assert st["jobs"]["broken"]["state"] == "failed" and st["jobs"]["broken"]["attempts"] == 2
    assert st["jobs"]["broken"]["returncode"] == 1
    assert st["jobs"]["ok"]["state"] == "done"
    assert st["counts"] == {**{s: 0 for s in RJ.STATES}, "done": 2, "failed": 1, "skipped": 1}
    assert "attempt 2" in (tmp_path / "logs" / "broken.log").read_text()


def test_dependencies_order_and_blocking(tmp_path):
    jobs = [
        mk("child", touch_cmd(tmp_path, "child"), tmp_path, deps=["parent"]),
        mk("parent", touch_cmd(tmp_path, "parent", "sleep 0.3"), tmp_path),
        mk("orphan", touch_cmd(tmp_path, "orphan"), tmp_path, deps=["dead"]),
        mk("dead", ["false"], tmp_path),
        mk("grandchild", touch_cmd(tmp_path, "grandchild"), tmp_path, deps=["orphan", "child"]),
    ]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc, st = run(q, tmp_path)
    assert rc == 1
    j = st["jobs"]
    assert j["parent"]["state"] == "done" and j["child"]["state"] == "done"
    assert j["child"]["start"] >= j["parent"]["end"], "child must not start before its dependency ends"
    assert j["dead"]["state"] == "failed"
    assert j["orphan"]["state"] == "blocked" and "dead" in j["orphan"]["reason"]
    assert j["grandchild"]["state"] == "blocked" and j["grandchild"]["attempts"] == 0
    assert not (tmp_path / "logs" / "orphan.log").exists()


def test_dependency_on_skipped_job_is_satisfied(tmp_path):
    (tmp_path / "markers").mkdir()
    (tmp_path / "markers" / "base.done").write_text("x")
    jobs = [mk("base", ["false"], tmp_path), mk("next", touch_cmd(tmp_path, "next"), tmp_path, deps=["base"])]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path)
    assert rc == 0 and st["jobs"]["base"]["state"] == "skipped" and st["jobs"]["next"]["state"] == "done"


def test_cpu_budget_and_gpu_capacity_serialise_and_block(tmp_path):
    jobs = [mk(f"j{i}", touch_cmd(tmp_path, f"j{i}", "sleep 0.2"), tmp_path, cpus=3, gpu=3.0) for i in range(3)]
    jobs.append(mk("huge", touch_cmd(tmp_path, "huge"), tmp_path, cpus=1, gpu=100.0))
    jobs.append(mk("toomanycpus", touch_cmd(tmp_path, "toomanycpus"), tmp_path, cpus=99, gpu=1.0))
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc, st = run(q, tmp_path, "--cpu-budget", "4", "--gpu-mem-gb", "8", "--max-parallel-per-gpu", "4")
    assert rc == 1
    j = st["jobs"]
    assert all(j[f"j{i}"]["state"] == "done" for i in range(3))
    # cpu budget 4 with 3 cpus each -> strictly one at a time.
    spans = sorted((j[f"j{i}"]["start"], j[f"j{i}"]["end"]) for i in range(3))
    assert spans[1][0] >= spans[0][1] - 1e-3 and spans[2][0] >= spans[1][1] - 1e-3
    assert j["huge"]["state"] == "blocked" and "unplaceable" in j["huge"]["reason"]
    assert j["toomanycpus"]["state"] == "blocked"


def test_dry_run_launches_nothing(tmp_path, capsys):
    (tmp_path / "markers").mkdir()
    (tmp_path / "markers" / "b.done").write_text("x")
    jobs = [mk("a", ["false"], tmp_path), mk("b", ["false"], tmp_path, deps=["a"])]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc = RJ.main([str(q), "--gpus", "0,1", "--no-smi", "--dry-run", "--root", str(tmp_path),
                  "--status-dir", str(tmp_path / "status")])
    out = capsys.readouterr().out
    assert rc == 0 and "run     a" in out and "skip    b" in out and "after a" in out
    assert not (tmp_path / "logs").exists() and not (tmp_path / "status").exists()


def test_only_tag_filters_and_checks_excluded_dependency_markers(tmp_path):
    jobs = [
        mk("pre", touch_cmd(tmp_path, "pre"), tmp_path, tags=["pretrain"]),
        mk("head", touch_cmd(tmp_path, "head"), tmp_path, deps=["pre"], tags=["head"]),
        mk("other", ["false"], tmp_path, tags=["baseline"]),
    ]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    rc, st = run(q, tmp_path, "--only-tag", "head")
    assert rc == 1 and list(st["jobs"]) == ["head"] and st["jobs"]["head"]["state"] == "blocked"
    rc, st = run(q, tmp_path, "--only-tag", "pretrain")
    assert rc == 0 and list(st["jobs"]) == ["pre"] and st["jobs"]["pre"]["state"] == "done"
    rc, st = run(q, tmp_path, "--only-tag", "head")  # pre's marker now exists
    assert rc == 0 and st["jobs"]["head"]["state"] == "done"


@pytest.mark.parametrize("bad, msg", [
    ([{"job_id": "a", "cmd": ["true"], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l"},
      {"job_id": "a", "cmd": ["true"], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l"}], "duplicate"),
    ([{"job_id": "a", "cmd": ["true"], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l",
       "depends_on": ["zz"]}], "unknown job"),
    ([{"job_id": "a", "cmd": ["true"], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l", "depends_on": ["b"]},
      {"job_id": "b", "cmd": ["true"], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l", "depends_on": ["a"]}],
     "cycle"),
    ([{"job_id": "a", "cmd": [], "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l"}], "cmd"),
    ([{"job_id": "a", "gpu_mem_gb": 1, "cpus": 1, "done_marker": "m", "log": "l"}], "required field"),
])
def test_queue_validation(tmp_path, bad, msg):
    q = write_queue(tmp_path / "q.jsonl", bad)
    with pytest.raises(RJ.QueueError, match=msg):
        RJ.load_queue(q, tmp_path)
    assert RJ.main([str(q), "--no-smi", "--root", str(tmp_path), "--dry-run"]) == 2


def test_invalid_json_line(tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text('{"job_id": "a"\n')
    with pytest.raises(RJ.QueueError, match="invalid JSON"):
        RJ.load_queue(q, tmp_path)


def test_sigterm_terminates_children_and_exits_130(tmp_path):
    pidfile = tmp_path / "child.pid"
    jobs = [mk("long", [SH, "-c", f"echo $$ > {pidfile}; sleep 30"], tmp_path),
            mk("queued", ["true"], tmp_path, deps=["long"])]
    q = write_queue(tmp_path / "q.jsonl", jobs)
    proc = subprocess.Popen(
        [sys.executable, str(REPO / "scripts" / "jobs" / "run_jobs.py"), str(q), "--gpus", "0", "--no-smi",
         "--poll-interval", "0.05", "--grace", "2", "--status-dir", str(tmp_path / "status"), "--root", str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 20
    while not pidfile.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert pidfile.exists(), "child never started"
    child_pid = int(pidfile.read_text().strip())
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    assert proc.returncode == 130, out
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        pytest.fail("child sleep process survived SIGTERM handling")
    st = json.loads((tmp_path / "status" / "q.json").read_text())
    assert st["jobs"]["long"]["state"] == "killed" and st["jobs"]["queued"]["state"] == "killed"
    assert st["counts"]["killed"] == 2


def test_query_gpu_memory_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(RJ.shutil, "which", lambda name: None)
    assert RJ.query_gpu_memory([0, 1]) == {}
    assert RJ.nvidia_smi_available() is False


def test_exit_zero_without_marker_is_failed_and_not_retried(tmp_path):
    jobs = [mk("liar", ["true"], tmp_path), mk("dep", touch_cmd(tmp_path, "dep"), tmp_path, deps=["liar"])]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path, "--retry", "2")
    assert rc == 1
    assert st["jobs"]["liar"]["state"] == "failed" and st["jobs"]["liar"]["attempts"] == 1
    assert "missing" in st["jobs"]["liar"]["reason"] and st["jobs"]["liar"]["returncode"] == 0
    assert st["jobs"]["dep"]["state"] == "blocked"


def test_done_marker_json_predicate(tmp_path):
    (tmp_path / "markers").mkdir()
    (tmp_path / "markers" / "partial.done").write_text(json.dumps({"complete": False, "n_done": 3}))
    (tmp_path / "markers" / "full.done").write_text(json.dumps({"complete": True}))
    (tmp_path / "markers" / "junk.done").write_text("not json")
    pred = {"done_marker_json": {"complete": True}}
    # partial: marker exists but predicate fails -> runs; its command completes the marker.
    complete = [SH, "-c", f"echo '{{\"complete\": true}}' > {tmp_path}/markers/partial.done"]
    jobs = [
        mk("partial", complete, tmp_path, **pred),
        mk("full", ["false"], tmp_path, **pred),
        mk("junk", ["false"], tmp_path, **pred),
        mk("plain", ["false"], tmp_path, marker="partial"),  # no predicate: existence suffices
        # exits 0 but leaves complete=false -> failed, not done
        mk("stillpartial", [SH, "-c", f"echo '{{\"complete\": false}}' > {tmp_path}/markers/stillpartial.done"],
           tmp_path, **pred),
    ]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path)
    j = st["jobs"]
    assert j["partial"]["state"] == "done" and j["partial"]["attempts"] == 1
    assert j["full"]["state"] == "skipped" and j["plain"]["state"] == "skipped"
    assert j["junk"]["state"] == "failed" and j["junk"]["attempts"] == 1
    assert j["stillpartial"]["state"] == "failed" and "not satisfied" in j["stillpartial"]["reason"]
    assert j["partial"]["done_marker_json"] == {"complete": True}
    assert rc == 1
    with pytest.raises(RJ.QueueError, match="done_marker_json"):
        RJ.parse_job({**mk("x", ["true"], tmp_path), "done_marker_json": ["complete"]}, tmp_path)


def test_clean_on_retry_removes_run_dir_inside_root_only(tmp_path):
    run_dir = tmp_path / "results" / "runs" / "pre"
    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir()
    (outside / "keep").write_text("x")
    # Attempt 1: writes config.yaml, then fails. Attempt 2: refuses a non-empty
    # dir (like src.objectives.pretrain), else writes the marker.
    cmd = [SH, "-c", f"if [ -e {run_dir}/config.yaml ]; then echo 'exists, not empty' >&2; exit 3; fi; "
                     f"mkdir -p {run_dir} && touch {run_dir}/config.yaml; "
                     f"n=$(cat {tmp_path}/n 2>/dev/null || echo 0); echo $((n+1)) > {tmp_path}/n; "
                     f"test $n -ge 1 && mkdir -p {tmp_path}/markers && touch {tmp_path}/markers/pre.done"]
    jobs = [mk("pre", cmd, tmp_path, clean_on_retry=["results/runs/pre", str(outside), str(tmp_path)])]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path, "--retry", "1")
    assert rc == 0, st["jobs"]["pre"]
    assert st["jobs"]["pre"]["state"] == "done" and st["jobs"]["pre"]["attempts"] == 2
    assert (outside / "keep").exists(), "paths outside --root must never be removed"
    assert (tmp_path / "q.jsonl").exists(), "the root itself must never be removed"
    assert st["jobs"]["pre"]["clean_on_retry"][0] == str(tmp_path / "results" / "runs" / "pre")
    # Without retry the directory stays: nothing is cleaned unless a re-attempt follows.
    (tmp_path / "n").unlink()
    (tmp_path / "markers" / "pre.done").unlink()
    rc, st = run(write_queue(tmp_path / "q2.jsonl", jobs), tmp_path)
    assert rc == 1 and st["jobs"]["pre"]["state"] == "failed" and (run_dir / "config.yaml").exists()


def test_marker_checked_before_dependencies(tmp_path):
    (tmp_path / "markers").mkdir()
    (tmp_path / "markers" / "child.done").write_text("x")
    jobs = [mk("parent", ["false"], tmp_path), mk("child", ["false"], tmp_path, deps=["parent"]),
            mk("slowparent", touch_cmd(tmp_path, "slowparent", "sleep 0.3"), tmp_path),
            mk("child2", ["false"], tmp_path, marker="child", deps=["slowparent"])]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path)
    j = st["jobs"]
    assert j["parent"]["state"] == "failed" and j["child"]["state"] == "skipped"
    assert j["child2"]["state"] == "skipped" and j["child2"]["end"] <= j["slowparent"]["end"]
    assert rc == 1
    # --only-tag on a completed job whose excluded dependency is missing: still skipped.
    jobs = [mk("pre", ["false"], tmp_path, tags=["a"]), mk("done_head", ["false"], tmp_path, marker="child",
                                                             deps=["pre"], tags=["b"]),
            mk("todo_head", ["false"], tmp_path, deps=["pre"], tags=["b"])]
    rc, st = run(write_queue(tmp_path / "q2.jsonl", jobs), tmp_path, "--only-tag", "b")
    assert st["jobs"]["done_head"]["state"] == "skipped"
    assert st["jobs"]["todo_head"]["state"] == "blocked" and st["jobs"]["todo_head"]["end"] is not None


def test_relative_interpreter_resolves_against_root_and_venv_on_path(tmp_path):
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    tool = venv_bin / "python"
    tool.write_text(f"#!/bin/sh\nmkdir -p {tmp_path}/markers && echo \"$PATH\" > {tmp_path}/markers/j.done\n")
    tool.chmod(0o755)
    jobs = [mk("j", [".venv/bin/python", "-m", "whatever"], tmp_path)]
    rc, st = run(write_queue(tmp_path / "q.jsonl", jobs), tmp_path)
    assert rc == 0 and st["jobs"]["j"]["state"] == "done"
    path = (tmp_path / "markers" / "j.done").read_text().strip()
    assert path.split(os.pathsep)[0] == str(venv_bin)
    sched = RJ.Scheduler(RJ.load_queue(tmp_path / "q.jsonl", tmp_path), [0], max_parallel_per_gpu=1, cpu_budget=1,
                         retry=0, poll_interval=0.1, status_path=tmp_path / "s.json", root=tmp_path, use_smi=False)
    assert sched.resolve_cmd(sched.jobs[0])[0] == str(tmp_path / ".venv" / "bin" / "python")
    sched.jobs[0].cmd[0] = "python"
    assert sched.resolve_cmd(sched.jobs[0])[0] == "python", "bare names are left to PATH"


def test_gpus_file_extends_a_running_driver_and_bad_files_keep_the_set(tmp_path):
    def go(gpus_text: str | None, name: str) -> dict:
        root = tmp_path / name
        root.mkdir()
        gfile = root / "gpus.txt"
        if gpus_text is not None:
            gfile.write_text(gpus_text)
        jobs = [mk(f"j{i}", touch_cmd(root, f"j{i}", "sleep 0.3"), root) for i in range(4)]
        q = write_queue(root / "q.jsonl", jobs)
        rc = RJ.main([str(q), "--gpus", "0", "--gpus-file", str(gfile), "--no-smi", "--poll-interval", "0.05",
                      "--max-parallel-per-gpu", "1", "--status-dir", str(root / "status"), "--root", str(root),
                      "--quiet"])
        assert rc == 0
        return json.loads((root / "status" / "q.json").read_text())

    st = go("0, 1\n", "extended")
    assert {st["jobs"][f"j{i}"]["gpu"] for i in range(4)} == {0, 1} and st["gpus"] == [0, 1]
    for text, name in ((None, "missing"), ("not a list", "invalid"), ("", "empty")):
        st = go(text, name)
        assert {st["jobs"][f"j{i}"]["gpu"] for i in range(4)} == {0} and st["gpus"] == [0], name
    # the set is replaced between polls: a GPU added mid-run is used by later jobs, earlier ones keep theirs
    sched = RJ.Scheduler([], [2], max_parallel_per_gpu=1, cpu_budget=1, retry=0, poll_interval=0.1,
                         status_path=tmp_path / "s.json", root=tmp_path, use_smi=False,
                         gpus_file=tmp_path / "later.txt")
    assert sched.gpus == [2]
    (tmp_path / "later.txt").write_text("2,3,4")
    sched.refresh_gpus()
    assert sched.gpus == [2, 3, 4]
    (tmp_path / "later.txt").write_text("2,2")  # repeated indices are refused, the set is kept
    sched.refresh_gpus()
    assert sched.gpus == [2, 3, 4]


def test_per_job_gpus_pin_placement_and_wait_for_the_gpu_file(tmp_path):
    root = tmp_path / "a"
    root.mkdir()
    jobs = [mk(f"p{i}", touch_cmd(root, f"p{i}", "sleep 0.2"), root, gpus=[1]) for i in range(2)]
    jobs += [mk(f"h{i}", touch_cmd(root, f"h{i}", "sleep 0.2"), root, gpus=[0]) for i in range(2)]
    jobs.append(mk("free", touch_cmd(root, "free"), root))
    q = write_queue(root / "q.jsonl", jobs)
    rc = RJ.main([str(q), "--gpus", "0,1", "--no-smi", "--poll-interval", "0.05", "--max-parallel-per-gpu", "2",
                  "--status-dir", str(root / "status"), "--root", str(root), "--quiet"])
    st = json.loads((root / "status" / "q.json").read_text())
    assert rc == 0 and st["counts"]["done"] == 5
    assert {st["jobs"][f"p{i}"]["gpu"] for i in range(2)} == {1} and {st["jobs"][f"h{i}"]["gpu"] for i in range(2)} == {0}
    assert st["jobs"]["p0"]["allowed_gpus"] == [1] and st["jobs"]["free"]["allowed_gpus"] is None
    # pinned to a GPU the driver does not have: blocked without a GPU file, waits with one
    loaded = RJ.load_queue(write_queue(tmp_path / "q2.jsonl", [mk("x", ["true"], tmp_path, gpus=[5])]), tmp_path)
    s1 = RJ.Scheduler(loaded, [0], max_parallel_per_gpu=1, cpu_budget=4, retry=0, poll_interval=0.1,
                      status_path=tmp_path / "s.json", root=tmp_path, use_smi=False)
    assert s1.unplaceable(s1.jobs[0]) and s1.pick_gpu(s1.jobs[0], {}) is None
    s2 = RJ.Scheduler(loaded, [0], max_parallel_per_gpu=1, cpu_budget=4, retry=0, poll_interval=0.1,
                      status_path=tmp_path / "s.json", root=tmp_path, use_smi=False, gpus_file=tmp_path / "g.txt")
    assert not s2.unplaceable(s2.jobs[0])
    (tmp_path / "g.txt").write_text("0,5")
    s2.refresh_gpus()
    assert s2.pick_gpu(s2.jobs[0], {}) == 5
    for bad in ([], "1", [1.5], [True]):
        with pytest.raises(RJ.QueueError):
            RJ.load_queue(write_queue(tmp_path / "bad.jsonl", [mk("b", ["true"], tmp_path, gpus=bad)]), tmp_path)


def test_unplaceable_is_per_job(tmp_path):
    jobs = [mk("big", ["true"], tmp_path, gpu=100.0), mk("cpus", ["true"], tmp_path, cpus=99),
            mk("fine", ["true"], tmp_path, gpu=1.0, cpus=1)]
    sched = RJ.Scheduler(RJ.load_queue(write_queue(tmp_path / "q.jsonl", jobs), tmp_path), [0, 1],
                         max_parallel_per_gpu=1, cpu_budget=4, retry=0, poll_interval=0.1,
                         status_path=tmp_path / "s.json", root=tmp_path, use_smi=False, gpu_capacity_gb=8)
    assert [sched.unplaceable(j) for j in sched.jobs] == [True, True, False]


# ---------------------------------------------------------------------------
# make_jobs
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg_root(tmp_path):
    root = tmp_path / "configs"
    (root / "objectives").mkdir(parents=True)
    (root / "baselines").mkdir()
    (root / "anchor_rebaseline.yaml").write_text((REPO / "configs" / "anchor_rebaseline.yaml").read_text())
    for sub in ("objectives", "baselines"):
        for p in (REPO / "configs" / sub).glob("*.yaml"):
            (root / sub / p.name).write_text(p.read_text())
    return root


def assert_interpreter_exists(cmd: list[str]) -> None:
    head = Path(cmd[0])
    assert (head if head.is_absolute() else REPO / head).is_file(), f"interpreter {cmd[0]} not on disk"


def generate(tmp_path, cfg_root, *extra):
    qdir = tmp_path / "queues"
    rc = MJ.main(["--queues-dir", str(qdir), "--configs-root", str(cfg_root), *extra])
    assert rc == 0
    return qdir


def load_all(qdir: Path) -> dict[str, list[RJ.Job]]:
    return {p.stem: RJ.load_queue(p, REPO) for p in sorted(qdir.glob("*.jsonl"))}


def test_make_jobs_writes_valid_queues(tmp_path, cfg_root, capsys):
    qdir = generate(tmp_path, cfg_root)
    queues = load_all(qdir)  # load_queue enforces unique ids, known deps, acyclic
    assert set(MJ.QUEUE_NAMES) <= set(queues)  # derived stage queues may exist too
    assert len(queues["rebaseline"]) == 15
    assert len(queues["baselines"]) == 4 * 15
    assert len(queues["sensitivity"]) == 4 * 15
    assert len(queues["representation"]) == 5
    assert len(queues["p1"]) == 15 + 5 + 15
    # objectives: (5 alignment x 2 betas + none + cross_lead) = 12 configs x 3 seeds
    n_pre = 13 * 3  # 7 objectives + none_joint; 5 alignment objectives at 2 betas
    assert len(queues["objectives"]) == n_pre * (1 + 1 + 3)
    summary = json.loads((qdir / "cost_summary.json").read_text())
    assert summary["queues"]["rebaseline"]["gpu_hours"] == pytest.approx(15 * 0.25)
    out = capsys.readouterr().out
    assert "ASK (rule 11" in out and "objectives" in out
    for name, jobs in queues.items():
        for j in jobs:
            assert j.cmd[0] == MJ.DEFAULT_PYTHON and j.cmd[1] == "-m"
            assert_interpreter_exists(j.cmd)
            # stage-A queues are subsets of the objectives queue and keep its log dir
            assert j.log == REPO / "logs" / "jobs" / ("objectives" if name.startswith("objectives_stageA") else name) / f"{j.job_id}.log"
            assert j.kind in MJ.DEFAULT_GPU_HOURS
            for c in MJ.config_paths(j.cmd):
                assert Path(c).is_file() or (REPO / c).is_file(), c


def test_rebaseline_jobs_match_run_py_convention(tmp_path, cfg_root):
    queues = load_all(generate(tmp_path, cfg_root, "--only", "rebaseline"))
    j = {x.job_id: x for x in queues["rebaseline"]}["anchor_rebaseline_f3_s2"]
    assert j.cmd == [MJ.DEFAULT_PYTHON, "-m", "src.run", "--config", "configs/anchor_rebaseline.yaml", "--seed", "2",
                     "--outer-fold", "3", "--device", "cuda:0"]
    assert j.done_marker == REPO / "results" / "runs" / "anchor_rebaseline_f3_s2" / "run.json"
    assert j.gpu_mem_gb == 4 and j.cpus == 8 and "S0.1" in j.tags


def test_p1_dependencies_reference_build_and_rebaseline(tmp_path, cfg_root):
    queues = load_all(generate(tmp_path, cfg_root, "--only", "p1"))
    by_id = {x.job_id: x for x in queues["p1"]}
    score = by_id["p1_score_anchor_rebaseline_f2_s1"]
    assert set(score.depends_on) == {"p1_build_anchor_good_disco_f2", "anchor_rebaseline_f2_s1"}
    build = by_id["p1_build_anchor_good_disco_f2"]
    assert build.cpus == 32 and build.gpu_mem_gb == 8
    assert build.done_marker == REPO / "data" / "cache" / "features" / "anchor_good_disco" / "p1" / "f2" / "meta.json"
    assert build.done_marker_json == {"complete": True}
    assert build.cmd[1:] == ["-m", "src.compass.p1_runner", "build", "--encoder-id", "anchor_good_disco",
                             "--outer-fold", "2", "--device", "cuda:0"]
    # score takes only the run id: encoder id and fold come from the run's config.yaml/run.json.
    assert score.cmd[1:] == ["-m", "src.compass.p1_runner", "score", "--run-id", "anchor_rebaseline_f2_s1",
                             "--device", "cuda:0"]
    assert score.done_marker == REPO / "results" / "runs" / "anchor_rebaseline_f2_s1" / "p1.json"
    p1 = pytest.importorskip("src.compass.p1_runner")
    assert build.done_marker == p1.p1_dir(p1.FEATURES_ROOT, "anchor_good_disco", 2) / "meta.json"
    # every rebaseline job in the p1 queue is identical to the rebaseline queue's.
    reb = {x.job_id: x for x in load_all(generate(tmp_path / "r", cfg_root, "--only", "rebaseline"))["rebaseline"]}
    for rid, job in reb.items():
        assert by_id[rid].cmd == job.cmd and by_id[rid].done_marker == job.done_marker


def test_sensitivity_configs_derive_from_anchor(tmp_path, cfg_root):
    queues = load_all(generate(tmp_path, cfg_root, "--only", "sensitivity"))
    base = yaml.safe_load((cfg_root / "anchor_rebaseline.yaml").read_text())
    for policy in MJ.POLICIES:
        path = cfg_root / "sensitivity" / f"anchor_rebaseline_policy_{policy}.yaml"
        cfg = yaml.safe_load(path.read_text())
        assert cfg["label_policy"] == policy and cfg["task"] == "S6.2"
        assert cfg["run_name"] == f"anchor_rebaseline_policy_{policy}"
        for k, v in base.items():
            if k not in ("label_policy", "task", "run_name"):
                assert cfg[k] == v, k
        assert "# beta 1.0 is the checkpoint" in path.read_text(), "comments preserved"
    j = {x.job_id: x for x in queues["sensitivity"]}["anchor_rebaseline_policy_exam_level_f4_s0"]
    assert j.done_marker.name == "run.json" and j.done_marker.parent.name == "anchor_rebaseline_policy_exam_level_f4_s0"
    assert "--config" in j.cmd and j.cmd[j.cmd.index("--config") + 1].endswith("sensitivity/anchor_rebaseline_policy_exam_level.yaml")
    runmod = pytest.importorskip("src.run")
    cfg, _, _ = runmod.load_config(cfg_root / "sensitivity" / "anchor_rebaseline_policy_drop_conflicting.yaml")
    assert cfg["label_policy"] == "drop_conflicting"


def test_objectives_chain_and_head_configs(tmp_path, cfg_root):
    queues = load_all(generate(tmp_path, cfg_root, "--only", "objectives", "--beta-grid", "0.25,1.0"))
    by_id = {x.job_id: x for x in queues["objectives"]}
    rid = "mse_align_per_lead_b0.25_f0_s1"
    pre, feat = by_id[f"pretrain_{rid}"], by_id[f"features_{rid}"]
    assert pre.cmd[:4] == [MJ.DEFAULT_PYTHON, "-m", "src.objectives.pretrain", "--config"]
    assert pre.cmd[4].endswith("configs/objectives/mse_align.yaml")  # absolute: tmp configs root is outside the repo
    assert pre.cmd[5:] == ["--beta", "0.25", "--seed", "1", "--outer-fold", "0", "--device", "cuda:0"]
    assert pre.done_marker == REPO / "results" / "runs" / rid / "encoder.pt"
    assert pre.gpu_mem_gb == 16 and pre.cpus == 6
    assert pre.clean_on_retry == [REPO / "results" / "runs" / rid] and pre.done_marker_json is None
    assert feat.depends_on == [f"pretrain_{rid}"]
    assert feat.cmd == [MJ.DEFAULT_PYTHON, "-m", "src.data.features", "--encoder-id", rid, "--encoder-ckpt",
                        f"results/runs/{rid}/encoder.pt", "--signals", "data/cache/signals_250hz.f32",
                        "--device", "cuda:0"]
    assert feat.done_marker == REPO / "data" / "cache" / "features" / rid / "meta.json"
    assert feat.done_marker_json == {"complete": True} and feat.clean_on_retry == []
    for hs in (0, 1, 2):
        h = by_id[f"obj_mse_align_b0.25_s1_f0_s{hs}"]
        assert h.depends_on == [f"features_{rid}"]
        assert h.cmd[2] == "src.run" and h.cmd[h.cmd.index("--seed") + 1] == str(hs)
        assert h.done_marker == REPO / "results" / "runs" / f"obj_mse_align_b0.25_s1_f0_s{hs}" / "run.json"
    head_cfg = yaml.safe_load((cfg_root / "objectives_heads" / f"{rid}.yaml").read_text())
    assert head_cfg["model"] == rid and head_cfg["objective"] == "mse_align"
    assert head_cfg["beta"] == 0.25 and head_cfg["run_name"] == "obj_mse_align_b0.25_s1" and head_cfg["task"] == "S4.1"
    assert head_cfg["label_policy"] == "any_positive" and head_cfg["head"]["epochs"] == 1
    # cross-lead: joint mode, beta fixed 0, larger memory, no beta grid.
    cl = by_id["pretrain_cross_lead_predictive_joint_b0_f0_s0"]
    assert cl.gpu_mem_gb == 32 and not any(k.startswith("pretrain_cross_lead_predictive_joint_b0.25") for k in by_id)
    assert "pretrain_none_per_lead_b0_f0_2" not in by_id and "pretrain_none_per_lead_b0_f0_s2" in by_id
    assert "pretrain_none_per_lead_b1_f0_s0" not in by_id
    assert MJ.objective_betas(MJ.Ctx(python="python", configs_root=cfg_root, results_root="r", logs_dir="l",
                                     folds=[0], seeds=[0], head_seeds=[0], beta_grid=[0.5], hours=MJ.DEFAULT_GPU_HOURS),
                              "none") == [0.0]


def test_pretrain_run_id_matches_module_when_importable():
    pretrain = pytest.importorskip("src.objectives.pretrain")
    for name, mode, beta, fold, seed in [("mse_align", "per_lead", 0.25, 0, 1), ("none", "per_lead", 0.0, 3, 2),
                                         ("cross_lead_predictive", "joint", 0.0, 0, 0), ("barlow_leads", "per_lead", 1.0, 0, 0)]:
        cfg = pretrain.PretrainConfig(name=name, objective=name, encoder_mode=mode, beta=beta, outer_fold=fold, seed=seed)
        assert cfg.default_run_id() == MJ.pretrain_run_id(name, mode, beta, fold, seed)


def test_gpu_hours_override_and_epoch_scaling(tmp_path, cfg_root):
    (cfg_root / "objectives" / "mse_align.yaml").write_text(
        (cfg_root / "objectives" / "mse_align.yaml").read_text().replace("epochs: 10", "epochs: 20"))
    qdir = generate(tmp_path, cfg_root, "--only", "objectives", "--beta-grid", "1.0", "--seeds", "0",
                    "--head-seeds", "0", "--gpu-hours-per-job", "obj_head=1,features=0")
    rows = [json.loads(l) for l in (qdir / "objectives.jsonl").read_text().splitlines()]
    est = {r["job_id"]: r["gpu_hours_est"] for r in rows}
    assert est["pretrain_mse_align_per_lead_b1_f0_s0"] == pytest.approx(5.0)  # 20 epochs
    assert est["pretrain_cosine_align_per_lead_b1_f0_s0"] == pytest.approx(2.5)
    assert est["pretrain_cross_lead_predictive_joint_b0_f0_s0"] == pytest.approx(5.0)
    assert est["obj_mse_align_b1_s0_f0_s0"] == 1.0 and est["features_mse_align_per_lead_b1_f0_s0"] == 0.0
    assert MJ.main(["--queues-dir", str(tmp_path / "x"), "--configs-root", str(cfg_root), "--only", "rebaseline",
                    "--gpu-hours-per-job", "nope=1"]) == 2


def test_baseline_names_follow_config_dir(tmp_path, cfg_root):
    ctx = MJ.Ctx(python="python", configs_root=cfg_root, results_root="results/runs", logs_dir="logs/jobs",
                 folds=[0], seeds=[0], head_seeds=[0], beta_grid=[1.0], hours=MJ.DEFAULT_GPU_HOURS)
    assert MJ.baseline_names(ctx) == sorted(p.stem for p in (REPO / "configs" / "baselines").glob("*.yaml")
                                            if not MJ.own_driver(p.stem))
    assert MJ.baseline_names(ctx) == ["classical_gbm", "demographics", "demographics_plus_labels", "random"]
    for p in (cfg_root / "baselines").glob("*.yaml"):
        p.unlink()
    with pytest.raises(FileNotFoundError, match="no baseline configs"):
        MJ.baseline_names(ctx)
    (cfg_root / "baselines").rmdir()
    with pytest.raises(FileNotFoundError):
        MJ.baseline_names(ctx)
    assert MJ.main(["--queues-dir", str(tmp_path / "q"), "--configs-root", str(cfg_root), "--only", "baselines"]) == 2
    (cfg_root / "baselines").mkdir()
    (cfg_root / "baselines" / "extra.yaml").write_text("x: 1\n")
    assert MJ.baseline_names(ctx) == ["extra"]
    jobs = MJ.baselines_jobs(ctx)
    assert [j["job_id"] for j in jobs] == ["baseline_extra_f0_s0"]
    assert jobs[0]["cmd"][2] == "src.baselines.run_baseline" and jobs[0]["done_marker"].endswith("baseline_extra_f0_s0/run.json")
    # a name whose config is not on disk never reaches a queue file
    ctx.baselines = ["ghost"]
    with pytest.raises(FileNotFoundError, match="ghost"):
        MJ.write_queue(MJ.baselines_jobs(ctx), tmp_path / "ghost.jsonl")
    assert not (tmp_path / "ghost.jsonl").exists()


def test_representation_jobs_match_module_naming(tmp_path, cfg_root):
    queues = load_all(generate(tmp_path, cfg_root, "--only", "representation"))
    j = {x.job_id: x for x in queues["representation"]}["repr_anchor_good_disco_f3_s0"]
    assert j.done_marker == REPO / "results" / "runs" / "repr_anchor_good_disco_f3_s0" / "run.json"
    assert j.cmd[1:] == ["-m", "src.compass.representation", "--encoder-id", "anchor_good_disco",
                         "--outer-fold", "3", "--seed", "0", "--device", "cuda:0"]
    src_text = (REPO / "src" / "compass" / "representation.py").read_text()
    assert 'run_id = f"repr_{encoder_id}_f{k}_s{seed}"' in src_text, "representation.py renamed its runs"


class _Parsed(Exception):
    """Raised by the patched parse_args once argparse accepted the argv, so the
    target module's main() stops before touching data."""


@pytest.fixture
def parse_only(monkeypatch):
    orig = argparse.ArgumentParser.parse_args

    def parse_args(self, args=None, namespace=None):
        raise _Parsed(orig(self, args, namespace))

    def check(cmd: list[str]) -> argparse.Namespace:
        assert cmd[1] == "-m"
        mod = importlib.import_module(cmd[2])
        saved = dict(os.environ)
        with pytest.MonkeyPatch.context() as mp:  # only the target's parser is patched
            mp.setattr(argparse.ArgumentParser, "parse_args", parse_args)
            try:
                with pytest.raises(_Parsed) as info:  # SystemExit(2) here means CLI drift
                    mod.main(cmd[3:])
            finally:
                os.environ.clear()
                os.environ.update(saved)
        return info.value.args[0]

    return check


def test_every_generated_command_parses_with_its_module(tmp_path, cfg_root, parse_only):
    """CLI drift guard: each command's argv is accepted by the target module's
    own argparser (the p1 score job once passed flags that did not exist)."""
    pytest.importorskip("torch")
    queues = load_all(generate(tmp_path, cfg_root, "--folds", "0,1", "--seeds", "0", "--head-seeds", "0",
                               "--beta-grid", "0.25"))
    seen: set[tuple[str, ...]] = set()
    n = 0
    for name, jobs in queues.items():
        for j in jobs:
            key = tuple(j.cmd[1:3]) + (j.cmd[3] if j.cmd[2] == "src.compass.p1_runner" else "",)
            if key in seen:
                continue  # one representative per (module, subcommand): the grids only vary numbers
            seen.add(key)
            ns = parse_only(j.cmd)
            n += 1
            if "--run-id" in j.cmd:
                assert ns.run_id == j.cmd[j.cmd.index("--run-id") + 1]
            if "--outer-fold" in j.cmd:
                assert ns.outer_fold == int(j.cmd[j.cmd.index("--outer-fold") + 1])
    assert {k[1] for k in seen} == {"src.run", "src.baselines.run_baseline", "src.compass.p1_runner",
                                    "src.compass.representation", "src.objectives.pretrain", "src.data.features"}
    assert n == 7  # six modules, p1_runner twice (build, score)
    with pytest.raises(SystemExit):
        parse_only([MJ.DEFAULT_PYTHON, "-m", "src.compass.p1_runner", "score", "--run-id", "x", "--encoder-id", "y"])


def test_derive_yaml_keeps_comments_and_quotes_awkward_strings():
    text = MJ.derive_yaml("# c\na: 1   # keep\nnested:\n  a: 5\n", {"a": 2, "new": "v", "s": "x: y", "n": "null"}, "# header")
    parsed = yaml.safe_load(text)
    assert parsed == {"a": 2, "nested": {"a": 5}, "new": "v", "s": "x: y", "n": "null"} and "# c" in text
    with pytest.raises(ValueError):
        MJ.derive_yaml("a: 1\n", {"a": object()}, "# h")


def test_queues_dir_in_repo_is_consistent_with_generator(tmp_path, cfg_root):
    """The tracked queues must be regenerable; a stale queue is a bug."""
    tracked = REPO / "scripts" / "jobs" / "queues"
    if not tracked.is_dir():
        pytest.skip("queues not generated yet")
    baselines_dir = REPO / "configs" / "baselines"
    extra = ["--baselines", ",".join(sorted(p.stem for p in baselines_dir.glob("*.yaml") if not MJ.own_driver(p.stem)))] if baselines_dir.is_dir() else []
    qdir = generate(tmp_path, cfg_root, *extra)
    generated = set(MJ.QUEUE_NAMES) | {"objectives_stageA", "objectives_stageA_crosslead"}
    for p in sorted(tracked.glob("*.jsonl")):
        if p.stem not in generated:  # hand-written experiment queues (D-025, D-026)
            continue
        fresh = (qdir / p.name).read_text().replace(str(cfg_root) + "/", "configs/")
        assert p.read_text() == fresh, f"{p.name} is stale: rerun python -m scripts.jobs.make_jobs"
        for j in RJ.load_queue(p, REPO):
            assert_interpreter_exists(j.cmd)
            for c in MJ.config_paths(j.cmd):
                assert not Path(c).is_absolute() and (REPO / c).is_file(), f"{p.name}: {c}"


def test_min_free_gb_is_a_floor_on_nvidia_smi_free_memory(tmp_path):
    """--min-free-gb: a small job is not placed on a GPU with less free memory than the floor."""
    loaded = RJ.load_queue(write_queue(tmp_path / "q.jsonl", [mk("small", ["true"], tmp_path, gpu=4.0)]), tmp_path)
    kw = dict(max_parallel_per_gpu=2, cpu_budget=4, retry=0, poll_interval=0.1,
              status_path=tmp_path / "s.json", root=tmp_path, use_smi=False)
    smi = {0: (17.0, 48.0), 1: (30.0, 48.0)}
    floor = RJ.Scheduler(loaded, [0, 1], min_free_gb=24.0, **kw)
    assert floor.pick_gpu(floor.jobs[0], smi) == 1
    assert floor.pick_gpu(floor.jobs[0], {0: (17.0, 48.0), 1: (20.0, 48.0)}) is None
    plain = RJ.Scheduler(loaded, [0, 1], **kw)
    assert plain.pick_gpu(plain.jobs[0], smi) == 0  # without the floor the job's own 4 GB decide
