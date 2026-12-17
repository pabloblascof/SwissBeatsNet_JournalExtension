"""S6.4 subgroups and S6.6 clinical utility / calibration, computed from saved predictions.

::

    python -m scripts.experiments.s6_utility_subgroups --dry-run          # list what would run
    nice -n 10 python -m scripts.experiments.s6_utility_subgroups --workers 12
    python -m scripts.experiments.s6_utility_subgroups --tasks S6.6 --only 'anchor_rebaseline_f0_s*'

No training. The inputs are the saved per-record predictions of existing runs
(``results/runs/<run_id>/preds_outer_fold_all.parquet``). By default these
are the re-baselined anchor (``anchor_rebaseline_f<k>_s<s>``), the S3.4 1D
ResNet (``baseline_resnet1d_f<k>_s<s>``) and the S3.2 age + sex logistic
regression (``baseline_demographics_f<k>_s<s>``). Every set is built on the
S1.8 duration-aware construction: records of >= 8 s only, 2% prevalence, 5
replicates (``src/compass/subgroups.py`` for S6.4, ``src/compass/utility.py``
for S6.6). The S6.6 prior-shift correction reads each run's effective
training prevalence from its ``config.yaml`` / ``run.json`` (and, for the
logistic regression, ``model.pkl``). A run where that prevalence is unclear
gets no ``_prior`` rows, and the manifest says why.

The pattern follows ``scripts/experiments/backfill_duration.py``. Nothing is
written into a run directory. Rows reach the registry only through
:func:`src.run.register_results`, and only from the parent process: the
workers compute and one writer appends. Each row copies the run's own
``(model, objective, beta, split, seed, config_sha, provisional)`` from its
existing registry rows (S1.8 / S6.4 / S6.6 rows excluded) and carries
``notes`` ``task=<S6.4|S6.6> policy=<the run's label policy>
from_saved_preds=1``. The policy comes from ``config.yaml`` and is
cross-checked against the run's rows.

Idempotent per (run, task). A run with any row of a task is skipped for that
task, both at start-up and again just before its rows are appended. One job's
rows are appended in a single burst after they are all computed. The strata
and frames skipped (below the battery's 5-positive threshold, or no
``pi_train``) are written, with the effective training prevalence of every
run, to ``results/experiments/s6_utility_subgroups.json``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import fnmatch  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional, Sequence  # noqa: E402

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import duration as D  # noqa: E402
from src.compass import subgroups as SG  # noqa: E402
from src.compass import utility as U  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402

RUNS_ROOT = REPO_ROOT / "results" / "runs"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
MANIFEST = REPO_ROOT / "results" / "experiments" / "s6_utility_subgroups.json"
#: The runs covered by default: the anchor, the 1D ResNet and the age + sex logistic regression.
DEFAULT_RUNS = re.compile(r"^(anchor_rebaseline|baseline_resnet1d|baseline_demographics)_f\d+_s\d+$")
IDENTITY = ("model", "objective", "beta", "split", "seed", "config_sha", "provisional")
TASKS = (SG.TASK, U.TASK)
PREFIX_OF = {SG.TASK: SG.PREFIX, U.TASK: U.PREFIX}
#: Metrics a job registers, passed to ``register_results`` (scalars carry their own metric).
METRICS_OF = {SG.TASK: SG.METRICS, U.TASK: U.UTILITY_METRICS + U.CALIBRATION_METRICS}
#: Columns the S6 sets need that older prediction files may lack.
META_COLUMNS = ("duration_s", "outer_fold", "age_band", "sex", "near_normal_six", "normal_ecg")
_POLICY = re.compile(r"(?<!\w)policy=([^\s;,()\[\]]+)")


def row_task(row: dict[str, Any]) -> Optional[str]:
    """``S6.4`` / ``S6.6`` for a row of either family (by its tag or its eval-set prefix), else ``None``."""
    notes, eval_set = row.get("notes") or "", str(row.get("eval_set", ""))
    for task in TASKS:
        if re.search(rf"(?<!\w)task={re.escape(task)}(?![\w.])", notes) or eval_set.startswith(PREFIX_OF[task]):
            return task
    return None


def _is_derived(row: dict[str, Any]) -> bool:
    """Rows produced from saved predictions by a later task (S1.8, S6.4, S6.6): never the identity source."""
    notes = row.get("notes") or ""
    return (row_task(row) is not None or D.is_duration_set(str(row.get("eval_set", "")))
            or bool(re.search(rf"(?<!\w)task={re.escape(D.TASK)}(?![\w.])", notes)))


def registry_index(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """``run_id -> {"combos": {identity: latest timestamp}, "policies": set, "S6.4": n, "S6.6": n}``."""
    idx: dict[str, dict[str, Any]] = {}
    for row in R.read(path):
        e = idx.setdefault(row["run_id"], {"combos": {}, "policies": set(), **{t: 0 for t in TASKS}})
        task = row_task(row)
        if task is not None:
            e[task] += 1
            continue
        if _is_derived(row):
            continue
        key = tuple(row.get(k) for k in IDENTITY)
        e["combos"][key] = max(e["combos"].get(key, ""), row["timestamp"])
        m = _POLICY.search(row.get("notes") or "")
        if m:
            e["policies"].add(m.group(1))
    return idx


def n_task_rows(path: Optional[Path], run_id: str, task: str) -> int:
    return sum(1 for r in R.read(path) if r["run_id"] == run_id and row_task(r) == task)


def discover(runs_root: Path, only: Sequence[str] = ()) -> list[Path]:
    """Run directories with ``preds_outer_fold_all.parquet``: the default families, or the ``only`` patterns."""
    out = []
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir() or not (d / "preds_outer_fold_all.parquet").is_file():
            continue
        if only:
            if not any(fnmatch.fnmatch(d.name, p) for p in only):
                continue
        elif not DEFAULT_RUNS.match(d.name):
            continue
        out.append(d)
    return out


def run_fold(run_dir: Path, identity: dict[str, Any]) -> int:
    """The reporting fold: ``run.json``'s ``outer_fold``, else the split name, else the run_id."""
    rj = run_dir / "run.json"
    if rj.is_file():
        try:
            k = json.loads(rj.read_text()).get("outer_fold")
            if k is not None:
                return int(k)
        except json.JSONDecodeError:
            pass
    m = re.match(r"outer_fold_(\d+)", str(identity.get("split", ""))) or re.search(r"_f(\d+)_s\d+", run_dir.name)
    if not m:
        raise ValueError(f"{run_dir.name}: cannot tell the reporting fold")
    return int(m.group(1))


def plan(runs: Sequence[Path], idx: dict[str, dict[str, Any]], tasks: Sequence[str] = TASKS
         ) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """One job per (run, task) without rows of that task, plus ``(run_id / task, reason)`` for everything left out."""
    jobs, skipped = [], []
    for d in runs:
        e = idx.get(d.name)
        if e is None or not e["combos"]:
            skipped.append((d.name, "no registry rows to copy the identity from"))
            continue
        combo = max(e["combos"], key=e["combos"].get)  # the latest registration of this run_id
        identity = dict(zip(IDENTITY, combo))
        note = f"{len(e['combos'])} identities under this run_id; the latest used" if len(e["combos"]) > 1 else None
        policy = None
        cfg_path = d / "config.yaml"
        if cfg_path.is_file():
            policy = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("label_policy")
        if policy is None and len(e["policies"]) == 1:
            policy = next(iter(e["policies"]))
        if policy is None:
            skipped.append((d.name, "label policy unknown (no config.yaml label_policy, no single policy= in rows)"))
            continue
        if e["policies"] and e["policies"] != {policy}:
            skipped.append((d.name, f"config policy {policy!r} disagrees with its rows' {sorted(e['policies'])}"))
            continue
        for task in tasks:
            if e[task]:
                skipped.append((f"{d.name} {task}", f"already has {e[task]} {task} rows"))
                continue
            jobs.append(dict(run_id=d.name, run_dir=str(d), task=task, k=run_fold(d, identity),
                             seed=int(identity["seed"]), identity=identity, policy=str(policy), note=note))
    return jobs, skipped


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_META: Optional[pd.DataFrame] = None
_METADATA_PATH: Optional[str] = None
_EVAL: dict[str, int] = {}


def _init(metadata_path: str, eval_kw: dict[str, int]) -> None:
    global _META, _METADATA_PATH, _EVAL
    _META, _METADATA_PATH, _EVAL = None, metadata_path, dict(eval_kw)


def _with_metadata(df: pd.DataFrame, what: str) -> pd.DataFrame:
    """Join the S6 columns a predictions frame lacks from ``metadata.parquet`` (read once per worker)."""
    global _META
    missing = [c for c in META_COLUMNS if c not in df.columns]
    if not missing:
        return df
    if _META is None:
        _META = pd.read_parquet(_METADATA_PATH, columns=["record", *META_COLUMNS])
    out = df.merge(_META[["record", *missing]], on="record", how="left", validate="one_to_one")
    for c in ("duration_s", "outer_fold"):
        if c in missing and out[c].isna().any():
            raise ValueError(f"{what}: {int(out[c].isna().sum())} record(s) missing from the metadata")
    return out


def compute(job: dict[str, Any]) -> dict[str, Any]:
    """One (run, task): its scalars and its skips (no registry access here)."""
    t0 = time.time()
    buf = io.StringIO()
    res: dict[str, Any] = {"run_id": job["run_id"], "task": job["task"], "results": {}, "skipped": [], "error": None}
    try:
        with contextlib.redirect_stdout(buf):
            d, k = Path(job["run_dir"]), int(job["k"])
            fold = _with_metadata(pd.read_parquet(d / "preds_outer_fold_all.parquet"), f"{d.name} fold")
            folds = set(pd.unique(fold["outer_fold"]).tolist())
            if folds != {k}:
                raise ValueError(f"{d.name}: preds_outer_fold_all holds folds {sorted(folds)}, expected {{{k}}}")
            kw = dict(seed=int(job["seed"]), n_jobs=1, **_EVAL)
            if job["task"] == SG.TASK:
                res["results"], res["skipped"] = SG.subgroup_sets(fold, **kw)
            else:
                cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
                info = json.loads((d / "run.json").read_text()) if (d / "run.json").is_file() else {}
                pi_train, how = U.effective_training_prevalence(cfg, info, d)
                res["pi_train"], res["pi_train_how"] = pi_train, how
                res["results"], res["skipped"] = U.utility_sets(fold, pi_train=pi_train, pi_train_how=how, **kw)
    except Exception:  # noqa: BLE001 -- reported by the parent, the job is left for a re-run
        res["error"] = traceback.format_exc()
    res["log"] = buf.getvalue()
    res["seconds"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def notes_for(job: dict[str, Any]) -> str:
    return f"task={job['task']} policy={job['policy']} from_saved_preds=1"


def register(job: dict[str, Any], results: dict[str, Any], *, registry_path: Optional[Path], git: str,
             eval_kw: dict[str, int]) -> list[dict[str, Any]]:
    """Append one job's rows through ``src.run.register_results`` (scalars only, nothing on disk)."""
    from src import run as RUN

    ident = job["identity"]
    common = dict(model=str(ident["model"]), objective=str(ident["objective"]), beta=ident["beta"],
                  split=str(ident["split"]), seed=int(ident["seed"]), config_sha=str(ident["config_sha"]),
                  provisional=bool(ident["provisional"]))
    if any(isinstance(v, pd.DataFrame) for v in results.values()):
        raise TypeError("S6 results must be scalars; a frame would be written into the run directory")
    return RUN.register_results(job["run_id"], None, results, common, metrics=METRICS_OF[job["task"]],
                                n_bootstrap=eval_kw["n_bootstrap"], ci_permutations=eval_kw["ci_permutations"],
                                point_permutations=eval_kw["point_permutations"],
                                interior_point_permutations=eval_kw["point_permutations"], n_jobs=1,
                                registry_path=registry_path, git_sha=git, notes=notes_for(job))


def update_manifest(path: Path, job: dict[str, Any], res: dict[str, Any], n_rows: int) -> None:
    """Record one job's skips (and, for S6.6, the effective training prevalence) in the manifest."""
    data = json.loads(path.read_text()) if path.is_file() else {}
    entry: dict[str, Any] = {"n_rows": int(n_rows), "skipped": res.get("skipped", []),
                             "eval_sets": sorted(res.get("results", {})), "git_sha": R.git_sha()}
    if job["task"] == U.TASK:
        entry.update(pi_train=res.get("pi_train"), pi_train_how=res.get("pi_train_how"))
    data.setdefault(job["run_id"], {})[job["task"]] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(RUNS_ROOT))
    ap.add_argument("--registry", default=None, help="registry path (default: results/registry.jsonl)")
    ap.add_argument("--metadata", default=str(METADATA))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--only", nargs="*", default=(), help="fnmatch patterns on run_id (default: the three families)")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="at most this many jobs (after ordering)")
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3,
                    help="interior-proxy count, as src/run.py and the S1.8 sets use")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    registry_path = Path(a.registry) if a.registry else None
    eval_kw = dict(n_bootstrap=int(a.n_bootstrap), ci_permutations=int(a.ci_permutations),
                   point_permutations=int(a.point_permutations))
    runs = discover(Path(a.runs_root), a.only)
    jobs, skipped = plan(runs, registry_index(registry_path), a.tasks)
    # The anchor first (the paper's reference, and cheap: continuous logits need one official permutation),
    # then the rest, the heavier S6.4 jobs before S6.6.
    jobs.sort(key=lambda j: (not j["run_id"].startswith("anchor_"), j["task"] != SG.TASK, j["run_id"]))
    if a.limit is not None:
        jobs = jobs[: a.limit]
    print(f"[s6] {len(runs)} run directories; {len(jobs)} job(s) to compute; {len(skipped)} left out", flush=True)
    for what, why in skipped:
        print(f"[s6]   skip {what}: {why}", flush=True)
    for j in jobs:
        if j["note"]:
            print(f"[s6]   {j['run_id']}: {j['note']}", flush=True)
    if a.dry_run or not jobs:
        for j in jobs:
            print(f"[s6]   would compute {j['run_id']} {j['task']} (fold {j['k']}, seed {j['seed']}, "
                  f"policy {j['policy']}, split {j['identity']['split']})")
        return 0

    git = R.git_sha()
    t0 = time.time()
    done = n_rows = 0
    failures: list[str] = []
    by_key = {(j["run_id"], j["task"]): j for j in jobs}
    workers = max(1, min(int(a.workers), len(jobs)))
    if workers == 1:  # inline: no pool (tests, debugging)
        _init(str(a.metadata), eval_kw)
        pool_cm: Any = contextlib.nullcontext(None)
    else:
        pool_cm = mp.get_context("fork").Pool(workers, initializer=_init, initargs=(str(a.metadata), eval_kw))
    with pool_cm as pool:
        stream = map(compute, jobs) if pool is None else pool.imap_unordered(compute, jobs)
        for res in stream:
            done += 1
            job = by_key[(res["run_id"], res["task"])]
            tag = f"{res['run_id']} {res['task']}"
            for line in res["log"].splitlines():
                print(f"[s6]   {tag}: {line}", flush=True)
            if res["error"]:
                failures.append(tag)
                print(f"[s6] FAILED {tag} after {res['seconds']:.0f}s:\n{res['error']}", flush=True)
                continue
            already = n_task_rows(registry_path, res["run_id"], res["task"])
            if already:
                print(f"[s6] {tag}: {already} {res['task']} rows appeared meanwhile; not appended", flush=True)
                continue
            written = register(job, res["results"], registry_path=registry_path, git=git, eval_kw=eval_kw)
            n_rows += len(written)
            update_manifest(Path(a.manifest), job, res, len(written))
            for s in res["skipped"]:
                print(f"[s6]   {tag}: skipped {s}", flush=True)
            elapsed = time.time() - t0
            eta = elapsed / done * (len(jobs) - done)
            print(f"[s6] {done}/{len(jobs)} {tag}: {len(written)} rows, {len(res['skipped'])} skip(s), "
                  f"{res['seconds']:.0f}s; elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
    print(f"[s6] done: {done - len(failures)} job(s), {n_rows} rows appended, {len(failures)} failed"
          + (f" ({', '.join(failures)})" if failures else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
