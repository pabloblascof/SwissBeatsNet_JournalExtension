"""S4C backfill: the test-cohort analogues and their composite (``src/compass/cohort_frames.py``) for scored runs.

::

    python -m scripts.experiments.backfill_cohort --dry-run
    nice -n 10 python -m scripts.experiments.backfill_cohort --workers 16
    python -m scripts.experiments.backfill_cohort --only 'own_inner3_*' --workers 8

Registers ``L2_code_hard`` and ``L2_sami_hard`` (``tpr_at_5``, ``auroc``) and
``T3_test_composite`` (``tpr_at_5``) per run, from the run's
``preds_outer_fold_all.parquet`` (``patient_key`` and ``duration_s`` checked
against ``data/cache/metadata.parquet``, as in ``backfill_provenance``). The
ELSA-Brasil analogue is S1.9's ``L2_P2n_code_near_normal`` and is not
re-registered.

Pattern and guarantees are ``backfill_provenance``'s. Rows copy the run's
identity from its latest non-derived registry rows and carry ``notes``
``task=S4C policy=<label policy> backfill=1``. Only the parent appends.
Idempotent: a run with any S4C row is skipped, the check is repeated just
before its rows are appended, and a run's rows are appended in one burst.
Re-run it after new head runs land; nothing else registers these sets.

Cost: about one CPU-minute per run at 1000x bootstrap.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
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

from scripts.experiments import backfill_duration as BD  # noqa: E402
from scripts.experiments import backfill_provenance as BP  # noqa: E402
from src.compass import cohort_frames as CF  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

RUNS_ROOT = REPO_ROOT / "results" / "runs"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
#: The runs the S4C read-out compares: the anchor's reporting runs and every own-encoder head run (inner fold 3
#: and outer folds, wave A included), as fnmatch patterns on run_id.
DEFAULT_ONLY = ("anchor_rebaseline_f*_s*", "own_inner3_*_f*_s*", "own_outer_*_f*_s*")
_S4C = re.compile(rf"(?<!\w)task={re.escape(CF.TASK)}(?![\w.])")


def is_s4c_row(row: dict[str, Any]) -> bool:
    return bool(_S4C.search(row.get("notes") or "")) or CF.is_cohort_set(str(row.get("eval_set", "")))


def registry_index(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """``run_id -> {"combos": {identity: latest timestamp}, "policies": set, "s4c": n}``; derived rows (S1.8,
    S1.9, S4C) never provide the identity."""
    idx: dict[str, dict[str, Any]] = {}
    for row in R.read(path):
        e = idx.setdefault(row["run_id"], {"combos": {}, "policies": set(), "s4c": 0})
        if is_s4c_row(row):
            e["s4c"] += 1
            continue
        if BD.is_s18_row(row) or BP.is_s19_row(row):
            continue
        key = tuple(row.get(k) for k in BD.IDENTITY)
        e["combos"][key] = max(e["combos"].get(key, ""), row["timestamp"])
        m = BD._POLICY.search(row.get("notes") or "")
        if m:
            e["policies"].add(m.group(1))
    return idx


def n_s4c_rows(path: Optional[Path], run_id: str) -> int:
    """S4C rows of ``run_id``; only lines naming the run are parsed."""
    target = path or R.REGISTRY_PATH
    if not target.exists():
        return 0
    needle, n = json.dumps(run_id), 0
    with open(target, encoding="utf-8") as fh:
        for line in fh:
            if needle in line:
                row = json.loads(line)
                if row.get("run_id") == run_id and is_s4c_row(row):
                    n += 1
    return n


def plan(runs: Sequence[Path], idx: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Jobs for runs without S4C rows, plus ``(run_id, reason)`` for every run left out."""
    jobs, skipped = [], []
    for d in runs:
        e = idx.get(d.name)
        if e is None or not e["combos"]:
            skipped.append((d.name, "no registry rows to copy the identity from"))
            continue
        if e["s4c"]:
            skipped.append((d.name, f"already has {e['s4c']} S4C rows"))
            continue
        combo = max(e["combos"], key=e["combos"].get)
        identity = dict(zip(BD.IDENTITY, combo))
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
        try:
            k = BD.run_fold(d, identity)
        except ValueError as exc:
            skipped.append((d.name, str(exc)))
            continue
        jobs.append(dict(run_id=d.name, run_dir=str(d), k=k, seed=int(identity["seed"]), identity=identity,
                         policy=str(policy)))
    return jobs, skipped


_META: Optional[pd.DataFrame] = None
_EVAL: dict[str, int] = {}
_REGISTRY: Optional[Path] = None


def _init(metadata_path: str, eval_kw: dict[str, int], registry_path: Optional[str] = None) -> None:
    global _META, _EVAL, _REGISTRY
    _META = pd.read_parquet(metadata_path, columns=list(BP._META_READ))
    _EVAL = dict(eval_kw)
    _REGISTRY = Path(registry_path) if registry_path else None


def compute(job: dict[str, Any]) -> dict[str, Any]:
    """One run's S4C scalars (the registry is only read, to skip a run finished meanwhile)."""
    t0 = time.time()
    buf = io.StringIO()
    res: dict[str, Any] = {"run_id": job["run_id"], "results": {}, "error": None, "skipped": False}
    try:
        if n_s4c_rows(_REGISTRY, job["run_id"]):
            res.update(skipped=True, log="", seconds=time.time() - t0)
            return res
        assert _META is not None
        with contextlib.redirect_stdout(buf):
            d, k = Path(job["run_dir"]), int(job["k"])
            fold = BP.with_metadata(pd.read_parquet(d / "preds_outer_fold_all.parquet"), _META, d.name)
            folds = set(pd.unique(fold["outer_fold"]).tolist())
            if folds != {k}:
                raise ValueError(f"{d.name}: preds_outer_fold_all holds folds {sorted(folds)}, expected {{{k}}}")
            res["results"] = CF.cohort_sets(fold, seed=int(job["seed"]), n_jobs=1, **_EVAL)
    except Exception:  # noqa: BLE001 -- reported by the parent; the run is left for a re-run
        res["error"] = traceback.format_exc()
    res["log"] = buf.getvalue()
    res["seconds"] = time.time() - t0
    return res


def register(job: dict[str, Any], results: dict[str, Any], *, registry_path: Optional[Path],
             git: str) -> list[dict[str, Any]]:
    ident = job["identity"]
    common = dict(model=str(ident["model"]), objective=str(ident["objective"]), beta=ident["beta"],
                  split=str(ident["split"]), seed=int(ident["seed"]), config_sha=str(ident["config_sha"]),
                  provisional=bool(ident["provisional"]))
    notes = f"task={CF.TASK} policy={job['policy']} backfill=1"
    written = []
    for eval_set, scalars in results.items():
        if not CF.is_cohort_set(eval_set):
            raise ValueError(f"unexpected eval_set {eval_set!r}")
        for sc in scalars:
            row = report.register_scalar(job["run_id"], eval_set=eval_set, result=sc, notes=notes,
                                         registry_path=registry_path, git_sha=git, **common)
            if row is not None:
                written.append(row)
    return written


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(RUNS_ROOT))
    ap.add_argument("--registry", default=None, help="registry path (default: results/registry.jsonl)")
    ap.add_argument("--metadata", default=str(METADATA))
    ap.add_argument("--only", nargs="*", default=None, help="fnmatch patterns on run_id (default: DEFAULT_ONLY)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3, help="as src/run.py scores the L2 frames")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    registry_path = Path(a.registry) if a.registry else None
    eval_kw = dict(n_bootstrap=int(a.n_bootstrap), ci_permutations=int(a.ci_permutations),
                   point_permutations=int(a.point_permutations))
    runs = BD.discover(Path(a.runs_root), tuple(a.only) if a.only is not None else DEFAULT_ONLY)
    jobs, skipped = plan(runs, registry_index(registry_path))
    if a.limit is not None:
        jobs = jobs[: a.limit]
    print(f"[s4c] {len(runs)} run directories; {len(jobs)} to compute; {len(skipped)} skipped", flush=True)
    for run_id, why in skipped:
        print(f"[s4c]   skip {run_id}: {why}", flush=True)
    if a.dry_run or not jobs:
        for j in jobs:
            print(f"[s4c]   would compute {j['run_id']} (fold {j['k']}, seed {j['seed']}, policy {j['policy']}, "
                  f"split {j['identity']['split']})")
        return 0

    git = R.git_sha()
    t0 = time.time()
    done = n_rows = 0
    failures: list[str] = []
    by_id = {j["run_id"]: j for j in jobs}
    workers = max(1, min(int(a.workers), len(jobs)))
    init_args = (str(a.metadata), eval_kw, str(registry_path) if registry_path else None)
    if workers == 1:
        _init(*init_args)
        pool_cm: Any = contextlib.nullcontext(None)
    else:
        pool_cm = mp.get_context("fork").Pool(workers, initializer=_init, initargs=init_args)
    with pool_cm as pool:
        stream = map(compute, jobs) if pool is None else pool.imap_unordered(compute, jobs)
        for res in stream:
            done += 1
            job = by_id[res["run_id"]]
            if res.get("skipped"):
                print(f"[s4c] {done}/{len(jobs)} {res['run_id']}: registered by another process; skipped", flush=True)
                continue
            for line in res["log"].splitlines():
                print(f"[s4c]   {res['run_id']}: {line}", flush=True)
            if res["error"]:
                failures.append(res["run_id"])
                print(f"[s4c] FAILED {res['run_id']} after {res['seconds']:.0f}s:\n{res['error']}", flush=True)
                continue
            if n_s4c_rows(registry_path, res["run_id"]):
                print(f"[s4c] {res['run_id']}: S4C rows appeared meanwhile; not appended", flush=True)
                continue
            written = register(job, res["results"], registry_path=registry_path, git=git)
            n_rows += len(written)
            elapsed = time.time() - t0
            print(f"[s4c] {done}/{len(jobs)} {res['run_id']}: {len(written)} rows, {res['seconds']:.0f}s; "
                  f"elapsed {elapsed / 60:.1f} min, ETA {elapsed / done * (len(jobs) - done) / 60:.1f} min",
                  flush=True)
    print(f"[s4c] done: {done - len(failures)} runs, {n_rows} rows appended, {len(failures)} failed"
          + (f" ({', '.join(failures)})" if failures else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
