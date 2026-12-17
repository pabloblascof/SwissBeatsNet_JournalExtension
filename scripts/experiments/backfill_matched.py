"""Wave C backfill: the demographically matched test-cohort analogues and ``T3m_test_composite`` for scored runs.

Source: ``docs/journal/S4C_IMPROVE.md`` amendment C1 item 3 (D-089) and research note R8 §1.2. The frames are
those of ``src/compass/matched_frames.py`` as committed in f7ebad8. Wave C's primary, ``T3m_test_composite``, is
registered by this backfill only: first for the comparator's inner-fold-3 runs, then for every wave-C run as it
lands.

::

    python -m scripts.experiments.backfill_matched --dry-run
    nice -n 10 python -m scripts.experiments.backfill_matched --only 'own_inner3_e3_cmens_e1_f*_s*' --workers 12

Per run, from ``preds_outer_fold_all.parquet``, it registers every frame of ``matched_frames.SPECS`` with
``tpr_at_5`` and ``auroc``:
- the three components ``L2m_reds``, ``L2m_sami`` and ``L2m_elsa``;
- the sensitivity frames (reported, never decisive);
- ``T3m_test_composite`` (``tpr_at_5``), the unweighted mean of the components, with its joint bootstrap.

Every interval is a 1000x bootstrap of the whole construction (project rule 5). ``patient_key`` and
``duration_s`` are checked against ``data/cache/metadata.parquet`` as in ``backfill_provenance``; age and sex
come from the metadata (``matched_frames.with_age``).

Pattern and guarantees are ``backfill_cohort``'s:
- Rows copy the run's identity from its latest non-derived registry rows.
- Rows carry ``notes`` ``task=S4C.m policy=<label policy> backfill=1``.
- Only the parent appends.
- Idempotent: a run with any S4C.m row is skipped. The check is repeated just before the run's rows are
  appended, in one burst.

Cost: about 15 CPU-minutes per run at 1000x bootstrap (the copied sensitivity frames dominate);
``--names`` restricts the frames.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments import backfill_cohort as BC  # noqa: E402
from scripts.experiments import backfill_duration as BD  # noqa: E402
from scripts.experiments import backfill_provenance as BP  # noqa: E402
from src.compass import matched_frames as MF  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

TASK = "S4C.m"
RUNS_ROOT = REPO_ROOT / "results" / "runs"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
#: Wave C's judged runs: the comparator and the candidates' pseudo-runs (``own_inner3_e3_cmens_e1*``), Track B's
#: single-model runs (the soup and E1 alone), as fnmatch patterns on run_id.
DEFAULT_ONLY = ("own_inner3_e3_cmens_e1*_f*_s*", "own_inner3_soup_f*_s*",
                "own_inner3_own_mc_mse_per_lead_b1_f*_s0_f*_s*")
_TASK_RE = re.compile(rf"(?<!\w)task={re.escape(TASK)}(?![\w.])")
_META_COLS = (*BP._META_READ, "age", "sex")


def is_matched_row(row: dict[str, Any]) -> bool:
    return bool(_TASK_RE.search(row.get("notes") or "")) or MF.is_matched_set(str(row.get("eval_set", "")))


def registry_index(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """``run_id -> {"combos": {identity: latest timestamp}, "policies": set, "s4c": n}`` where ``s4c`` counts this
    backfill's rows; derived rows (S1.8, S1.9, S4C, S4C.m) never provide the identity."""
    idx: dict[str, dict[str, Any]] = {}
    for row in R.read(path):
        e = idx.setdefault(row["run_id"], {"combos": {}, "policies": set(), "s4c": 0})
        if is_matched_row(row):
            e["s4c"] += 1
            continue
        if BC.is_s4c_row(row) or BD.is_s18_row(row) or BP.is_s19_row(row):
            continue
        key = tuple(row.get(k) for k in BD.IDENTITY)
        e["combos"][key] = max(e["combos"].get(key, ""), row["timestamp"])
        m = BD._POLICY.search(row.get("notes") or "")
        if m:
            e["policies"].add(m.group(1))
    return idx


def n_matched_rows(path: Optional[Path], run_id: str) -> int:
    """S4C.m rows of ``run_id``; only lines naming the run are parsed."""
    target = path or R.REGISTRY_PATH
    if not target.exists():
        return 0
    needle, n = json.dumps(run_id), 0
    with open(target, encoding="utf-8") as fh:
        for line in fh:
            if needle in line:
                row = json.loads(line)
                if row.get("run_id") == run_id and is_matched_row(row):
                    n += 1
    return n


_META: Optional[pd.DataFrame] = None
_EVAL: dict[str, Any] = {}
_REGISTRY: Optional[Path] = None


def _init(metadata_path: str, eval_kw: dict[str, Any], registry_path: Optional[str] = None) -> None:
    global _META, _EVAL, _REGISTRY
    _META = pd.read_parquet(metadata_path, columns=list(dict.fromkeys(_META_COLS)))
    _EVAL = dict(eval_kw)
    _REGISTRY = Path(registry_path) if registry_path else None


def compute(job: dict[str, Any]) -> dict[str, Any]:
    """One run's matched-frame scalars (the registry is only read, to skip a run finished meanwhile)."""
    t0 = time.time()
    buf = io.StringIO()
    res: dict[str, Any] = {"run_id": job["run_id"], "results": {}, "error": None, "skipped": False}
    try:
        if n_matched_rows(_REGISTRY, job["run_id"]):
            res.update(skipped=True, log="", seconds=time.time() - t0)
            return res
        assert _META is not None
        with contextlib.redirect_stdout(buf):
            d, k = Path(job["run_dir"]), int(job["k"])
            fold = BP.with_metadata(pd.read_parquet(d / "preds_outer_fold_all.parquet"),
                                    _META[list(BP._META_READ)], d.name)
            folds = set(pd.unique(fold["outer_fold"]).tolist())
            if folds != {k}:
                raise ValueError(f"{d.name}: preds_outer_fold_all holds folds {sorted(folds)}, expected {{{k}}}")
            fold = MF.with_age(fold, _META[["record", "age", "sex"]])
            ev = dict(_EVAL)
            names = tuple(ev.pop("names"))
            res["results"] = MF.matched_sets(fold, names=names, seed=int(job["seed"]), n_jobs=1, **ev)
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
    notes = f"task={TASK} policy={job['policy']} backfill=1"
    written = []
    for eval_set, scalars in results.items():
        if not MF.is_matched_set(eval_set):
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
    ap.add_argument("--names", default=",".join(MF.SPECS),
                    help="comma-separated matched frames (default: all of matched_frames.SPECS)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3, help="as the S4C analogues are scored")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    names = [n.strip() for n in a.names.split(",") if n.strip()]
    unknown = [n for n in names if n not in MF.SPECS]
    if unknown:
        raise SystemExit(f"unknown matched frame(s) {unknown}; one of {list(MF.SPECS)}")
    registry_path = Path(a.registry) if a.registry else None
    eval_kw = dict(names=names, n_bootstrap=int(a.n_bootstrap), ci_permutations=int(a.ci_permutations),
                   point_permutations=int(a.point_permutations))
    runs = BD.discover(Path(a.runs_root), tuple(a.only) if a.only is not None else DEFAULT_ONLY)
    jobs, skipped = BC.plan(runs, registry_index(registry_path))
    skipped = [(r, w.replace("S4C rows", "S4C.m rows")) for r, w in skipped]
    if a.limit is not None:
        jobs = jobs[: a.limit]
    print(f"[s4c.m] {len(runs)} run directories; {len(jobs)} to compute; {len(skipped)} skipped", flush=True)
    for run_id, why in skipped:
        print(f"[s4c.m]   skip {run_id}: {why}", flush=True)
    if a.dry_run or not jobs:
        for j in jobs:
            print(f"[s4c.m]   would compute {j['run_id']} (fold {j['k']}, seed {j['seed']}, policy {j['policy']}, "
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
                print(f"[s4c.m] {done}/{len(jobs)} {res['run_id']}: registered by another process; skipped",
                      flush=True)
                continue
            for line in res["log"].splitlines():
                print(f"[s4c.m]   {res['run_id']}: {line}", flush=True)
            if res["error"]:
                failures.append(res["run_id"])
                print(f"[s4c.m] FAILED {res['run_id']} after {res['seconds']:.0f}s:\n{res['error']}", flush=True)
                continue
            if n_matched_rows(registry_path, res["run_id"]):
                print(f"[s4c.m] {res['run_id']}: S4C.m rows appeared meanwhile; not appended", flush=True)
                continue
            written = register(job, res["results"], registry_path=registry_path, git=git)
            n_rows += len(written)
            elapsed = time.time() - t0
            print(f"[s4c.m] {done}/{len(jobs)} {res['run_id']}: {len(written)} rows, {res['seconds']:.0f}s; "
                  f"elapsed {elapsed / 60:.1f} min, ETA {elapsed / done * (len(jobs) - done) / 60:.1f} min",
                  flush=True)
    print(f"[s4c.m] done: {done - len(failures)} runs, {n_rows} rows appended, {len(failures)} failed"
          + (f" ({', '.join(failures)})" if failures else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
