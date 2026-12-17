"""S1.8 backfill: the duration-aware eval sets (``src/compass/duration.py``) for every existing run.

::

    python -m scripts.experiments.backfill_duration --dry-run            # list what would run
    python -m scripts.experiments.backfill_duration --workers 48         # everything not yet done
    python -m scripts.experiments.backfill_duration --only 'anchor_rebaseline_f*' --workers 15

The input is every directory under ``results/runs/`` that holds
``preds_outer_fold_all.parquet`` and a ``run.json`` or ``config.yaml``: the
anchor re-baseline and its policy sweep, the baselines, the S4.1 / S4.2 /
long arms, the fine-tuning and head-improvement runs, and any ``tta_*`` runs.
``L2_*`` comes from the fold's saved predictions. ``DA_*`` also needs
``preds_train_pool_f<k>.parquet``, the offset's only source, and is skipped
with a logged note when that file is absent (``baseline_random`` writes
none). Durations and fold ids come from ``data/cache/metadata.parquet``,
because the training-pool files carry neither. The guard in
:func:`src.compass.duration.training_offset` raises if a training-pool record
belongs to the reporting fold.

Nothing is written into a run directory. As with the S0.6 ``REP_*`` sets, the
frames are determined by the saved predictions, the run seed and the
construction. Rows reach the registry only through
:func:`src.run.register_results`, and only from the parent process: the
workers compute and one writer appends. Each row carries the run's own
``(model, objective, beta, split, seed, config_sha, provisional)``, read back
from its existing registry rows, and ``notes`` ``task=S1.8 policy=<the run's
label policy> backfill=1``. The policy comes from the run's ``config.yaml``
and is cross-checked against its rows.

Idempotent: a run with any S1.8 row is skipped at start-up, again when a
worker picks it up, and again just before its rows are appended. The results
of one run are appended in a single burst after they are all computed, so an
interrupted backfill leaves whole runs, never half of one. Two processes can
therefore share the work from opposite ends, for example
``--priority long_,s42_,obj_,... --reverse-within`` next to a default-order
process.

Cost: about 25 CPU-minutes per run at 1000x bootstrap, mostly the four
``DA_*`` frames of ~73k records. The official scorer's permutation loop is
the floor.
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
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402

RUNS_ROOT = REPO_ROOT / "results" / "runs"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
#: The run identity every S1.8 row copies from the run's existing rows.
IDENTITY = ("model", "objective", "beta", "split", "seed", "config_sha", "provisional")
#: Families in the order they are scheduled (the report's comparison first).
PRIORITY = ("anchor_rebaseline_f", "baseline_", "ft_", "improve_", "obj_", "s42_", "long_", "tta_",
            "anchor_rebaseline_policy_")
_S18 = re.compile(rf"(?<!\w)task={re.escape(D.TASK)}(?![\w.])")
_POLICY = re.compile(r"(?<!\w)policy=([^\s;,()\[\]]+)")


def is_s18_row(row: dict[str, Any]) -> bool:
    return bool(_S18.search(row.get("notes") or "")) or D.is_duration_set(str(row.get("eval_set", "")))


def priority(run_id: str, prefixes: Sequence[str] = PRIORITY) -> int:
    for i, p in enumerate(prefixes):
        if run_id.startswith(p):
            return i
    return len(prefixes)


def discover(runs_root: Path, only: Sequence[str] = (), prefixes: Sequence[str] = PRIORITY,
             reverse_within: bool = False) -> list[Path]:
    """Run directories with ``preds_outer_fold_all.parquet`` and a ``run.json`` or ``config.yaml``.

    Without ``only``, only the families named in ``prefixes`` are taken. Those
    are the runs registered before S1.8 existed; a run made since computes
    its own S1.8 sets in its battery, and back-filling it while it is still
    registering could duplicate its rows. Runs are ordered by family, then
    by name, or by reverse name with ``reverse_within``, so that a second
    process can start from the other end of a family.
    """
    out = []
    for d in runs_root.iterdir():
        if not d.is_dir() or not (d / "preds_outer_fold_all.parquet").is_file():
            continue
        if not ((d / "run.json").is_file() or (d / "config.yaml").is_file()):
            continue
        if only and not any(fnmatch.fnmatch(d.name, p) for p in only):
            continue
        if not only and priority(d.name, prefixes) == len(prefixes):
            continue
        out.append(d)
    out = sorted(out, key=lambda d: d.name, reverse=reverse_within)
    return sorted(out, key=lambda d: priority(d.name, prefixes))


def registry_index(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """``run_id -> {"combos": {identity: latest timestamp}, "policies": set, "s18": n}``."""
    idx: dict[str, dict[str, Any]] = {}
    for row in R.read(path):
        e = idx.setdefault(row["run_id"], {"combos": {}, "policies": set(), "s18": 0})
        if is_s18_row(row):
            e["s18"] += 1
            continue
        key = tuple(row.get(k) for k in IDENTITY)
        e["combos"][key] = max(e["combos"].get(key, ""), row["timestamp"])
        m = _POLICY.search(row.get("notes") or "")
        if m:
            e["policies"].add(m.group(1))
    return idx


def n_s18_rows(path: Optional[Path], run_id: str) -> int:
    return sum(1 for r in R.read(path) if r["run_id"] == run_id and is_s18_row(r))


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


def plan(runs: Sequence[Path], idx: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Jobs for runs without S1.8 rows, plus ``(run_id, reason)`` for every run left out."""
    jobs, skipped = [], []
    for d in runs:
        e = idx.get(d.name)
        if e is None or not e["combos"]:
            skipped.append((d.name, "no registry rows to copy the identity from"))
            continue
        if e["s18"]:
            skipped.append((d.name, f"already has {e['s18']} S1.8 rows"))
            continue
        combo = max(e["combos"], key=e["combos"].get)   # the latest registration of this run_id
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
        jobs.append(dict(run_id=d.name, run_dir=str(d), k=run_fold(d, identity), seed=int(identity["seed"]),
                         identity=identity, policy=str(policy), note=note))
    return jobs, skipped


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_META: Optional[pd.DataFrame] = None
_EVAL: dict[str, int] = {}
_REGISTRY: Optional[Path] = None


def _init(metadata_path: str, eval_kw: dict[str, int], registry_path: Optional[str] = None) -> None:
    global _META, _EVAL, _REGISTRY
    _META = pd.read_parquet(metadata_path, columns=["record", "duration_s", "outer_fold"])
    _EVAL = dict(eval_kw)
    _REGISTRY = Path(registry_path) if registry_path else None


def _with_metadata(df: pd.DataFrame, what: str) -> pd.DataFrame:
    assert _META is not None
    out = df.drop(columns=[c for c in ("duration_s", "outer_fold") if c in df.columns])
    out = out.merge(_META, on="record", how="left", validate="one_to_one")
    if out["duration_s"].isna().any() or out["outer_fold"].isna().any():
        raise ValueError(f"{what}: {int(out['duration_s'].isna().sum())} record(s) missing from the metadata")
    return out


def compute(job: dict[str, Any]) -> dict[str, Any]:
    """One run's S1.8 scalars (the registry is only read, to skip a run finished meanwhile)."""
    t0 = time.time()
    buf = io.StringIO()
    res: dict[str, Any] = {"run_id": job["run_id"], "results": {}, "error": None, "da": False, "skipped": False}
    try:
        if n_s18_rows(_REGISTRY, job["run_id"]):   # another backfill process registered it since planning
            res.update(skipped=True, log="", seconds=time.time() - t0)
            return res
        with contextlib.redirect_stdout(buf):
            d, k = Path(job["run_dir"]), int(job["k"])
            fold = pd.read_parquet(d / "preds_outer_fold_all.parquet")
            if "duration_s" not in fold.columns or "outer_fold" not in fold.columns:
                fold = _with_metadata(fold, f"{d.name} fold")
            folds = set(pd.unique(fold["outer_fold"]).tolist())
            if folds != {k}:
                raise ValueError(f"{d.name}: preds_outer_fold_all holds folds {sorted(folds)}, expected {{{k}}}")
            tp = d / f"preds_train_pool_f{k}.parquet"
            train = None
            if tp.is_file():
                train = _with_metadata(pd.read_parquet(tp), f"{d.name} {tp.name}")
                res["da"] = True
            else:
                print(f"[backfill] {d.name}: {tp.name} absent; DA_* skipped (the offset is only ever "
                      "estimated on training-pool predictions)")
            res["results"] = D.duration_sets(
                fold, train, proxies=("L2", "DA") if train is not None else ("L2",), seed=int(job["seed"]),
                reporting_fold=k, train_source=f"{d.name}/{tp.name}", n_jobs=1, **_EVAL)
            off = res["results"].get("DA_outer_fold_all")
            res["offset"] = off[0].extra.get("offset") if off else None
    except Exception:  # noqa: BLE001 -- reported by the parent, the run is left for a re-run
        res["error"] = traceback.format_exc()
    res["log"] = buf.getvalue()
    res["seconds"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def register(job: dict[str, Any], results: dict[str, Any], *, registry_path: Optional[Path], git: str,
             eval_kw: dict[str, int]) -> list[dict[str, Any]]:
    """Append one run's S1.8 rows through ``src.run.register_results`` (scalars only, nothing on disk)."""
    from src import run as RUN

    ident = job["identity"]
    common = dict(model=str(ident["model"]), objective=str(ident["objective"]), beta=ident["beta"],
                  split=str(ident["split"]), seed=int(ident["seed"]), config_sha=str(ident["config_sha"]),
                  provisional=bool(ident["provisional"]))
    notes = f"task={D.TASK} policy={job['policy']} backfill=1"
    if any(isinstance(v, pd.DataFrame) for v in results.values()):
        raise TypeError("S1.8 results must be scalars; a frame would be written into the run directory")
    return RUN.register_results(job["run_id"], None, results, common, metrics=D.METRICS,
                                n_bootstrap=eval_kw["n_bootstrap"], ci_permutations=eval_kw["ci_permutations"],
                                point_permutations=eval_kw["point_permutations"],
                                interior_point_permutations=eval_kw["point_permutations"], n_jobs=1,
                                registry_path=registry_path, git_sha=git, notes=notes)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(RUNS_ROOT))
    ap.add_argument("--registry", default=None, help="registry path (default: results/registry.jsonl)")
    ap.add_argument("--metadata", default=str(METADATA))
    ap.add_argument("--only", nargs="*", default=(), help="fnmatch patterns on run_id")
    ap.add_argument("--workers", type=int, default=max(1, min(48, (os.cpu_count() or 2) - 8)))
    ap.add_argument("--limit", type=int, default=None, help="at most this many runs (after ordering)")
    ap.add_argument("--priority", default=",".join(PRIORITY),
                    help="comma-separated run_id prefixes, in scheduling order")
    ap.add_argument("--reverse-within", action="store_true",
                    help="within a family, schedule runs in reverse name order")
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3,
                    help="interior-proxy count, as src/run.py uses for every non-outer_fold_all set")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    registry_path = Path(a.registry) if a.registry else None
    eval_kw = dict(n_bootstrap=int(a.n_bootstrap), ci_permutations=int(a.ci_permutations),
                   point_permutations=int(a.point_permutations))
    runs = discover(Path(a.runs_root), a.only, tuple(p for p in a.priority.split(",") if p), a.reverse_within)
    idx = registry_index(registry_path)
    jobs, skipped = plan(runs, idx)
    if a.limit is not None:
        jobs = jobs[: a.limit]
    print(f"[backfill] {len(runs)} run directories; {len(jobs)} to compute; {len(skipped)} skipped", flush=True)
    for run_id, why in skipped:
        print(f"[backfill]   skip {run_id}: {why}", flush=True)
    for j in jobs:
        if j["note"]:
            print(f"[backfill]   {j['run_id']}: {j['note']}", flush=True)
    if a.dry_run or not jobs:
        for j in jobs:
            print(f"[backfill]   would compute {j['run_id']} (fold {j['k']}, seed {j['seed']}, "
                  f"policy {j['policy']}, split {j['identity']['split']})")
        return 0

    git = R.git_sha()
    t0 = time.time()
    done = n_rows = 0
    failures: list[str] = []
    by_id = {j["run_id"]: j for j in jobs}
    workers = max(1, min(int(a.workers), len(jobs)))
    init_args = (str(a.metadata), eval_kw, str(registry_path) if registry_path else None)
    if workers == 1:  # inline: no pool (tests, debugging)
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
                print(f"[backfill] {done}/{len(jobs)} {res['run_id']}: registered by another process "
                      "since planning; skipped", flush=True)
                continue
            for line in res["log"].splitlines():
                print(f"[backfill]   {res['run_id']}: {line}", flush=True)
            if res["error"]:
                failures.append(res["run_id"])
                print(f"[backfill] FAILED {res['run_id']} after {res['seconds']:.0f}s:\n{res['error']}", flush=True)
                continue
            already = n_s18_rows(registry_path, res["run_id"])
            if already:
                print(f"[backfill] {res['run_id']}: {already} S1.8 rows appeared meanwhile; not appended", flush=True)
                continue
            written = register(job, res["results"], registry_path=registry_path, git=git, eval_kw=eval_kw)
            n_rows += len(written)
            elapsed = time.time() - t0
            eta = elapsed / done * (len(jobs) - done)
            off = f"offset={res['offset']:.3f}" if res.get("offset") is not None else "no DA"
            print(f"[backfill] {done}/{len(jobs)} {res['run_id']}: {len(written)} rows, {off}, "
                  f"{res['seconds']:.0f}s; elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
    print(f"[backfill] done: {done - len(failures)} runs, {n_rows} rows appended, {len(failures)} failed"
          + (f" ({', '.join(failures)})" if failures else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
