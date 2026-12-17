"""S1.9 backfill: provenance-clean L2 frames, L2 P3/P5 and patient-cluster intervals for existing runs.

::

    python -m scripts.experiments.backfill_provenance --dry-run          # list what would run
    nice -n 10 python -m scripts.experiments.backfill_provenance --workers 12
    python -m scripts.experiments.backfill_provenance --only 'anchor_rebaseline_f*' --workers 4
    nice -n 10 python -m scripts.experiments.backfill_provenance --parts pcb_n --workers 12

The sets are :mod:`src.compass.provenance_frames`', by part
(:data:`src.compass.provenance_frames.PART_SETS`): ``code``
(``L2_P2n_code_near_normal``), ``P3`` (``L2_P3_*``), ``P5`` (``L2_P5_*``),
``pcb`` (``outer_fold_all_pcb``, ``L2_P2_near_normal_pcb``) and ``pcb_n``
(``L2_P2n_near_normal_pcb``, ``L2_P2n_code_near_normal_pcb``; added after
review). ``--parts`` restricts the parts (default: all).
Each comes from a run's saved ``preds_outer_fold_all.parquet``; ``patient_key``
and ``duration_s`` are taken from ``data/cache/metadata.parquet`` (and must
agree with the copies in the predictions frame when it has them).

By default the families of DECISIONS.md D-052 / task S1.9 are back-filled
(:data:`DEFAULT_ONLY`): the anchor re-baseline, the baselines, off-the-shelf
ST-MEM, the S4X stage-2 head runs of ``none`` / ``tcmae`` / ``sigreg`` /
``normpix`` (both head types), the own-encoder pilot head runs and wave 0
(L7, N60, CCI and the demographics reference). ``--only`` replaces the list.

The pattern is ``backfill_duration``'s. Nothing is written into a run
directory. The workers compute; only the parent appends, through
:func:`src.eval.report.register_scalar`. Every row copies the run's
``(model, objective, beta, split, seed, config_sha, provisional)`` from its
latest non-derived registry rows and carries ``notes`` ``task=S1.9
policy=<label policy> backfill=1`` (``part=pcb_n`` appended on that part's
rows); the policy comes from the run's ``config.yaml`` and is cross-checked
against its rows. Idempotent per part: a part is computed for a run only when
the run has no row of any of that part's eval sets; the check is repeated
when a worker picks the run up and again just before its rows are appended,
and a run's rows are appended in one burst, so an interrupted backfill leaves
whole (run, parts) units.

Cost: about 3 CPU-minutes per run at 1000x bootstrap, mostly the
patient-cluster bootstrap of the 73k-record ``outer_fold_all``.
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
from src.compass import provenance_frames as PF  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report  # noqa: E402

RUNS_ROOT = REPO_ROOT / "results" / "runs"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
IDENTITY = BD.IDENTITY
#: The S1.9 families (task text; DECISIONS.md D-052), as fnmatch patterns on run_id.
DEFAULT_ONLY = (
    "anchor_rebaseline_f*_s*",
    "baseline_*_f*_s*",
    "stmem_offshelf*_f*_s*",
    *(f"s4x_{head}_{arm}_per_lead_b0_f*_s*_f*_s*" for head in ("anchorhead", "demo")
      for arm in ("none", "tcmae", "sigreg", "normpix")),
    "own_inner3_*_f*_s*", "own_outer_*_f*_s*",
    "anchor_demo_f*_s*", "anchor_len7_f*_s*", "anchor_len7_demo_f*_s*", "anchor_n60_f*_s*",
    "anchor_n60_demo_f*_s*", "cci_f*_s*", "cci_demo_f*_s*", "cci_len7_f*_s*", "cci_len7_demo_f*_s*",
)
_S19 = re.compile(rf"(?<!\w)task={re.escape(PF.TASK)}(?![\w.])")


def is_s19_row(row: dict[str, Any]) -> bool:
    return bool(_S19.search(row.get("notes") or "")) or PF.is_provenance_set(str(row.get("eval_set", "")))


#: Part of each S1.9 eval set (:data:`src.compass.provenance_frames.PART_SETS`).
SET_PART = {es: part for part, sets in PF.PART_SETS.items() for es in sets}
#: Notes suffix per part: parts added after the first backfill name themselves.
PART_NOTE = {"pcb_n": "part=pcb_n"}


def registry_index(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """``run_id -> {"combos": {identity: latest timestamp}, "policies": set, "s19": n, "s19_sets": set}``.

    Derived rows (S1.8 duration sets, S1.9 sets) never provide the identity.
    """
    idx: dict[str, dict[str, Any]] = {}
    for row in R.read(path):
        e = idx.setdefault(row["run_id"], {"combos": {}, "policies": set(), "s19": 0, "s19_sets": set()})
        if is_s19_row(row):
            e["s19"] += 1
            e["s19_sets"].add(str(row.get("eval_set", "")))
            continue
        if BD.is_s18_row(row):
            continue
        key = tuple(row.get(k) for k in IDENTITY)
        e["combos"][key] = max(e["combos"].get(key, ""), row["timestamp"])
        m = BD._POLICY.search(row.get("notes") or "")
        if m:
            e["policies"].add(m.group(1))
    return idx


def n_s19_rows(path: Optional[Path], run_id: str, parts: Optional[Sequence[str]] = None) -> int:
    """S1.9 rows of ``run_id`` (only those of ``parts``' eval sets when given); only lines naming the run
    are parsed (the registry is ~10^5 lines)."""
    target = path or R.REGISTRY_PATH
    if not target.exists():
        return 0
    sets = None if parts is None else {es for p in parts for es in PF.PART_SETS[p]}
    needle = json.dumps(run_id)
    n = 0
    with open(target, encoding="utf-8") as fh:
        for line in fh:
            if needle in line:
                row = json.loads(line)
                if row.get("run_id") == run_id and is_s19_row(row) and (sets is None or row.get("eval_set") in sets):
                    n += 1
    return n


def plan(runs: Sequence[Path], idx: dict[str, dict[str, Any]],
         parts: Sequence[str] = PF.PARTS) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Jobs for runs missing a part of ``parts`` (each job lists the missing parts), plus ``(run_id, reason)``
    for every run left out. A part is missing when the run has no row of any of its eval sets."""
    unknown = set(parts) - set(PF.PARTS)
    if unknown:
        raise ValueError(f"unknown parts {sorted(unknown)}; known: {PF.PARTS}")
    jobs, skipped = [], []
    for d in runs:
        e = idx.get(d.name)
        if e is None or not e["combos"]:
            skipped.append((d.name, "no registry rows to copy the identity from"))
            continue
        have = e.get("s19_sets", set())
        todo = [p for p in parts if not (set(PF.PART_SETS[p]) & have)]
        if not todo:
            skipped.append((d.name, f"already has {e['s19']} S1.9 rows covering parts {', '.join(parts)}"))
            continue
        combo = max(e["combos"], key=e["combos"].get)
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
        try:
            k = BD.run_fold(d, identity)
        except ValueError as exc:
            skipped.append((d.name, str(exc)))
            continue
        jobs.append(dict(run_id=d.name, run_dir=str(d), k=k, seed=int(identity["seed"]),
                         identity=identity, policy=str(policy), note=note, parts=todo))
    return jobs, skipped


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

_META: Optional[pd.DataFrame] = None
_EVAL: dict[str, int] = {}
_REGISTRY: Optional[Path] = None
#: Taken from the metadata (a copy in the predictions frame must agree). ``outer_fold`` is filled from
#: the metadata only when the frame lacks it: inner-protocol runs (``own_inner3_*``, split
#: ``outer_fold_0_inner3``) label their inner-fold records with the protocol's outer fold.
META_COLUMNS = ("record", "patient_key", "duration_s")
_META_READ = (*META_COLUMNS, "outer_fold")


def _init(metadata_path: str, eval_kw: dict[str, int], registry_path: Optional[str] = None) -> None:
    global _META, _EVAL, _REGISTRY
    _META = pd.read_parquet(metadata_path, columns=list(_META_READ))
    _EVAL = dict(eval_kw)
    _REGISTRY = Path(registry_path) if registry_path else None


def with_metadata(fold: pd.DataFrame, meta: pd.DataFrame, what: str) -> pd.DataFrame:
    """``fold`` with ``patient_key`` and ``duration_s`` from the metadata (and ``outer_fold`` if it lacks one).

    A copy already in ``fold`` must agree with the metadata's, record by record.
    """
    m = fold[["record"]].merge(meta, on="record", how="left", validate="one_to_one")
    cols = META_COLUMNS[1:] + (() if "outer_fold" in fold.columns else ("outer_fold",))
    for c in cols:
        if m[c].isna().any():
            raise ValueError(f"{what}: {int(m[c].isna().sum())} record(s) without {c} in the metadata")
    out = fold.copy()
    for c in cols:
        if c in out.columns:
            a, b = out[c].reset_index(drop=True), m[c].reset_index(drop=True)
            same = (a.astype(str) == b.astype(str)) if c == "patient_key" else (a.astype(float) == b.astype(float))
            if not same.all():
                raise ValueError(f"{what}: {int((~same).sum())} record(s) whose {c} disagrees with the metadata")
        out[c] = m[c].to_numpy()
    return out


def compute(job: dict[str, Any]) -> dict[str, Any]:
    """One run's S1.9 scalars (the registry is only read, to skip a run finished meanwhile)."""
    t0 = time.time()
    buf = io.StringIO()
    res: dict[str, Any] = {"run_id": job["run_id"], "results": {}, "error": None, "skipped": False}
    try:
        if n_s19_rows(_REGISTRY, job["run_id"], job["parts"]):
            res.update(skipped=True, log="", seconds=time.time() - t0)
            return res
        assert _META is not None
        with contextlib.redirect_stdout(buf):
            d, k = Path(job["run_dir"]), int(job["k"])
            fold = with_metadata(pd.read_parquet(d / "preds_outer_fold_all.parquet"), _META, d.name)
            folds = set(pd.unique(fold["outer_fold"]).tolist())
            if folds != {k}:
                raise ValueError(f"{d.name}: preds_outer_fold_all holds folds {sorted(folds)}, expected {{{k}}}")
            res["results"] = PF.provenance_sets(fold, parts=tuple(job["parts"]), seed=int(job["seed"]), n_jobs=1,
                                                **_EVAL)
    except Exception:  # noqa: BLE001 -- reported by the parent; the run is left for a re-run
        res["error"] = traceback.format_exc()
    res["log"] = buf.getvalue()
    res["seconds"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------


def register(job: dict[str, Any], results: dict[str, Any], *, registry_path: Optional[Path],
             git: str) -> list[dict[str, Any]]:
    """Append one run's S1.9 rows (scalars only) through ``src.eval.report.register_scalar``."""
    ident = job["identity"]
    common = dict(model=str(ident["model"]), objective=str(ident["objective"]), beta=ident["beta"],
                  split=str(ident["split"]), seed=int(ident["seed"]), config_sha=str(ident["config_sha"]),
                  provisional=bool(ident["provisional"]))
    base_notes = f"task={PF.TASK} policy={job['policy']} backfill=1"
    parts = set(job.get("parts", PF.PARTS))
    written = []
    for eval_set, scalars in results.items():
        if not PF.is_provenance_set(eval_set):
            raise ValueError(f"unexpected eval_set {eval_set!r}")
        part = SET_PART[eval_set]
        if part not in parts:
            raise ValueError(f"eval_set {eval_set!r} belongs to part {part!r}, not computed for {job['run_id']}")
        notes = " ".join(x for x in (base_notes, PART_NOTE.get(part)) if x)
        for sc in scalars:
            if not isinstance(sc, report.ScalarResult):
                raise TypeError("S1.9 results must be ScalarResult")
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
    ap.add_argument("--only", nargs="*", default=None, help="fnmatch patterns on run_id (default: the S1.9 families)")
    ap.add_argument("--parts", default=",".join(PF.PARTS),
                    help=f"comma-separated parts to compute where missing (default: all of {', '.join(PF.PARTS)})")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="at most this many runs (after ordering)")
    ap.add_argument("--n-bootstrap", type=int, default=M.N_BOOTSTRAP)
    ap.add_argument("--ci-permutations", type=int, default=16)
    ap.add_argument("--point-permutations", type=int, default=10**3,
                    help="interior-proxy count (L2 frames), as src/run.py uses")
    ap.add_argument("--official-point-permutations", type=int, default=10**4,
                    help="outer_fold_all_pcb's point count, as src/run.py scores outer_fold_all")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    registry_path = Path(a.registry) if a.registry else None
    eval_kw = dict(n_bootstrap=int(a.n_bootstrap), ci_permutations=int(a.ci_permutations),
                   point_permutations=int(a.point_permutations),
                   official_point_permutations=int(a.official_point_permutations))
    only = tuple(a.only) if a.only is not None else DEFAULT_ONLY
    runs = BD.discover(Path(a.runs_root), only)
    idx = registry_index(registry_path)
    parts = tuple(x for x in a.parts.split(",") if x)
    jobs, skipped = plan(runs, idx, parts)
    if a.limit is not None:
        jobs = jobs[: a.limit]
    print(f"[s1.9] {len(runs)} run directories; {len(jobs)} to compute; {len(skipped)} skipped", flush=True)
    for run_id, why in skipped:
        print(f"[s1.9]   skip {run_id}: {why}", flush=True)
    for j in jobs:
        if j["note"]:
            print(f"[s1.9]   {j['run_id']}: {j['note']}", flush=True)
    if a.dry_run or not jobs:
        for j in jobs:
            print(f"[s1.9]   would compute {j['run_id']} (fold {j['k']}, seed {j['seed']}, policy {j['policy']}, "
                  f"split {j['identity']['split']}; parts {','.join(j['parts'])})")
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
                print(f"[s1.9] {done}/{len(jobs)} {res['run_id']}: registered by another process; skipped", flush=True)
                continue
            for line in res["log"].splitlines():
                print(f"[s1.9]   {res['run_id']}: {line}", flush=True)
            if res["error"]:
                failures.append(res["run_id"])
                print(f"[s1.9] FAILED {res['run_id']} after {res['seconds']:.0f}s:\n{res['error']}", flush=True)
                continue
            already = n_s19_rows(registry_path, res["run_id"], job["parts"])
            if already:
                print(f"[s1.9] {res['run_id']}: {already} S1.9 rows appeared meanwhile; not appended", flush=True)
                continue
            written = register(job, res["results"], registry_path=registry_path, git=git)
            n_rows += len(written)
            elapsed = time.time() - t0
            eta = elapsed / done * (len(jobs) - done)
            print(f"[s1.9] {done}/{len(jobs)} {res['run_id']}: {len(written)} rows, {res['seconds']:.0f}s; "
                  f"elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
    print(f"[s1.9] done: {done - len(failures)} runs, {n_rows} rows appended, {len(failures)} failed"
          + (f" ({', '.join(failures)})" if failures else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
