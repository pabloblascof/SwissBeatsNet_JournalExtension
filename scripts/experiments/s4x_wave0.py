"""S4X wave 0 (L7, N60, CCI): configs, the job queue, a multi-seed head runner, and the read-out.

::

    python -m scripts.experiments.s4x_wave0 configs          # configs/s4x/*.yaml (derived; regenerate, do not edit)
    python -m scripts.experiments.s4x_wave0 queue            # scripts/jobs/queues/s4x_wave0.jsonl
    python -m scripts.experiments.s4x_wave0 heads --config configs/s4x/anchor_len7.yaml --outer-fold 0 \\
        --seeds 0,1,2 --device cuda:0 --marker logs/jobs/s4x_wave0/markers/heads_anchor_len7_f0.json
    python -m scripts.experiments.s4x_wave0 report [--md out.md]

What
----
* ``configs`` derives every wave-0 head config from ``configs/anchor_rebaseline.yaml``
  (the anchor head recipe and battery), changing only the feature cache
  (``model``), the registry labels (``objective``, ``task: S4X``,
  ``split_suffix``) and, for the ``*_demo`` variants, ``head.demographics``
  (D-028, with its attribution comment). The anchor's own features get a
  demographics variant too (``anchor_demo``), because every demographics arm
  needs a reference that differs from it only in the intervention. The CCI
  configs add a ``cci:`` block read by ``scripts/experiments/cci_head.py``.
* ``queue`` writes the one queue for wave 0. The two signal caches come first
  (``src.data.postproc``; CPU, done-marked by their ``.json``), then their
  anchor-encoder features, the N60 P1 build, the head fits (one job per
  config x fold, three seeds in parallel through ``heads``), the CCI jobs
  (one per feature cache x fold, both head types) and the N60 P1 scoring.
* ``heads`` runs ``src.run`` for several seeds of one config and fold as
  parallel subprocesses. It skips seeds that already have a ``run.json``. It
  writes ``--marker`` (``{"complete": true, ...}``) only if every seed
  finished, and it exits non-zero otherwise.
* ``report`` reads only ``results/registry.jsonl`` (plus the CCI runs'
  ``run.json`` for the chosen lambda). For each family it gives the mean
  over its (fold, seed) runs of each read-out metric. It gives the paired
  difference against the reference of the same head type, clustered by
  fold: the per-fold mean differences, their mean and a t-interval with
  ``n_folds - 1`` df, plus the N60 P1 comparison against the anchor's
  fold-0 rows (paired by seed; three pairs, t-interval with 2 df).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PY = ".venv/bin/python"
BASE = REPO / "configs" / "anchor_rebaseline.yaml"
CFG_DIR = REPO / "configs" / "s4x"
QUEUE = REPO / "scripts" / "jobs" / "queues" / "s4x_wave0.jsonl"
QNAME = "s4x_wave0"
MARKERS = f"logs/jobs/{QNAME}/markers"
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
DEMO_LINE = ("# uses demographics concat, standard practice shared with the 2025 winning entries "
             "(DECISIONS.md D-028)\n")

#: Head-fit families run through src.run: name -> (model, objective, split_suffix, demographics, what).
HEAD_FAMILIES = {
    "anchor_demo": ("anchor_good_disco", "mse_align", "demo", True,
                    "the anchor's features and head recipe + demographics (reference for the *_demo arms)"),
    "anchor_len7": ("anchor_good_disco_len7", "mse_align", "len7", False,
                    "L7: anchor encoder on length-normalised inputs (src.data.postproc.edge_window)"),
    "anchor_len7_demo": ("anchor_good_disco_len7", "mse_align", "len7_demo", True,
                         "L7 + demographics"),
    "anchor_n60": ("anchor_good_disco_n60", "mse_align", "n60", False,
                   "N60: anchor encoder on 60 Hz-notched inputs (src.data.postproc.notch60)"),
    "anchor_n60_demo": ("anchor_good_disco_n60", "mse_align", "n60_demo", True, "N60 + demographics"),
}
#: CCI families (scripts/experiments/cci_head.py).
CCI_FAMILIES = {
    "cci": ("anchor_good_disco", "mse_align_cci", "cci", False, "CCI on the anchor's features"),
    "cci_demo": ("anchor_good_disco", "mse_align_cci", "cci_demo", True, "CCI on the anchor's features + demographics"),
    "cci_len7": ("anchor_good_disco_len7", "mse_align_cci_len7", "cci_len7", False, "CCI on the L7 features"),
    "cci_len7_demo": ("anchor_good_disco_len7", "mse_align_cci_len7", "cci_len7_demo", True,
                      "CCI on the L7 features + demographics"),
}
#: lambda grid: R5's {0.1, 1, 10} plus 0 (NuRD only), with 10 replaced by 0.01 after a development fit on
#: fold 0's inner split (seed 0, inner fold 0; no reporting-fold row) showed lambda = 1 already halving the
#: inner-fold L2_P2_near_normal (0.313 -> 0.147). Selection permutations: continuous logits have few ties.
CCI_BLOCK = {"nurd": "code_duration", "nuisance": "source_format", "lambdas": [0.0, 0.01, 0.1, 1.0],
             "cell_batch": 32, "min_cell": 20, "long_seconds": 8.0, "select": "L2_P2_near_normal",
             "select_permutations": 200}
POSTPROC = {"len7": "anchor_good_disco_len7", "n60": "anchor_good_disco_n60"}


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #


def family_config(name: str) -> dict[str, Any]:
    cfg = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    table = {**HEAD_FAMILIES, **CCI_FAMILIES}
    model, objective, suffix, demo, _what = table[name]
    cfg["head"]["demographics"] = bool(demo)
    cfg.update({"run_name": name, "task": "S4X", "model": model, "objective": objective, "beta": 1.0,
                "split_suffix": suffix})
    if name in CCI_FAMILIES:
        cfg["cci"] = dict(CCI_BLOCK)
    return cfg


def write_configs() -> list[Path]:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (model, _obj, _suffix, demo, what) in {**HEAD_FAMILIES, **CCI_FAMILIES}.items():
        fitter = ("scripts/experiments/cci_head.py (NOT src.run, which would ignore the cci block)"
                  if name in CCI_FAMILIES else "src.run")
        hdr = (f"# S4X wave 0 ({name}): {what}.\n"
               f"# Generated from configs/anchor_rebaseline.yaml by scripts/experiments/s4x_wave0.py; "
               f"regenerate, do not edit.\n# Fitted by {fitter}; features data/cache/features/{model}.\n"
               + (DEMO_LINE if demo else ""))
        p = CFG_DIR / f"{name}.yaml"
        text = hdr + yaml.safe_dump(family_config(name), sort_keys=False)
        if p.exists() and p.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{p} exists with different content; a changed config changes its config_sha. "
                               "Delete it deliberately if the change is intended.")
        p.write_text(text, encoding="utf-8")
        out.append(p)
    return out


# --------------------------------------------------------------------------- #
# Queue
# --------------------------------------------------------------------------- #


def _job(job_id, cmd, *, gpu_mem_gb, cpus, done_marker, kind, hours, depends_on=(), tags=(),
         done_marker_json=None) -> dict[str, Any]:
    from scripts.jobs.make_jobs import job

    return job(job_id, cmd, gpu_mem_gb=gpu_mem_gb, cpus=cpus, done_marker=done_marker, queue=QNAME, kind=kind,
               hours=hours, depends_on=list(depends_on), tags=["S4X", "wave0", *tags],
               done_marker_json=done_marker_json)


def build_queue(folds: Sequence[int] = FOLDS, seeds: Sequence[int] = SEEDS) -> list[dict[str, Any]]:
    seeds_s = ",".join(str(s) for s in seeds)
    jobs: list[dict[str, Any]] = []
    for kind, fid in POSTPROC.items():
        jobs.append(_job(f"build_signals_{kind}", [PY, "-m", "src.data.postproc", "--kind", kind, "--jobs", "12"],
                         gpu_mem_gb=0, cpus=12, done_marker=f"data/cache/signals_250hz_{kind}.f32.json",
                         done_marker_json={"complete": True}, kind="signals", hours=0.0, tags=[kind]))
    for kind, fid in POSTPROC.items():
        jobs.append(_job(f"features_{kind}", [PY, "-m", "src.data.features", "--encoder-id", "anchor_good_disco",
                                              "--signals", f"data/cache/signals_250hz_{kind}.f32", "--out-dir",
                                              f"data/cache/features/{fid}", "--device", "cuda:0"],
                         gpu_mem_gb=8, cpus=8, done_marker=f"data/cache/features/{fid}/meta.json",
                         done_marker_json={"complete": True}, kind="features", hours=0.5,
                         depends_on=[f"build_signals_{kind}"], tags=[kind]))
    jobs.append(_job("p1_build_n60_f0", [PY, "-m", "scripts.experiments.p1_postproc", "build", "--kind", "n60",
                                         "--outer-fold", "0", "--device", "cuda:0", "--jobs", "24"],
                     gpu_mem_gb=8, cpus=24, done_marker="data/cache/features/anchor_good_disco_n60/p1/f0/meta.json",
                     done_marker_json={"complete": True}, kind="p1_build", hours=1.2, tags=["n60"]))

    def heads(name: str, k: int) -> dict[str, Any]:
        model = HEAD_FAMILIES[name][0]
        dep = [f"features_{kk}" for kk, fid in POSTPROC.items() if fid == model]
        jid = f"heads_{name}_f{k}"
        return _job(jid, [PY, "-m", "scripts.experiments.s4x_wave0", "heads", "--config", f"configs/s4x/{name}.yaml",
                          "--outer-fold", str(k), "--seeds", seeds_s, "--device", "cuda:0",
                          "--marker", f"{MARKERS}/{jid}.json"],
                    gpu_mem_gb=6, cpus=24, done_marker=f"{MARKERS}/{jid}.json", done_marker_json={"complete": True},
                    kind="obj_head", hours=0.25 * len(seeds), depends_on=dep, tags=[name])

    def cci(names: Sequence[str], k: int) -> dict[str, Any]:
        model = CCI_FAMILIES[names[0]][0]
        dep = [f"features_{kk}" for kk, fid in POSTPROC.items() if fid == model]
        jid = f"cci_{names[0]}_f{k}"
        cmd = [PY, "-m", "scripts.experiments.cci_head"]
        for n in names:
            cmd += ["--config", f"configs/s4x/{n}.yaml"]
        cmd += ["--outer-fold", str(k), "--seeds", seeds_s, "--device", "cuda:0", "--eval-workers", "3",
                "--done-marker", f"{MARKERS}/{jid}.json"]
        return _job(jid, cmd, gpu_mem_gb=16, cpus=24, done_marker=f"{MARKERS}/{jid}.json",
                    done_marker_json={"complete": True}, kind="cci", hours=0.35 * len(seeds) * len(names),
                    depends_on=dep, tags=list(names))

    # Priority order, fold-major so every arm's fold 0 lands first: the head-type-free arms (L7, N60,
    # CCI, CCI on L7), the N60 P1 scoring as soon as it can run, then the demographics variants.
    for k in folds:
        jobs.append(heads("anchor_len7", k))
        jobs.append(heads("anchor_n60", k))
        if k == folds[0]:
            for s in seeds:
                rid = f"anchor_n60_f{k}_s{s}"
                jobs.append(_job(f"p1_score_{rid}", [PY, "-m", "scripts.experiments.p1_postproc", "score",
                                                      "--kind", "n60", "--run-id", rid, "--device", "cuda:0"],
                                 gpu_mem_gb=4, cpus=8, done_marker=f"results/runs/{rid}/p1.json",
                                 done_marker_json={"registered": True}, kind="p1_score", hours=0.2,
                                 depends_on=[f"p1_build_n60_f{k}", f"heads_anchor_n60_f{k}"], tags=["n60"]))
        jobs.append(cci(("cci", "cci_demo"), k))
        jobs.append(cci(("cci_len7", "cci_len7_demo"), k))
        for name in ("anchor_demo", "anchor_len7_demo", "anchor_n60_demo"):
            jobs.append(heads(name, k))
    return jobs


def write_queue(path: Path = QUEUE) -> Path:
    jobs = build_queue()
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate job ids")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, sort_keys=True) + "\n")
    print(f"[s4x_wave0] {path}: {len(jobs)} jobs, ~{sum(j['gpu_hours_est'] for j in jobs):.1f} GPU-h (lane estimate)")
    return path


# --------------------------------------------------------------------------- #
# Multi-seed head runner
# --------------------------------------------------------------------------- #


def run_heads(config: str, k: int, seeds: Sequence[int], device: str, marker: Optional[str] = None,
              threads: Optional[int] = None) -> int:
    cfg = yaml.safe_load((REPO / config).read_text(encoding="utf-8"))
    results_root = REPO / cfg.get("results_root", "results/runs")
    log_dir = REPO / "logs" / "jobs" / QNAME / "runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    total = int(os.environ.get("OMP_NUM_THREADS", "8") or 8)
    per = max(1, int(threads) if threads else total // max(len(seeds), 1))
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = str(per)
    procs = []
    for s in seeds:
        run_id = f"{cfg['run_name']}_f{k}_s{s}"
        if (results_root / run_id / "run.json").is_file():
            print(f"[heads] {run_id}: run.json exists; skipped", flush=True)
            continue
        cmd = [sys.executable, "-m", "src.run", "--config", config, "--seed", str(s), "--outer-fold", str(k),
               "--device", device]
        fh = open(log_dir / f"{run_id}.log", "a", encoding="utf-8")
        fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        procs.append((run_id, subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT), fh))
        print(f"[heads] started {run_id} (threads {per})", flush=True)
    codes = {}
    for run_id, p, fh in procs:
        codes[run_id] = p.wait()
        fh.close()
        print(f"[heads] {run_id}: exit {codes[run_id]}", flush=True)
    ok = all(c == 0 for c in codes.values()) and all(
        (results_root / f"{cfg['run_name']}_f{k}_s{s}" / "run.json").is_file() for s in seeds)
    if ok and marker:
        mp = REPO / marker
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps({"complete": True, "config": config, "outer_fold": k, "seeds": list(seeds),
                                  "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n", encoding="utf-8")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# Read-out
# --------------------------------------------------------------------------- #

READOUT = [("outer_fold_all", "tpr_at_5"), ("outer_fold_all", "auroc"), ("P2_near_normal", "tpr_at_5"),
           ("L2_P2_near_normal", "tpr_at_5"), ("L2_P2n_near_normal", "tpr_at_5"), ("L2_hard", "tpr_at_5"),
           ("DA_outer_fold_all", "tpr_at_5"), ("DA_P2_near_normal", "tpr_at_5"), ("DA_P2n_near_normal", "tpr_at_5"),
           ("P5_worst_group", "tpr_at_5"), ("P4_probe_duration", "balanced_accuracy"),
           ("P4_probe_source", "balanced_accuracy")]
#: family -> (run_name prefix, reference family for the paired difference).
FAMILIES = {
    "anchor": ("anchor_rebaseline", None), "anchor_demo": ("anchor_demo", "anchor"),
    "anchor_len7": ("anchor_len7", "anchor"), "anchor_len7_demo": ("anchor_len7_demo", "anchor_demo"),
    "anchor_n60": ("anchor_n60", "anchor"), "anchor_n60_demo": ("anchor_n60_demo", "anchor_demo"),
    "cci": ("cci", "anchor"), "cci_demo": ("cci_demo", "anchor_demo"),
    "cci_len7": ("cci_len7", "anchor"), "cci_len7_demo": ("cci_len7_demo", "anchor_demo"),
}
P1_SETS = [("P1_powerline_60_s1", "delta_tpr_at_5"), ("P1_powerline_60_s2", "delta_tpr_at_5"),
           ("P1_powerline_60_s3", "delta_tpr_at_5"), ("P1_powerline_60_s1", "tpr_at_5"),
           ("P1_powerline_60_s2", "tpr_at_5"), ("P1_powerline_60_s3", "tpr_at_5"),
           ("P1_powerline_50_s3", "delta_tpr_at_5"), ("P1_worst", "tpr_at_5")]
_OFFSET = re.compile(r"offset=(-?[0-9.]+) logits")


def collect(rows: list[dict], run_name: str) -> dict[tuple, dict[tuple[int, int], dict]]:
    """``{(eval_set, metric): {(fold, seed): row}}`` for runs ``<run_name>_f<k>_s<s>``; the latest row wins."""
    pat = re.compile(rf"^{re.escape(run_name)}_f(\d+)_s(\d+)$")
    out: dict[tuple, dict[tuple[int, int], dict]] = defaultdict(dict)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        m = pat.match(r["run_id"])
        if m:
            out[(r["eval_set"], r["metric"])][(int(m.group(1)), int(m.group(2)))] = r
    return out


def clustered(a: dict[tuple[int, int], float], b: dict[tuple[int, int], float]) -> dict[str, Any]:
    """Paired ``a - b`` over shared (fold, seed) keys, clustered by fold; t-interval with n_folds - 1 df."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n_pairs": 0}
    by_fold: dict[int, list[float]] = defaultdict(list)
    for key in keys:
        by_fold[key[0]].append(a[key] - b[key])
    d = np.array([np.mean(v) for _f, v in sorted(by_fold.items())])
    out = {"n_pairs": len(keys), "n_clusters": len(d), "diff": float(d.mean())}
    if len(d) >= 2:
        half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        out.update(lo=float(d.mean() - half), hi=float(d.mean() + half))
    return out


def by_seed_paired(a: dict[int, float], b: dict[int, float]) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n_pairs": 0}
    d = np.array([a[s] - b[s] for s in keys])
    out = {"n_pairs": len(keys), "diff": float(d.mean())}
    if len(d) >= 2:
        half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        out.update(lo=float(d.mean() - half), hi=float(d.mean() + half))
    return out


def cci_lambdas(run_name: str) -> dict[tuple[int, int], float]:
    out = {}
    for p in (REPO / "results" / "runs").glob(f"{run_name}_f*_s*/run.json"):
        m = re.match(rf"^{re.escape(run_name)}_f(\d+)_s(\d+)$", p.parent.name)
        if not m:
            continue
        try:
            out[(int(m.group(1)), int(m.group(2)))] = float(json.loads(p.read_text())["cci"]["lambda"])
        except (KeyError, json.JSONDecodeError, TypeError):
            continue
    return out


def readout(registry: Optional[Path] = None) -> tuple[str, dict[str, Any]]:
    from src.eval.registry import read

    rows = list(read(registry))
    data = {fam: collect(rows, prefix) for fam, (prefix, _ref) in FAMILIES.items()}
    res: dict[str, Any] = {"families": {}, "p1": {}}
    lines = ["# S4X wave 0 read-out (registry rows only; generated by scripts/experiments/s4x_wave0.py)", "",
             "Means over each family's (fold, seed) runs. Paired difference against the reference of the same head "
             "type, clustered by fold (per-fold mean differences; t-interval, n_folds - 1 df).", ""]
    hdr = "| family | n | " + " | ".join(f"{e} {m}" for e, m in READOUT) + " | DA offset |"
    lines += [hdr, "|" + "---|" * (len(READOUT) + 3)]
    for fam, (_prefix, ref) in FAMILIES.items():
        d = data[fam]
        n = len(d.get(("outer_fold_all", "tpr_at_5"), {}))
        cells, fam_res = [], {"n_runs": n, "means": {}, "paired": {}, "reference": ref}
        for key in READOUT:
            vals = {kk: float(r["value"]) for kk, r in d.get(key, {}).items()}
            mean = float(np.mean(list(vals.values()))) if vals else float("nan")
            fam_res["means"][f"{key[0]}/{key[1]}"] = {"mean": mean, "n": len(vals)}
            cells.append(f"{mean:.3f} ({len(vals)})" if vals else "—")
            if ref:
                rv = {kk: float(r["value"]) for kk, r in data[ref].get(key, {}).items()}
                fam_res["paired"][f"{key[0]}/{key[1]}"] = clustered(vals, rv)
        offs = [float(m.group(1)) for r in d.get(("DA_outer_fold_all", "tpr_at_5"), {}).values()
                if (m := _OFFSET.search(r.get("notes", "") or ""))]
        fam_res["da_offset_mean"] = float(np.mean(offs)) if offs else None
        if fam.startswith("cci"):
            lam = cci_lambdas(FAMILIES[fam][0])
            fam_res["lambda_counts"] = {f"{v:g}": int(c) for v, c in
                                        zip(*np.unique(list(lam.values()), return_counts=True))} if lam else {}
        off_cell = f"{fam_res['da_offset_mean']:.3f}" if offs else "—"
        lines.append(f"| {fam} | {n} | " + " | ".join(cells) + f" | {off_cell} |")
        res["families"][fam] = fam_res
    lines += ["", "## Paired differences (family - reference), clustered by fold", ""]
    lines += ["| family - reference | " + " | ".join(f"{e} {m}" for e, m in READOUT) + " |",
              "|" + "---|" * (len(READOUT) + 1)]
    for fam, fr in res["families"].items():
        if not fr["reference"]:
            continue
        cells = []
        for key in READOUT:
            p = fr["paired"].get(f"{key[0]}/{key[1]}", {})
            if not p.get("n_pairs"):
                cells.append("—")
            elif "lo" in p:
                cells.append(f"{p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['n_pairs']}/{p['n_clusters']})")
            else:
                cells.append(f"{p['diff']:+.3f} ({p['n_pairs']}/{p['n_clusters']})")
        lines.append(f"| {fam} - {fr['reference']} | " + " | ".join(cells) + " |")
    for fam in ("cci", "cci_demo", "cci_len7", "cci_len7_demo"):
        lc = res["families"][fam].get("lambda_counts")
        if lc:
            lines.append(f"\n{fam}: chosen lambda counts {lc}")

    # N60 P1 against the anchor's fold-0 rows, paired by seed.
    lines += ["", "## N60 P1 (fold 0) vs the anchor, paired by seed (t-interval, 2 df)", "",
              "| eval_set / metric | anchor | anchor_n60 | diff [95%] | worst cell (anchor / n60) |",
              "|---|---|---|---|---|"]
    for key in P1_SETS:
        a = {kk[1]: float(r["value"]) for kk, r in data["anchor"].get(key, {}).items() if kk[0] == 0}
        b = {kk[1]: float(r["value"]) for kk, r in data["anchor_n60"].get(key, {}).items() if kk[0] == 0}
        p = by_seed_paired(b, a)
        worst = ""
        if key[0] == "P1_worst":
            wa = sorted({(r.get("notes") or "").split("worst corruption/tier=")[-1].split()[0]
                         for kk, r in data["anchor"].get(key, {}).items() if kk[0] == 0 and "worst" in (r.get("notes") or "")})
            wb = sorted({(r.get("notes") or "").split("worst corruption/tier=")[-1].split()[0]
                         for kk, r in data["anchor_n60"].get(key, {}).items() if kk[0] == 0 and "worst" in (r.get("notes") or "")})
            worst = f"{','.join(wa)} / {','.join(wb)}"
        res["p1"][f"{key[0]}/{key[1]}"] = {"anchor": float(np.mean(list(a.values()))) if a else None,
                                           "n60": float(np.mean(list(b.values()))) if b else None, **p}
        fmt = (f"{p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}]" if "lo" in p else
               (f"{p['diff']:+.3f}" if p.get("n_pairs") else "—"))
        lines.append(f"| {key[0]} / {key[1]} | {np.mean(list(a.values())) if a else float('nan'):.3f} ({len(a)}) | "
                     f"{np.mean(list(b.values())) if b else float('nan'):.3f} ({len(b)}) | {fmt} | {worst} |")
    return "\n".join(lines), res


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("What\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs")
    sub.add_parser("queue")
    h = sub.add_parser("heads")
    h.add_argument("--config", required=True)
    h.add_argument("--outer-fold", type=int, required=True)
    h.add_argument("--seeds", default="0,1,2")
    h.add_argument("--device", default="cuda:0")
    h.add_argument("--marker", default=None)
    h.add_argument("--threads", type=int, default=None, help="BLAS threads per src.run (default: OMP_NUM_THREADS / seeds)")
    r = sub.add_parser("report")
    r.add_argument("--md", type=Path, default=None)
    r.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "configs":
        for p in write_configs():
            print(p.relative_to(REPO))
        return 0
    if a.cmd == "queue":
        write_configs()
        write_queue()
        return 0
    if a.cmd == "heads":
        return run_heads(a.config, a.outer_fold, [int(s) for s in a.seeds.split(",") if s != ""], a.device,
                         a.marker, a.threads)
    text, res = readout()
    if a.md:
        a.md.write_text(text + "\n", encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
