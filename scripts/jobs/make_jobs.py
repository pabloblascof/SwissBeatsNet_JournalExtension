"""Generate the JSONL job queues this branch's sweeps need, plus a cost summary.

Why a generator: the sweeps are Cartesian products (objective x beta x seed,
fold x seed x policy, ...) whose job ids, done markers and dependency edges
must agree with what the producing modules write. Writing them by hand once
is error-prone; regenerating them from one place keeps
``scripts/jobs/queues/*.jsonl`` (tracked, small) consistent and lets the
GPU-hour bill be read off before anything is launched (project rule 11:
ask above 8 GPU-hours for anything not in PLAN.md).

Queues written to ``--queues-dir`` (default ``scripts/jobs/queues``)::

    rebaseline      S0.1 restatement: src.run on configs/anchor_rebaseline.yaml,
                    folds 0..4 x seeds 0..2
    baselines       S3: src.baselines.run_baseline on configs/baselines/<name>.yaml
                    (one job per YAML present; a missing directory is an error
                    unless --baselines names them)
    sensitivity     S6.2 label-policy sweep: derived configs under
                    configs/sensitivity/anchor_rebaseline_policy_<policy>.yaml
    p1              S1.2: p1_runner build per fold, then a score job per
                    rebaseline run (depends on the build job and on the
                    rebaseline job, which is included in this queue so the
                    dependency resolves; it is skipped if its marker exists)
    representation  S2.3: src.compass.representation per fold, seed 0
    objectives      S4.1: pretrain (objective x beta x seed, fold 0) -> feature
                    cache (depends on pretrain) -> head fits (depend on features;
                    per-encoder head configs under configs/objectives_heads/)

Run ids follow the producers: ``src/run.py`` and ``src/baselines/run_baseline.py``
(``<run_name>_f<k>_s<seed>``), ``src/compass/representation.py``
(``repr_<encoder_id>_f<k>_s<seed>``) and ``src/objectives/pretrain.py``
(``<name>_<mode>_b<beta:g>_f<fold>_s<seed>``; replicated here as
:func:`pretrain_run_id` because that module imports torch;
``tests/test_run_jobs.py`` asserts equality when torch is importable).

Done markers are what the producers actually write -- the ``*_MARKER``
templates at the top; ``tests/test_run_jobs.py`` checks them and parses every
generated command with the target module's argparser so CLI drift is caught.
Two markers carry a JSON predicate (``done_marker_json: {"complete": true}``)
because ``src.data.features`` and ``p1_runner build`` rewrite ``meta.json``
after a partial run with ``complete: false``; the driver then re-runs the job
(both resume from their bitmaps) instead of letting the dependents read
incomplete caches. Pretrain jobs carry ``clean_on_retry: [results/runs/<id>]``
because ``src.objectives.pretrain`` refuses a non-empty run directory, so a
retry after a crash must start from an empty one; the driver removes it only
when ``encoder.pt`` is absent.

Commands start with ``--python``, by default the repo-relative
``.venv/bin/python`` when it exists (``run_jobs`` runs with cwd = repo root and
resolves it), else the interpreter generating the queue -- never a bare
``python`` that the driver's PATH could resolve to another environment.

CLI::

    python -m scripts.jobs.make_jobs                       # all queues, defaults
    python -m scripts.jobs.make_jobs --only objectives --beta-grid 0.1,0.25,0.5,1.0
    python -m scripts.jobs.make_jobs --queues-dir /tmp/q --configs-root /tmp/cfg
    python -m scripts.jobs.make_jobs --gpu-hours-per-job pretrain=3,obj_head=0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUEUES_DIR = REPO_ROOT / "scripts" / "jobs" / "queues"

FOLDS = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)
POLICIES = ("majority_tie_positive", "majority_tie_negative", "drop_conflicting", "exam_level")
OBJECTIVES = ("none", "none_joint", "mse_align", "cosine_align", "contrastive_align", "barlow_leads",
              "projector_align", "cross_lead_predictive")
ALIGNMENT_OBJECTIVES = ("mse_align", "cosine_align", "contrastive_align", "barlow_leads", "projector_align")
#: Objectives whose beta is fixed at 0 whatever the grid says.
FIXED_BETA0 = ("none", "none_joint", "cross_lead_predictive")
ANCHOR_ENCODER_ID = "anchor_good_disco"
#: Interpreter written into every command: the project venv when present.
DEFAULT_PYTHON = ".venv/bin/python" if (REPO_ROOT / ".venv" / "bin" / "python").exists() else sys.executable

#: Done markers, as the producers write them (see module docstring).
#: ``run_baseline.py``: results_root/<run_name>_f<k>_s<s>/run.json with run_name
#: ``baseline_<name>`` in every configs/baselines/<name>.yaml.
BASELINE_MARKER = "{results_root}/baseline_{name}_f{fold}_s{seed}/run.json"
#: ``p1_runner.p1_dir(FEATURES_ROOT, encoder_id, k) / "meta.json"`` (summary with ``complete``).
P1_BUILD_MARKER = "data/cache/features/{encoder_id}/p1/f{fold}/meta.json"
#: ``p1_runner.score_p1``: ``<run_dir>/p1.json``.
P1_SCORE_MARKER = "{results_root}/{run_id}/p1.json"
#: ``representation.py``: ``results/runs/repr_<encoder_id>_f<k>_s<s>/run.json``.
REPRESENTATION_MARKER = "{results_root}/repr_{encoder_id}_f{fold}_s{seed}/run.json"
#: ``src.data.features``: ``data/cache/features/<encoder_id>/meta.json`` with ``complete``.
FEATURES_MARKER = "data/cache/features/{encoder_id}/meta.json"
#: Predicate for markers that are rewritten after partial runs.
COMPLETE_JSON = {"complete": True}

#: Smoke-estimate GPU-hours per job kind; ``pretrain`` is per 10 epochs and is
#: scaled by the config's epoch count. Override with --gpu-hours-per-job.
DEFAULT_GPU_HOURS = {
    "rebaseline": 0.25, "baseline": 0.1, "p1_build": 0.5, "p1_score": 0.1, "representation": 0.1,
    "pretrain": 2.5, "pretrain_cross_lead": 5.0, "features": 0.4, "obj_head": 0.25, "sensitivity": 0.25,
}
QUEUE_NAMES = ("rebaseline", "baselines", "sensitivity", "p1", "representation", "objectives", "s42")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fmt_beta(beta: float) -> str:
    """``0.25 -> '0.25'``, ``1.0 -> '1'``, ``0 -> '0'`` -- pretrain.py's ``{beta:g}``."""
    return f"{float(beta):g}"


def pretrain_run_id(name: str, mode: str, beta: float, fold: int, seed: int) -> str:
    """``PretrainConfig.default_run_id()`` replicated without importing torch."""
    return f"{name}_{mode}_b{fmt_beta(beta)}_f{fold}_s{seed}"


def head_run_id(run_name: str, fold: int, seed: int) -> str:
    """``src/run.py``'s ``run_id = f"{run_name}_f{k}_s{seed}"``."""
    return f"{run_name}_f{fold}_s{seed}"


def job(job_id: str, cmd: list[str], *, gpu_mem_gb: float, cpus: int, done_marker: str, queue: str,
        kind: str, hours: float, depends_on: Optional[list[str]] = None, tags: Optional[list[str]] = None,
        logs_dir: str = "logs/jobs", done_marker_json: Optional[dict[str, Any]] = None,
        clean_on_retry: Optional[list[str]] = None) -> dict[str, Any]:
    d = {
        "job_id": job_id, "cmd": cmd, "gpu_mem_gb": float(gpu_mem_gb), "cpus": int(cpus),
        "done_marker": done_marker, "log": f"{logs_dir}/{queue}/{job_id}.log",
        "depends_on": list(depends_on or []), "tags": sorted(set([kind, *(tags or [])])),
        "kind": kind, "gpu_hours_est": round(float(hours), 4),
    }
    if done_marker_json:
        d["done_marker_json"] = dict(done_marker_json)
    if clean_on_retry:
        d["clean_on_retry"] = list(clean_on_retry)
    return d


def parse_grid(text: str) -> list[float]:
    vals = [float(t) for t in text.replace(" ", "").split(",") if t != ""]
    if not vals:
        raise argparse.ArgumentTypeError("empty grid")
    return vals


def parse_ints(text: str) -> list[int]:
    return [int(t) for t in text.replace(" ", "").split(",") if t != ""]


def parse_hours(text: str, base: dict[str, float]) -> dict[str, float]:
    """``kind=h,kind=h`` overrides on top of ``base``; unknown kinds are an error."""
    out = dict(base)
    for tok in text.replace(" ", "").split(","):
        if not tok:
            continue
        if "=" not in tok:
            raise argparse.ArgumentTypeError(f"--gpu-hours-per-job entry {tok!r} is not kind=hours")
        k, v = tok.split("=", 1)
        if k not in out:
            raise argparse.ArgumentTypeError(f"unknown job kind {k!r}; one of {sorted(out)}")
        out[k] = float(v)
    return out


def derive_yaml(text: str, overrides: dict[str, Any], header: str) -> str:
    """Rewrite top-level ``key: value`` lines of a YAML document, keeping its
    comments; keys absent from the text are appended. The result is checked
    with ``yaml.safe_load``."""
    lines = text.splitlines()
    remaining = dict(overrides)
    out: list[str] = []
    for line in lines:
        stripped = line.split("#", 1)[0]
        key = stripped.split(":", 1)[0] if ":" in stripped and not line.startswith((" ", "\t")) else None
        if key is not None and key.strip() in remaining:
            k = key.strip()
            out.append(f"{k}: {_yaml_scalar(remaining.pop(k))}")
        else:
            out.append(line)
    for k, v in remaining.items():
        out.append(f"{k}: {_yaml_scalar(v)}")
    result = header.rstrip("\n") + "\n" + "\n".join(out) + "\n"
    parsed = yaml.safe_load(result)
    for k, v in overrides.items():
        if parsed.get(k) != v:
            raise ValueError(f"derived YAML did not take override {k}={v!r} (got {parsed.get(k)!r})")
    return result


def _yaml_scalar(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    try:
        return s if yaml.safe_load(s) == v else json.dumps(s)
    except yaml.YAMLError:
        return json.dumps(s)


# ---------------------------------------------------------------------------
# Queue builders
# ---------------------------------------------------------------------------


class Ctx:
    """Generation settings shared by the builders."""

    def __init__(self, *, python: str, configs_root: Path, results_root: str, logs_dir: str,
                 folds: list[int], seeds: list[int], head_seeds: list[int], beta_grid: list[float],
                 hours: dict[str, float], device: str = "cuda:0", baselines: Optional[list[str]] = None) -> None:
        self.python = python
        self.configs_root = configs_root
        self.results_root = results_root.rstrip("/")
        self.logs_dir = logs_dir.rstrip("/")
        self.folds = folds
        self.seeds = seeds
        self.head_seeds = head_seeds
        self.beta_grid = beta_grid
        self.hours = hours
        self.device = device
        self.baselines = baselines

    def cfg_rel(self, *parts: str) -> str:
        """Config path as the command sees it: relative to the repo root when the
        configs root lives under it, absolute otherwise (tests)."""
        p = self.configs_root.joinpath(*parts)
        try:
            return str(p.resolve().relative_to(REPO_ROOT))
        except ValueError:
            return str(p)


def rebaseline_jobs(ctx: Ctx, *, config: str = "configs/anchor_rebaseline.yaml", run_name: str = "anchor_rebaseline",
                    queue: str = "rebaseline", kind: str = "rebaseline", task_tag: str = "S0.1") -> list[dict]:
    jobs = []
    for k in ctx.folds:
        for s in ctx.seeds:
            rid = head_run_id(run_name, k, s)
            jobs.append(job(
                rid, [ctx.python, "-m", "src.run", "--config", config, "--seed", str(s),
                      "--outer-fold", str(k), "--device", ctx.device],
                gpu_mem_gb=4, cpus=8, done_marker=f"{ctx.results_root}/{rid}/run.json", queue=queue,
                kind=kind, hours=ctx.hours[kind], tags=[task_tag], logs_dir=ctx.logs_dir))
    return jobs


#: configs/baselines/ entries with their own driver, never queued through run_baseline:
#: the 1D ResNet (S3.4) and Jidling reference (S3.10) trainers, and the S3.5
#: off-the-shelf ST-MEM comparators, which run the anchor head recipe via src.run.
OWN_DRIVER = frozenset({"resnet1d", "jidling_ref"})
OWN_DRIVER_PREFIXES = ("stmem_offshelf",)


def own_driver(stem: str) -> bool:
    return stem in OWN_DRIVER or stem.startswith(OWN_DRIVER_PREFIXES)


def baseline_names(ctx: Ctx) -> list[str]:
    """``--baselines`` when given, else the YAML stems of ``configs/baselines/``;
    an absent or empty directory is an error so no queue can name a config
    that is not on disk."""
    if ctx.baselines:
        return list(ctx.baselines)
    d = ctx.configs_root / "baselines"
    # resnet1d (src.baselines.train_cnn, cnn.jsonl) and jidling_ref (S3.10,
    # src.baselines.train_jidling, jidling.jsonl) are trained by their own modules,
    # not by src.baselines.run_baseline, so they are not part of this queue.
    found = sorted(p.stem for p in d.glob("*.yaml") if not own_driver(p.stem)) if d.is_dir() else []
    if not found:
        raise FileNotFoundError(f"no baseline configs under {d}; pass --baselines or add configs/baselines/*.yaml")
    return found


def baselines_jobs(ctx: Ctx) -> list[dict]:
    jobs = []
    for name in baseline_names(ctx):
        cfg = ctx.cfg_rel("baselines", f"{name}.yaml")
        for k in ctx.folds:
            for s in ctx.seeds:
                rid = f"baseline_{name}_f{k}_s{s}"
                jobs.append(job(
                    rid, [ctx.python, "-m", "src.baselines.run_baseline", "--config", cfg, "--seed", str(s),
                          "--outer-fold", str(k), "--device", ctx.device],
                    gpu_mem_gb=1, cpus=8,
                    done_marker=BASELINE_MARKER.format(results_root=ctx.results_root, name=name, fold=k, seed=s),
                    queue="baselines", kind="baseline", hours=ctx.hours["baseline"], tags=["S3", name],
                    logs_dir=ctx.logs_dir))
    return jobs


def sensitivity_jobs(ctx: Ctx, *, base_config: Optional[Path] = None) -> list[dict]:
    """Writes configs/sensitivity/anchor_rebaseline_policy_<policy>.yaml, then one
    src.run job per policy x fold x seed."""
    base = base_config or (ctx.configs_root / "anchor_rebaseline.yaml")
    text = base.read_text(encoding="utf-8")
    out_dir = ctx.configs_root / "sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for policy in POLICIES:
        run_name = f"anchor_rebaseline_policy_{policy}"
        header = (f"# S6.2 label-policy sensitivity: {base.name} with label_policy {policy}.\n"
                  f"# Generated by scripts/jobs/make_jobs.py -- edit the base config, not this file.\n")
        derived = derive_yaml(text, {"run_name": run_name, "label_policy": policy, "task": "S6.2",
                                     "split_suffix": f"policy_{policy}"}, header)
        (out_dir / f"{run_name}.yaml").write_text(derived, encoding="utf-8")
        cfg = ctx.cfg_rel("sensitivity", f"{run_name}.yaml")
        jobs += rebaseline_jobs(ctx, config=cfg, run_name=run_name, queue="sensitivity", kind="sensitivity",
                                task_tag="S6.2")
        for j in jobs[-len(ctx.folds) * len(ctx.seeds):]:
            j["tags"] = sorted(set(j["tags"] + [policy]))
    return jobs


def p1_jobs(ctx: Ctx, *, encoder_id: str = ANCHOR_ENCODER_ID) -> list[dict]:
    """Build per fold; a score job per rebaseline run depending on both. The
    rebaseline jobs are included (same ids, same markers) so the queue is
    self-contained; they are skipped when already done."""
    reb = rebaseline_jobs(ctx, queue="p1")
    jobs = list(reb)
    for k in ctx.folds:
        bid = f"p1_build_{encoder_id}_f{k}"
        jobs.append(job(
            bid, [ctx.python, "-m", "src.compass.p1_runner", "build", "--encoder-id", encoder_id,
                  "--outer-fold", str(k), "--device", ctx.device],
            gpu_mem_gb=8, cpus=32, done_marker=P1_BUILD_MARKER.format(encoder_id=encoder_id, fold=k),
            done_marker_json=COMPLETE_JSON, queue="p1", kind="p1_build", hours=ctx.hours["p1_build"],
            tags=["S1.2"], logs_dir=ctx.logs_dir))
        for s in ctx.seeds:
            rid = head_run_id("anchor_rebaseline", k, s)
            # ``score`` reads encoder id and fold from the run's config.yaml/run.json.
            jobs.append(job(
                f"p1_score_{rid}", [ctx.python, "-m", "src.compass.p1_runner", "score", "--run-id", rid,
                                    "--device", ctx.device],
                gpu_mem_gb=8, cpus=8,
                done_marker=P1_SCORE_MARKER.format(results_root=ctx.results_root, run_id=rid),
                queue="p1", kind="p1_score", hours=ctx.hours["p1_score"], depends_on=[bid, rid],
                tags=["S1.2"], logs_dir=ctx.logs_dir))
    return jobs


def representation_jobs(ctx: Ctx, *, encoder_id: str = ANCHOR_ENCODER_ID, seed: int = 0) -> list[dict]:
    jobs = []
    for k in ctx.folds:
        rid = f"repr_{encoder_id}_f{k}_s{seed}"
        jobs.append(job(
            rid, [ctx.python, "-m", "src.compass.representation", "--encoder-id", encoder_id,
                  "--outer-fold", str(k), "--seed", str(seed), "--device", ctx.device],
            gpu_mem_gb=8, cpus=8,
            done_marker=REPRESENTATION_MARKER.format(results_root=ctx.results_root, encoder_id=encoder_id,
                                                     fold=k, seed=seed),
            queue="representation", kind="representation", hours=ctx.hours["representation"],
            tags=["S2.3"], logs_dir=ctx.logs_dir))
    return jobs


def objective_betas(ctx: Ctx, objective: str) -> list[float]:
    if objective in FIXED_BETA0:
        return [0.0]
    return list(ctx.beta_grid)


def objectives_jobs(ctx: Ctx, *, fold: int = 0, base_head_config: Optional[Path] = None) -> list[dict]:
    """pretrain -> features -> heads for every objective x beta x seed at ``fold``."""
    obj_dir = ctx.configs_root / "objectives"
    head_dir = ctx.configs_root / "objectives_heads"
    head_dir.mkdir(parents=True, exist_ok=True)
    base = base_head_config or (ctx.configs_root / "anchor_rebaseline.yaml")
    head_text = base.read_text(encoding="utf-8")
    jobs = []
    for obj in OBJECTIVES:
        cfg_path = obj_dir / f"{obj}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        mode = cfg.get("encoder_mode", "per_lead")
        epochs = float(cfg.get("epochs", 10))
        name = cfg.get("name", obj)
        pre_kind = "pretrain_cross_lead" if obj == "cross_lead_predictive" else "pretrain"
        pre_hours = ctx.hours[pre_kind] * epochs / 10.0
        cfg_rel = ctx.cfg_rel("objectives", f"{obj}.yaml")
        for beta in objective_betas(ctx, obj):
            for s in ctx.seeds:
                rid = pretrain_run_id(name, mode, beta, fold, s)
                pre_id = f"pretrain_{rid}"
                jobs.append(job(
                    pre_id, [ctx.python, "-m", "src.objectives.pretrain", "--config", cfg_rel, "--beta", fmt_beta(beta),
                             "--seed", str(s), "--outer-fold", str(fold), "--device", ctx.device],
                    gpu_mem_gb=32 if obj == "cross_lead_predictive" else 16, cpus=6,
                    done_marker=f"{ctx.results_root}/{rid}/encoder.pt", queue="objectives", kind=pre_kind,
                    hours=pre_hours, tags=["S4.1", "pretrain", obj], logs_dir=ctx.logs_dir,
                    clean_on_retry=[f"{ctx.results_root}/{rid}"]))
                feat_id = f"features_{rid}"
                jobs.append(job(
                    feat_id, [ctx.python, "-m", "src.data.features", "--encoder-id", rid, "--encoder-ckpt",
                              f"{ctx.results_root}/{rid}/encoder.pt", "--signals", "data/cache/signals_250hz.f32",
                              "--device", ctx.device],
                    gpu_mem_gb=8, cpus=8, done_marker=FEATURES_MARKER.format(encoder_id=rid),
                    done_marker_json=COMPLETE_JSON, queue="objectives",
                    kind="features", hours=ctx.hours["features"], depends_on=[pre_id],
                    tags=["S4.1", obj], logs_dir=ctx.logs_dir))
                run_name = f"obj_{obj}_b{fmt_beta(beta)}_s{s}"
                header = (f"# S4.1 head fit on the features of pretraining run {rid}.\n"
                          f"# Derived from {base.name} by scripts/jobs/make_jobs.py; regenerate, do not edit.\n")
                derived = derive_yaml(head_text, {"run_name": run_name, "model": rid, "objective": obj,
                                                  "beta": float(beta), "task": "S4.1"}, header)
                (head_dir / f"{rid}.yaml").write_text(derived, encoding="utf-8")
                head_cfg = ctx.cfg_rel("objectives_heads", f"{rid}.yaml")
                for hs in ctx.head_seeds:
                    hid = head_run_id(run_name, fold, hs)
                    jobs.append(job(
                        hid, [ctx.python, "-m", "src.run", "--config", head_cfg, "--seed", str(hs),
                              "--outer-fold", str(fold), "--device", ctx.device],
                        gpu_mem_gb=4, cpus=8, done_marker=f"{ctx.results_root}/{hid}/run.json",
                        queue="objectives", kind="obj_head", hours=ctx.hours["obj_head"], depends_on=[feat_id],
                        tags=["S4.1", "head", obj], logs_dir=ctx.logs_dir))
    return jobs


#: S4.2 arms and their sweep (DECISIONS.md D-019 costs the S4.1 grid; S4.2 is
#: the synthesised-acquisition adversary at three weights plus the two
#: negative-result arms at the middle weight).
S42_ARMS = (("adv_synth", (0.03, 0.1, 0.3)), ("adv_cohort", (0.1,)), ("adv_acquisition", (0.1,)))
S42_SCHEDULE = "dann"


def s42_run_id(name: str, mode: str, beta: float, weight: float, schedule: str, fold: int, seed: int) -> str:
    """``src/objectives/pretrain.py::PretrainConfig.default_run_id`` for adversarial arms."""
    return f"{name}_{mode}_b{beta:g}_w{weight:g}_{schedule}_f{fold}_s{seed}"


def s42_jobs(ctx: Ctx, *, fold: int = 0, base_head_config: Optional[Path] = None) -> list[dict]:
    """pretrain -> features -> heads for the S4.2 adversarial arms at ``fold``."""
    obj_dir = ctx.configs_root / "objectives"
    head_dir = ctx.configs_root / "objectives_heads"
    head_dir.mkdir(parents=True, exist_ok=True)
    base = base_head_config or (ctx.configs_root / "anchor_rebaseline.yaml")
    head_text = base.read_text(encoding="utf-8")
    jobs = []
    for obj, weights in S42_ARMS:
        cfg_path = obj_dir / f"{obj}.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        mode = cfg.get("encoder_mode", "per_lead")
        beta = float(cfg.get("beta", 0.0))
        epochs = float(cfg.get("epochs", 10))
        name = cfg.get("name", obj)
        cfg_rel = ctx.cfg_rel("objectives", f"{obj}.yaml")
        for w in weights:
            for s in ctx.seeds:
                rid = s42_run_id(name, mode, beta, w, S42_SCHEDULE, fold, s)
                pre_id = f"pretrain_{rid}"
                jobs.append(job(
                    pre_id, [ctx.python, "-m", "src.objectives.pretrain", "--config", cfg_rel, "--beta", fmt_beta(beta),
                             "--adv-weight", f"{w:g}", "--adv-lambda-schedule", S42_SCHEDULE,
                             "--seed", str(s), "--outer-fold", str(fold), "--device", ctx.device],
                    gpu_mem_gb=16, cpus=6, done_marker=f"{ctx.results_root}/{rid}/encoder.pt", queue="s42",
                    kind="pretrain", hours=ctx.hours["pretrain"] * epochs / 10.0, tags=["S4.2", "pretrain", obj],
                    logs_dir=ctx.logs_dir, clean_on_retry=[f"{ctx.results_root}/{rid}"]))
                feat_id = f"features_{rid}"
                jobs.append(job(
                    feat_id, [ctx.python, "-m", "src.data.features", "--encoder-id", rid, "--encoder-ckpt",
                              f"{ctx.results_root}/{rid}/encoder.pt", "--signals", "data/cache/signals_250hz.f32",
                              "--device", ctx.device],
                    gpu_mem_gb=8, cpus=8, done_marker=FEATURES_MARKER.format(encoder_id=rid),
                    done_marker_json=COMPLETE_JSON, queue="s42", kind="features", hours=ctx.hours["features"],
                    depends_on=[pre_id], tags=["S4.2", obj], logs_dir=ctx.logs_dir))
                run_name = f"s42_{obj}_w{w:g}_s{s}"
                header = (f"# S4.2 head fit on the features of adversarial pretraining run {rid}.\n"
                          f"# Derived from {base.name} by scripts/jobs/make_jobs.py; regenerate, do not edit.\n")
                derived = derive_yaml(head_text, {"run_name": run_name, "model": rid, "objective": obj,
                                                  "beta": float(w), "task": "S4.2"}, header)
                (head_dir / f"{rid}.yaml").write_text(derived, encoding="utf-8")
                head_cfg = ctx.cfg_rel("objectives_heads", f"{rid}.yaml")
                for hs in ctx.head_seeds:
                    hid = head_run_id(run_name, fold, hs)
                    jobs.append(job(
                        hid, [ctx.python, "-m", "src.run", "--config", head_cfg, "--seed", str(hs),
                              "--outer-fold", str(fold), "--device", ctx.device],
                        gpu_mem_gb=4, cpus=8, done_marker=f"{ctx.results_root}/{hid}/run.json",
                        queue="s42", kind="obj_head", hours=ctx.hours["obj_head"], depends_on=[feat_id],
                        tags=["S4.2", "head", obj], logs_dir=ctx.logs_dir))
    return jobs


BUILDERS = {
    "rebaseline": rebaseline_jobs, "baselines": baselines_jobs, "sensitivity": sensitivity_jobs,
    "p1": p1_jobs, "representation": representation_jobs, "objectives": objectives_jobs,
    "s42": s42_jobs,
}


# ---------------------------------------------------------------------------
# Writing and the cost summary
# ---------------------------------------------------------------------------


def config_paths(cmd: list[str]) -> list[str]:
    """Every value following ``--config`` in a command."""
    return [cmd[i + 1] for i, tok in enumerate(cmd[:-1]) if tok == "--config"]


def validate_queue(jobs: list[dict], root: Path = REPO_ROOT) -> None:
    """Unique ids, known dependencies, and every ``--config`` file on disk
    (relative paths against ``root``, the driver's cwd)."""
    ids = [j["job_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate job ids: {dupes}")
    known = set(ids)
    for j in jobs:
        for d in j["depends_on"]:
            if d not in known:
                raise ValueError(f"{j['job_id']} depends on unknown job {d}")
        for c in config_paths(j["cmd"]):
            p = Path(c)
            if not (p if p.is_absolute() else root / p).is_file():
                raise FileNotFoundError(f"{j['job_id']}: --config {c} does not exist (relative to {root})")


def write_queue(jobs: list[dict], path: Path) -> Path:
    validate_queue(jobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, sort_keys=True) + "\n")
    return path


def cost_summary(jobs: list[dict]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, float]] = {}
    for j in jobs:
        d = by_kind.setdefault(j["kind"], {"n": 0, "gpu_hours": 0.0, "gpu_mem_gb": 0.0})
        d["n"] += 1
        d["gpu_hours"] += j["gpu_hours_est"]
        d["gpu_mem_gb"] += j["gpu_mem_gb"]
    return {
        "n_jobs": len(jobs), "sum_gpu_mem_gb": round(sum(j["gpu_mem_gb"] for j in jobs), 2),
        "gpu_hours": round(sum(j["gpu_hours_est"] for j in jobs), 3),
        "by_kind": {k: {"n": int(v["n"]), "gpu_hours": round(v["gpu_hours"], 3),
                        "gpu_mem_gb": round(v["gpu_mem_gb"], 2)} for k, v in sorted(by_kind.items())},
    }


def render_summary(summary: dict[str, dict[str, Any]], threshold_h: float = 8.0) -> str:
    lines = [f"{'queue':<16}{'jobs':>6}{'sum GB':>10}{'GPU-h':>10}  note",
             "-" * 56]
    total_h = 0.0
    for name, s in summary.items():
        note = "ASK (rule 11: > 8 GPU-h unless in PLAN.md)" if s["gpu_hours"] > threshold_h else ""
        lines.append(f"{name:<16}{s['n_jobs']:>6}{s['sum_gpu_mem_gb']:>10.1f}{s['gpu_hours']:>10.2f}  {note}")
        for k, v in s["by_kind"].items():
            lines.append(f"  {k:<14}{v['n']:>6}{v['gpu_mem_gb']:>10.1f}{v['gpu_hours']:>10.2f}")
        total_h += s["gpu_hours"]
    lines.append("-" * 56)
    lines.append(f"{'total':<16}{sum(s['n_jobs'] for s in summary.values()):>6}{'':>10}{total_h:>10.2f}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queues-dir", default=str(DEFAULT_QUEUES_DIR))
    ap.add_argument("--configs-root", default=str(REPO_ROOT / "configs"),
                    help="where anchor_rebaseline.yaml and objectives/ live; derived configs are written under it")
    ap.add_argument("--results-root", default="results/runs")
    ap.add_argument("--logs-dir", default="logs/jobs")
    ap.add_argument("--python", default=DEFAULT_PYTHON,
                    help="interpreter in the commands (default: .venv/bin/python if present, else this one)")
    ap.add_argument("--device", default="cuda:0", help="--device passed to jobs (CUDA_VISIBLE_DEVICES makes it the GPU)")
    ap.add_argument("--only", action="append", default=[], choices=QUEUE_NAMES, help="build only these queues")
    ap.add_argument("--folds", type=parse_ints, default=list(FOLDS))
    ap.add_argument("--seeds", type=parse_ints, default=list(SEEDS))
    ap.add_argument("--head-seeds", type=parse_ints, default=list(SEEDS),
                    help="head-fit seeds per pretrained encoder in the objectives queue")
    ap.add_argument("--beta-grid", type=parse_grid, default=[0.25, 1.0],
                    help="betas for the alignment objectives; none and cross_lead_predictive stay at 0")
    ap.add_argument("--baselines", type=lambda t: [x for x in t.split(",") if x], default=None,
                    help="baseline config names (default: every configs/baselines/*.yaml; none is an error)")
    ap.add_argument("--gpu-hours-per-job", default="", help="kind=hours[,kind=hours] overrides of the smoke estimates")
    ap.add_argument("--summary-json", default=None, help="also write the cost summary here (default: <queues-dir>/cost_summary.json)")
    return ap


def stage_a(jobs: list[dict]) -> list[dict]:
    """Seed-0 subset of the objectives queue with its dependants (D-019 stage A)."""
    keep = {j["job_id"] for j in jobs
            if "pretrain" in j["tags"] and str(j["done_marker"]).endswith("_s0/encoder.pt")}
    changed = True
    while changed:
        changed = False
        for j in jobs:
            if j["job_id"] not in keep and any(d in keep for d in j.get("depends_on", [])):
                keep.add(j["job_id"])
                changed = True
    return [j for j in jobs if j["job_id"] in keep
            and not ("obj_head" in j["tags"] and not str(j["done_marker"]).endswith("_s0/run.json"))]


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        hours = parse_hours(args.gpu_hours_per_job, DEFAULT_GPU_HOURS)
    except argparse.ArgumentTypeError as exc:
        print(f"[make_jobs] ERROR: {exc}", file=sys.stderr)
        return 2
    ctx = Ctx(python=args.python, configs_root=Path(args.configs_root), results_root=args.results_root,
              logs_dir=args.logs_dir, folds=args.folds, seeds=args.seeds, head_seeds=args.head_seeds,
              beta_grid=args.beta_grid, hours=hours, device=args.device, baselines=args.baselines)
    queues_dir = Path(args.queues_dir)
    names = args.only or list(QUEUE_NAMES)
    summary: dict[str, Any] = {}
    for name in names:
        try:
            jobs = BUILDERS[name](ctx)
            path = write_queue(jobs, queues_dir / f"{name}.jsonl")
        except (FileNotFoundError, ValueError) as exc:
            print(f"[make_jobs] ERROR ({name}): {exc}", file=sys.stderr)
            return 2
        summary[name] = cost_summary(jobs)
        print(f"[make_jobs] wrote {path} ({len(jobs)} jobs)")
        if name == "objectives":
            # Stage A of S4.1 (DECISIONS.md D-019): seed 0 of every pretraining
            # arm, its feature cache and its seed-0 head fit. Seeds 1-2 follow
            # once stage A has shown the arms train cleanly.
            stage = stage_a(jobs)
            # The joint cross-lead arm needs a whole GPU (~30 GB) and runs
            # longest, so it gets its own queue for a dedicated device.
            cross = [j for j in stage if "cross_lead_predictive" in j["tags"]]
            rest = [j for j in stage if "cross_lead_predictive" not in j["tags"]]
            for qname, qjobs in (("objectives_stageA", rest), ("objectives_stageA_crosslead", cross)):
                spath = write_queue(qjobs, queues_dir / f"{qname}.jsonl")
                summary[qname] = cost_summary(qjobs)
                print(f"[make_jobs] wrote {spath} ({len(qjobs)} jobs)")
    print(render_summary(summary))
    out = Path(args.summary_json) if args.summary_json else queues_dir / "cost_summary.json"
    out.write_text(json.dumps({"beta_grid": args.beta_grid, "folds": args.folds, "seeds": args.seeds,
                               "head_seeds": args.head_seeds, "gpu_hours_per_job": hours, "queues": summary},
                              indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[make_jobs] cost summary -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
