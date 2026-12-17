"""One evaluation contract for every S4X arm (DECISIONS.md D-033, S4X_DESIGN.md).

Every S4X representation arm is judged the same way, so no arm picks its own
read-out. Given an arm's pretraining YAML and seeds, this writes a run_jobs
queue with, per pretraining seed:

  pretrain  -> results/runs/<rid>/encoder.pt
  features  -> data/cache/features/<rid>/            (CLS + mean, all rows)
  heads     -> 3 head seeds x {anchor recipe, anchor recipe + demographics}
               on outer fold 0, through src.run, which runs the whole battery
               including the S1.8 duration-aware sets
  repr      -> centred geometry + linear content probe (src.compass.representation)

Head configs are derived from configs/anchor_rebaseline.yaml (task S4X,
objective = the arm's name, split_suffix keeping the rows off the anchor's
groups) and written to configs/s4x_heads/. Registry objective is the arm name.

Usage::

    python -m scripts.experiments.s4x_queue --arm tjepa --config configs/s4x/tjepa.yaml \
        --seeds 0,1,2 --out scripts/jobs/queues/s4x_tjepa.jsonl [--pretrain-hours 6]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.jobs.make_jobs import COMPLETE_JSON, FEATURES_MARKER, job  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PY = ".venv/bin/python"
BASE_HEAD = REPO / "configs" / "anchor_rebaseline.yaml"
HEAD_DIR = REPO / "configs" / "s4x_heads"


def pretrain_run_id(cfg: dict, fold: int, seed: int) -> str:
    """Mirror of PretrainConfig.default_run_id for non-adversarial arms."""
    return f"{cfg['name']}_{cfg.get('encoder_mode', 'per_lead')}_b{float(cfg.get('beta', 0.0)):g}_f{fold}_s{seed}"


def head_config(rid: str, arm: str, beta: float, demographics: bool) -> Path:
    """Write the derived head config (anchor recipe, optionally + demographics)."""
    cfg = yaml.safe_load(BASE_HEAD.read_text(encoding="utf-8"))
    suffix = "demo" if demographics else "anchorhead"
    cfg["head"]["demographics"] = bool(demographics)
    cfg.update({"run_name": f"s4x_{suffix}_{rid}", "model": rid, "objective": arm, "beta": float(beta),
                "task": "S4X", "split_suffix": f"s4x_{suffix}"})
    hdr = (f"# S4X head fit ({suffix}) on the features of pretraining run {rid}.\n"
           "# Generated from configs/anchor_rebaseline.yaml by scripts/experiments/s4x_queue.py; regenerate, do not edit.\n"
           + ("# uses demographics concat, standard practice shared with the 2025 winning entries "
              "(DECISIONS.md D-028)\n" if demographics else ""))
    HEAD_DIR.mkdir(parents=True, exist_ok=True)
    p = HEAD_DIR / f"{rid}_{suffix}.yaml"
    p.write_text(hdr + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def build(arm: str, config: Path, seeds: list[int], fold: int = 0, pretrain_hours: float = 6.0,
          head_seeds: tuple[int, ...] = (0, 1, 2), extra_pretrain_args: list[str] | None = None) -> list[dict]:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    beta = float(cfg.get("beta", 0.0))
    rel = str(config.relative_to(REPO)) if config.is_absolute() else str(config)
    jobs: list[dict] = []
    for s in seeds:
        rid = pretrain_run_id(cfg, fold, s)
        pre = f"pretrain_{rid}"
        jobs.append(job(pre, [PY, "-m", "src.objectives.pretrain", "--config", rel, "--seed", str(s),
                              "--outer-fold", str(fold), "--device", "cuda:0", *(extra_pretrain_args or [])],
                        gpu_mem_gb=18, cpus=6, done_marker=f"results/runs/{rid}/encoder.pt", queue=f"s4x_{arm}",
                        kind="pretrain", hours=pretrain_hours, tags=["S4X", arm],
                        clean_on_retry=[f"results/runs/{rid}"]))
        jobs += encoder_jobs(rid, arm, beta, fold, head_seeds, depends_on=[pre])
    return jobs


def encoder_jobs(rid: str, arm: str, beta: float, fold: int = 0, head_seeds: tuple[int, ...] = (0, 1, 2),
                 depends_on: list[str] | None = None, queue: str | None = None) -> list[dict]:
    """The contract's jobs after pretraining, for one encoder ``results/runs/<rid>/encoder.pt``:
    features, 3 head seeds x {anchor recipe, + demographics}, representation. Also used on its own for an
    encoder that already exists (e.g. a control re-evaluated through the contract under the arm name
    ``arm``; S4X_DESIGN.md section 6)."""
    queue = queue or f"s4x_{arm}"
    jobs: list[dict] = []
    feat = f"features_{rid}"
    jobs.append(job(feat, [PY, "-m", "src.data.features", "--encoder-id", rid, "--encoder-ckpt",
                           f"results/runs/{rid}/encoder.pt", "--signals", "data/cache/signals_250hz.f32",
                           "--device", "cuda:0"],
                    gpu_mem_gb=8, cpus=8, done_marker=FEATURES_MARKER.format(encoder_id=rid),
                    done_marker_json=COMPLETE_JSON, queue=queue, kind="features", hours=0.4,
                    depends_on=list(depends_on or []), tags=["S4X", arm]))
    for demo in (False, True):
        hc = head_config(rid, arm, beta, demo)
        hc_rel = str(hc.relative_to(REPO))
        run_name = yaml.safe_load(hc.read_text())["run_name"]
        for hs in head_seeds:
            hid = f"{run_name}_f{fold}_s{hs}"
            jobs.append(job(hid, [PY, "-m", "src.run", "--config", hc_rel, "--seed", str(hs),
                                  "--outer-fold", str(fold), "--device", "cuda:0"],
                            gpu_mem_gb=4, cpus=8, done_marker=f"results/runs/{hid}/run.json",
                            queue=queue, kind="obj_head", hours=0.3, depends_on=[feat],
                            tags=["S4X", arm, "demo" if demo else "anchorhead"]))
    rep = f"repr_{rid}"
    jobs.append(job(rep, [PY, "-m", "src.compass.representation", "--encoder-id", rid, "--outer-fold",
                          str(fold), "--seed", "0", "--objective", arm, "--beta", f"{beta:g}", "--device",
                          "cuda:0"],
                    gpu_mem_gb=8, cpus=8, done_marker=f"results/runs/repr_{rid}_f{fold}_s0/run.json",
                    queue=queue, kind="representation", hours=0.1, depends_on=[feat],
                    tags=["S4X", arm]))
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--pretrain-hours", type=float, default=6.0)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--extra-pretrain-args", default="", help="appended to every pretrain command")
    a = ap.parse_args(argv)
    jobs = build(a.arm, a.config, [int(s) for s in a.seeds.split(",")], a.fold, a.pretrain_hours,
                 extra_pretrain_args=a.extra_pretrain_args.split() if a.extra_pretrain_args else None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, sort_keys=True) + "\n")
    gpu_h = sum(j["gpu_hours_est"] for j in jobs)
    print(f"[s4x_queue] {a.out}: {len(jobs)} jobs, ~{gpu_h:.1f} GPU-h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
