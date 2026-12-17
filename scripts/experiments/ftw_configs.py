"""FTw ``ft_wise`` configs for S4C wave B: ``configs/finetune/ftw_<encoder>_f<k>.yaml``.

Sources: ``docs/journal/S4C_IMPROVE.md`` amendment B2 and research note R6 §5 B5.

The recipe is R6 B5, fixed with no tuning:

* the chosen encoder with its linear-probed head as initialisation
  (``head_init: anchor_fit`` on that encoder's cached features of the training
  rows, as D-031);
* the top 4 blocks plus the final norm are trained, with layer-wise LR decay
  0.75;
* peak LR 1e-4 for the encoder and 1e-4 for the head;
* 10 x 40k draws of the balanced sampler, with no augmentation;
* inner fold 3 held out and scored, with no epoch selection;
* a fixed WiSE interpolation with alpha 0.5 against the LP model, then
  re-encoding and the battery.

FTw runs after the wave-A read-out, on a single chosen encoder: arm C (base),
arm M (E0), E1 (folds 1-4) or E2. It is not run on X1 (B2 item 1). On an H1 /
H2 choice it runs on arm C with that variant's ``train_sources`` (B2.1). It is
not run on H3.

Run ids are ``own_inner3_ftw_<encoder>_f<k>_s<h>``, so the S1.9 / S4C backfills
pick them up. The registry model is ``own_ftw_<encoder>`` and the split
``outer_fold_<k>_inner3_c_ftw``.

    python -m scripts.experiments.ftw_configs            # writes every family's configs
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = REPO / "configs" / "finetune"
ARM_M = "own_m_mse_per_lead_b1_ext_s0"
#: family -> [(outer fold, encoder id)]; the wave-A choice it serves (s4c_readout.FTW_ON)
FAMILIES: dict[str, list[tuple[int, str, str | None]]] = {
    "c": [(k, f"own_cpilot_mse_per_lead_b1_f{k}_s0", None) for k in range(5)],     # base arm C
    "m": [(k, ARM_M, None) for k in range(5)],                                       # E0 m
    "e1": [(k, f"own_mc_mse_per_lead_b1_f{k}_s0", None) for k in (1, 2, 3, 4)],    # E1 mc (fold 0 was its pilot)
    "e2": [(k, f"own_cm_joint_per_lead_b1_f{k}_s0", None) for k in range(5)],      # E2 cm_joint
    # amendment B2.1: on an H1 / H2 choice the fine-tuning and its LP head use the variant's training rows
    "h1": [(k, f"own_cpilot_mse_per_lead_b1_f{k}_s0", "negcode") for k in range(5)],
    "h2": [(k, f"own_cpilot_mse_per_lead_b1_f{k}_s0", "codeonly") for k in range(5)],
}
#: = scripts/experiments/own_encoder_queue.HEAD_VARIANTS[variant]["train_sources"] (tested)
TRAIN_SOURCES = {"negcode": ["CODE-15%", "SaMi-Trop"], "codeonly": ["CODE-15%"]}
#: R6 B5's recipe, fixed (no inner tuning).
FINETUNE = {
    "unfreeze_blocks": 4, "lr_encoder": 1.0e-4, "lr_head": 1.0e-4, "layer_decay": 0.75, "weight_decay": 0.05,
    "epochs": 10, "records_per_epoch": 40000, "batch_size": 64, "warmup_frac": 0.1, "grad_clip": 1.0,
    "amp": True, "head_init": "anchor_fit", "sampler": "balanced", "pos_weight": None, "aug_prob": 0.0,
    "holdout_inner_fold": 3, "select": "none", "wise_alpha": 0.5, "num_workers": 6,
}
EVAL = {"battery": True, "metrics": ["tpr_at_5", "auroc", "auprc"], "n_bootstrap": 1000, "ci_permutations": 16,
        "point_permutations": 10000, "interior_point_permutations": 1000, "n_jobs": 8, "p3_replicates": 5,
        "p3_prevalence": 0.02, "p4_max_train": 20000}


#: S4C wave C (amendment C1, D-089; R8 §3.3) W2 ``ftw2_e1``: the FTw recipe on the E1 member with the top 2
#: blocks (not 4) trained; folds 1-4 (fold 0's E1 was the D-064 pilot). Configs
#: ``configs/finetune/ftw2_<encoder>_f<k>.yaml``, run ids ``own_inner3_ftw2_<encoder>_f<k>_s<h>``, registry
#: model ``own_ftw2_<encoder>`` and split ``outer_fold_<k>_inner3_c_ftw2``.
FTW2_UNFREEZE = 2
FTW2_ITEMS: list[tuple[int, str]] = [(k, f"own_mc_mse_per_lead_b1_f{k}_s0") for k in (1, 2, 3, 4)]


def tag(encoder: str, variant: str | None = None) -> str:
    return f"{variant}_{encoder}" if variant else encoder


def config(encoder: str, k: int, variant: str | None = None) -> dict:
    extra = {} if variant is None else {"train_sources": list(TRAIN_SOURCES[variant])}
    return {
        "run_name": f"own_inner3_ftw_{tag(encoder, variant)}", "task": "S4.C",
        "model": f"own_ftw_{tag(encoder, variant)}",
        "objective": "finetune", "beta": None, "label_policy": "any_positive", "outer_fold": int(k),
        "split_suffix": "c_ftw" if variant is None else f"c_{variant}_ftw", "prelink_bulk": True,
        "finetune": {"init_encoder": f"results/runs/{encoder}/encoder.pt", "head_init_features": encoder, **FINETUNE,
                     **extra},
        "eval": dict(EVAL),
        "splits": "configs/splits/frozen_splits.json", "metadata": "data/cache/metadata.parquet",
        "signals": "data/cache/signals_250hz.f32", "features_root": "data/cache/features", "feature_kind": "cls",
        "results_root": "results/runs", "registry_path": None, "provisional": False,
    }


def path_for(encoder: str, k: int, variant: str | None = None) -> Path:
    return OUT / f"ftw_{tag(encoder, variant)}_f{k}.yaml"


def write(encoder: str, k: int, variant: str | None = None) -> Path:
    hdr = ("# S4C wave B variant FTw `ft_wise` (docs/journal/S4C_IMPROVE.md amendment B2, R6 §5 B5, D-078):\n"
           f"# {encoder} fine-tuned on fold {k}'s pool minus inner fold 3, scored on inner fold 3, WiSE alpha 0.5\n"
           "# against its linear-probed model. Generated by scripts/experiments/ftw_configs.py; regenerate, do not\n"
           "# edit. Runs after the wave-A read-out, single-encoder choices only.\n")
    if variant is not None:
        hdr += (f"# Amendment B2.1: on the {variant} (H1/H2) choice, the fine-tuning and its LP head use that "
                "variant's training rows.\n")
    p = path_for(encoder, k, variant)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(hdr + yaml.safe_dump(config(encoder, k, variant), sort_keys=False), encoding="utf-8")
    return p


def config_ftw2(encoder: str, k: int) -> dict:
    """W2 ``ftw2_e1``: :func:`config` with ``unfreeze_blocks: 2`` and its own run name, model and split."""
    cfg = config(encoder, k)
    cfg.update(run_name=f"own_inner3_ftw2_{encoder}", model=f"own_ftw2_{encoder}", split_suffix="c_ftw2")
    cfg["finetune"]["unfreeze_blocks"] = FTW2_UNFREEZE
    return cfg


def path_ftw2(encoder: str, k: int) -> Path:
    return OUT / f"ftw2_{encoder}_f{k}.yaml"


def write_ftw2(encoder: str, k: int) -> Path:
    hdr = ("# S4C wave C W2 `ftw2_e1` (docs/journal/S4C_IMPROVE.md amendment C1, R8 §3.3, D-089): the FTw recipe\n"
           f"# with the top {FTW2_UNFREEZE} blocks trained: {encoder} fine-tuned on fold {k}'s pool minus inner fold 3,\n"
           "# scored on inner fold 3, WiSE alpha 0.5 against its linear-probed model; recombined as x1_e3 with the\n"
           "# unchanged arm M heads. Generated by scripts/experiments/ftw_configs.py; regenerate, do not edit.\n")
    p = path_ftw2(encoder, k)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(hdr + yaml.safe_dump(config_ftw2(encoder, k), sort_keys=False), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    for fam, items in FAMILIES.items():
        for k, enc, variant in items:
            print(write(enc, k, variant).relative_to(REPO))
    for k, enc in FTW2_ITEMS:
        print(write_ftw2(enc, k).relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
