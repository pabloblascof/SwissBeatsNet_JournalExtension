"""Score-level ensembles of head runs as pseudo-runs (S4C wave A X1, wave B X2).

docs/journal/S4C_IMPROVE.md amendments A2 (X1 ``cmens``) and B1 (X2 ``ens_all``);
research note R6 §5 B1. An ensemble's record score is the equal-weight mean of
its members' scores. Nothing is fitted:

* **X1 ``cmens``** (raw, as declared in A2): the mean of the members' logits.
  Members: arm C (``own_cpilot_mse_per_lead_b1_f<k>_s0``) and arm M
  (``own_m_mse_per_lead_b1_ext_s0``), both read with the anchor head recipe.
  Its spec, and so its ``config_sha``, is the one ``s4c_ensemble`` used.
* **X2 ``ens_all``** (z-scored, B1): members arm C, arm M, E1
  (``own_mc_mse_per_lead_b1_f<k>_s0``; on fold 0 the D-064 pilot) and E2
  (``own_cm_joint_per_lead_b1_f<k>_s0``). Each member's logit is z-scored with
  the mean and standard deviation (population, ``ddof=0``) of **its own logits
  on its training-pool CODE-15% negatives**: ``preds_train_pool_f<k>.parquet``,
  the head's training rows, never the scored fold. The record score is the mean
  of the z-scores. The constants go to ``ensemble.json`` and ``run.json``.
* ``cmens_tailneg`` / ``cmens_aug``: X1 re-formed with the members' H4
  ``tailneg`` / H5 ``aug`` heads. Wave B needs them only if wave A selects X1
  (B1 item 2, B2 item 2).
* E3 ``seed2``, first case (B2 item 1), with the second MIMIC-only MSE encoder
  ``own_m_mse_per_lead_b1_ext_s1``:
  * ``e3_m``: on E0, the z-scored mean of arm M's two seeds;
  * ``e3_x1``: on X1, the arm M member becomes the z-scored mean of its two
    seeds. It is mapped back onto seed 0's logit scale
    (``mean0 + sd0 * (z0 + z1) / 2``), so its weight in X1's raw logit mean is
    unchanged. For seed 0 alone this map returns the seed-0 logit exactly.
  * ``e3_cmens_e1`` (amendment B4): the same map, with E1 as the other member.
* On the wave-A choice ``cmens_e1`` (D-085, amendment B4): ``cmens_e1_tailneg``,
  ``cmens_e1_aug`` and ``cmens_e1_attnpool`` (C re-formed with H4 / H5 / H6
  heads on both members), and ``cmens_e1r`` (E1r in place of E1). All are raw
  means.

Members are paired by (protocol, outer fold, head seed). Their saved
predictions must hold the same records with the same labels (asserted, after
aligning on ``record``). Each ensemble becomes
``results/runs/own_<protocol>_<name>_f<k>_s<h>``, pre-linked to the bulk store.
It holds:

* the averaged ``preds_outer_fold_all.parquet``, with the first member's other
  columns, including the scored fold's ``outer_fold``;
* the averaged ``preds_train_pool_f<k>.parquet`` (the S1.8 DA offset and the
  container threshold read it);
* ``ensemble.json`` and ``run.json``.

It is scored with ``src.run``'s battery and registration (P4 needs features and
is not run). ``backfill_provenance`` and ``backfill_cohort`` then add the S1.9
and S4C frames. Idempotent: an ensemble whose ``run.json`` exists is skipped.

    python -m scripts.experiments.ensemble_runs --ensemble ens_all --protocol inner3 --folds 1,2,3,4 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "runs"
TASK = "S4.C"
CODE = "CODE-15%"
ARM_M = "own_m_mse_per_lead_b1_ext_s0"
ARM_M_S1 = "own_m_mse_per_lead_b1_ext_s1"  # E3 seed2, first case (amendment B2)


def arm_c(k: int) -> str:
    return f"own_cpilot_mse_per_lead_b1_f{k}_s0"


def e1(k: int) -> str:
    """E1 ``mc`` on fold k; fold 0 is the D-064 pilot, the same run id pattern."""
    return f"own_mc_mse_per_lead_b1_f{k}_s0"


def e2(k: int) -> str:
    return f"own_cm_joint_per_lead_b1_f{k}_s0"


def e1r(k: int) -> str:
    """E1r ``mc_replay25`` (amendment B2) on fold k, all five folds."""
    return f"own_mc_replay25_per_lead_b1_f{k}_s0"


def head_run(protocol: str, encoder: str, k: int, h: int, variant: Optional[str] = None) -> str:
    """The head run id ``own_encoder_queue`` gives (encoder, protocol, head variant) on fold k, seed h."""
    v = f"{variant}_" if variant else ""
    return f"own_{protocol}_{v}{encoder}_f{k}_s{h}"


@dataclass(frozen=True)
class Ensemble:
    name: str
    #: ``spec["variant"]``; part of the hashed spec, so never edit a declared one
    variant: str
    zscore: bool
    encoders: Callable[[int], list[str]]
    head_variant: Optional[str] = None  # the members' head variant (None = the anchor recipe)
    #: ``None``: raw or z-scored equal-weight mean (``zscore``); ``x1_e3``: X1 with arm M's two seeds (module doc)
    special: Optional[str] = None
    #: ``(protocol, k, h) -> member run ids`` when the members are not one head variant on ``encoders``
    #: (wave C W2: a fine-tuning run beside the arm M heads)
    member_runs: Optional[Callable[[str, int, int], list[str]]] = None

    def members(self, protocol: str, k: int, h: int) -> list[str]:
        if self.member_runs is not None:
            return list(self.member_runs(protocol, k, h))
        return [head_run(protocol, e, k, h, self.head_variant) for e in self.encoders(k)]

    def model(self, k: int) -> str:
        return f"own_{self.name}_f{k}"

    @property
    def combine_rule(self) -> str:
        if self.special == "x1_e3":
            return (f"(logit_C + mean0 + sd0 * (z0 + z1) / 2) / 2; z_s = (logit_Ms - mean_s) / sd_s over the "
                    f"member's own training-pool {CODE} negatives (ddof=0)")
        return (f"mean of member z-scores; z = (logit - mean) / sd over the member's own training-pool "
                f"{CODE} negatives (ddof=0)") if self.zscore else "mean of member logits, equal weights"


ENSEMBLES: dict[str, Ensemble] = {
    "cmens": Ensemble("cmens", "X1 cmens (S4C_IMPROVE A2)", False, lambda k: [arm_c(k), ARM_M]),
    "ens_all": Ensemble("ens_all", "X2 ens_all (S4C_IMPROVE B1)", True, lambda k: [arm_c(k), ARM_M, e1(k), e2(k)]),
    "cmens_tailneg": Ensemble("cmens_tailneg", "H4 tailneg on X1 cmens (S4C_IMPROVE B1)", False,
                              lambda k: [arm_c(k), ARM_M], head_variant="tailneg"),
    "cmens_aug": Ensemble("cmens_aug", "H5 aug on X1 cmens (S4C_IMPROVE B2)", False,
                          lambda k: [arm_c(k), ARM_M], head_variant="aug"),
    "cmens_attnpool": Ensemble("cmens_attnpool", "H6 attnpool on X1 cmens (S4C_IMPROVE B3)", False,
                               lambda k: [arm_c(k), ARM_M], head_variant="attnpool"),
    # wave A's combination step (A2 item 4; D-084): X1 with E1 in place of arm C, raw logit mean as X1
    "cmens_e1": Ensemble("cmens_e1", "wave-A combination E1 + X1 (S4C_IMPROVE A2 item 4, D-084)", False,
                         lambda k: [e1(k), ARM_M]),
    # amendment B4: the wave-B family on the choice cmens_e1 (C), each C re-formed (raw logit mean)
    "cmens_e1_tailneg": Ensemble("cmens_e1_tailneg", "H4 tailneg on C = cmens_e1 (S4C_IMPROVE B4)", False,
                                 lambda k: [e1(k), ARM_M], head_variant="tailneg"),
    "cmens_e1_aug": Ensemble("cmens_e1_aug", "H5 aug on C = cmens_e1 (S4C_IMPROVE B4)", False,
                             lambda k: [e1(k), ARM_M], head_variant="aug"),
    "cmens_e1_attnpool": Ensemble("cmens_e1_attnpool", "H6 attnpool on C = cmens_e1 (S4C_IMPROVE B4)", False,
                                  lambda k: [e1(k), ARM_M], head_variant="attnpool"),
    "e3_cmens_e1": Ensemble("e3_cmens_e1", "E3 seed2 on C = cmens_e1 (S4C_IMPROVE B4): arm M member = its two "
                                           "seeds", False, lambda k: [e1(k), ARM_M, ARM_M_S1], special="x1_e3"),
    "cmens_e1r": Ensemble("cmens_e1r", "E1r on C = cmens_e1 (S4C_IMPROVE B4): E1r in place of E1", False,
                          lambda k: [e1r(k), ARM_M]),
    "e3_m": Ensemble("e3_m", "E3 seed2 on E0 (S4C_IMPROVE B2): arm M seeds 0 and 1", True,
                     lambda k: [ARM_M, ARM_M_S1]),
    "e3_x1": Ensemble("e3_x1", "E3 seed2 on X1 (S4C_IMPROVE B2): arm M member = its two seeds", False,
                      lambda k: [arm_c(k), ARM_M, ARM_M_S1], special="x1_e3"),
    # E3's cases 2 and 3 (B2 item 1; run only after the wave-A read-out picks E1 / base arm C / E2)
    "e3_e1": Ensemble("e3_e1", "E3 seed2 on E1 (S4C_IMPROVE B2): E1 and M->C from the seed-1 MIMIC encoder", True,
                      lambda k: [e1(k), f"own_mc_mse_m1_per_lead_b1_f{k}_s0"]),
    "e3_c": Ensemble("e3_c", "E3 seed2 on base arm C (S4C_IMPROVE B2): arm C pretraining seeds 0 and 1", True,
                     lambda k: [arm_c(k), f"own_cpilot_mse_per_lead_b1_f{k}_s1"]),
    "e3_e2": Ensemble("e3_e2", "E3 seed2 on E2 (S4C_IMPROVE B2): cm_joint pretraining seeds 0 and 1", True,
                      lambda k: [e2(k), f"own_cm_joint_per_lead_b1_f{k}_s1"]),
}
# wave C (amendment C1, D-089; R8 §3.3): Track A candidates re-formed on the registered recipe e3_cmens_e1 (x1_e3,
# z constants from the new members' own training-pool predictions)
ENSEMBLES["e3_cmens_e1_nlpw"] = Ensemble(
    "e3_cmens_e1_nlpw", "W1 nlpw on e3_cmens_e1 (S4C_IMPROVE C1): every member's head is D-032's CLS+mean "
    "weighted-BCE head, its epoch selected on inner fold seed % 4", False,
    lambda k: [e1(k), ARM_M, ARM_M_S1], head_variant="nlpw", special="x1_e3")
ENSEMBLES["e3_cmens_e1_agematch"] = Ensemble(
    "e3_cmens_e1_agematch", "W4 agematch on e3_cmens_e1 (S4C_IMPROVE C1): every member's head is the anchor recipe "
    "with the negatives age x sex matched to the positives in the sampler", False,
    lambda k: [e1(k), ARM_M, ARM_M_S1], head_variant="agematch", special="x1_e3")
ENSEMBLES["e3_cmens_e1_ftw2"] = Ensemble(
    "e3_cmens_e1_ftw2", "W2 ftw2_e1 on e3_cmens_e1 (S4C_IMPROVE C1): the E1 member fine-tuned (top 2 blocks, WiSE "
    "alpha 0.5), the arm M heads unchanged", False, lambda k: [e1(k), ARM_M, ARM_M_S1], special="x1_e3",
    member_runs=lambda p, k, h: [f"own_{p}_ftw2_{e1(k)}_f{k}_s{h}", head_run(p, ARM_M, k, h),
                                 head_run(p, ARM_M_S1, k, h)])
for _hv in ("negcode", "codeonly", "leace"):  # E3 case 3 on an arm C head-variant choice: both seeds, that head
    ENSEMBLES[f"e3_c_{_hv}"] = Ensemble(
        f"e3_c_{_hv}", f"E3 seed2 on H-variant {_hv} (S4C_IMPROVE B2): arm C seeds 0 and 1 with {_hv} heads", True,
        lambda k: [arm_c(k), f"own_cpilot_mse_per_lead_b1_f{k}_s1"], head_variant=_hv)


def spec_for(ens: Ensemble, members: Sequence[str], member_config_sha: Sequence[str]) -> dict:
    return {"variant": ens.variant, "combine": ens.combine_rule, "members": list(members),
            "member_config_sha": list(member_config_sha)}


def config_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------
# The combination (pure; tests/test_ensemble_runs.py)
# --------------------------------------------------------------------------


def _aligned(frames: Sequence[pd.DataFrame], what: str) -> list[pd.DataFrame]:
    out = [f.set_index("record").sort_index() for f in frames]
    base = out[0]
    if not base.index.is_unique:
        raise ValueError(f"{what}: duplicate records in member 0")
    for i, f in enumerate(out[1:], start=1):
        if not f.index.equals(base.index):
            raise ValueError(f"{what}: member {i} holds other records than member 0")
        if not np.array_equal(f["label"].to_numpy(dtype=float), base["label"].to_numpy(dtype=float),
                              equal_nan=True):
            raise ValueError(f"{what}: member {i} has other labels than member 0")
        if "patient_key" in f.columns and "patient_key" in base.columns \
                and not np.array_equal(f["patient_key"].to_numpy(), base["patient_key"].to_numpy()):
            raise ValueError(f"{what}: member {i} has other patient keys than member 0")
    return out


def zscore_constants(train: pd.DataFrame) -> dict:
    """``{"mean", "sd", "n_code_negatives"}`` of the logits on the training-pool CODE-15% negatives (``ddof=0``).

    ``train`` is a member's ``preds_train_pool_f<k>.parquet``: its head's training rows only."""
    neg = train[(train["source"] == CODE) & (train["label"] == 0)]["score"].to_numpy(dtype=np.float64)
    if len(neg) < 2:
        raise ValueError(f"fewer than two training-pool {CODE} negatives to z-score with")
    sd = float(neg.std())
    if not sd > 0:
        raise ValueError(f"zero spread of the training-pool {CODE} negative logits")
    return {"mean": float(neg.mean()), "sd": sd, "n_code_negatives": int(len(neg))}


def combine(tests: Sequence[pd.DataFrame], trains: Sequence[pd.DataFrame], zscore: bool,
            special: Optional[str] = None) -> tuple[pd.DataFrame, pd.DataFrame, Optional[list[dict]]]:
    """``(test, train, constants)``. Both frames are aligned on ``record`` across members and keep member 0's
    other columns; ``score`` is the mean of the members' scores (raw logits, or z-scores with constants taken
    from each member's own ``trains`` frame). ``constants`` is ``None`` for a raw mean. ``special='x1_e3'``:
    members (arm C, arm M seed 0, arm M seed 1) combined as the module docstring says."""
    if len(tests) != len(trains) or not tests:
        raise ValueError("one scored-fold frame and one training-pool frame per member")
    t = _aligned(tests, "scored fold")
    r = _aligned(trains, "training pool")
    if special not in (None, "x1_e3"):
        raise ValueError(f"unknown special combination {special!r}")
    if special == "x1_e3" and len(t) != 3:
        raise ValueError("x1_e3 takes (the other member, arm M seed 0, arm M seed 1)")
    consts = [zscore_constants(fr.reset_index()) for fr in r] if (zscore or special) else None

    def z(frames: list[pd.DataFrame]) -> np.ndarray:
        cols = [f["score"].to_numpy(dtype=float) for f in frames]
        if special == "x1_e3":
            (_, k0, k1) = consts
            z0, z1 = (cols[1] - k0["mean"]) / k0["sd"], (cols[2] - k1["mean"]) / k1["sd"]
            return (cols[0] + (k0["mean"] + k0["sd"] * (z0 + z1) / 2.0)) / 2.0
        if consts is not None:
            cols = [(c - k["mean"]) / k["sd"] for c, k in zip(cols, consts)]
        return np.mean(cols, axis=0)

    test, train = t[0].copy(), r[0].copy()
    test["score"], train["score"] = z(t), z(r)
    return test.reset_index(), train.reset_index(), consts


# --------------------------------------------------------------------------
# Pseudo-runs
# --------------------------------------------------------------------------


def missing_members(ens: Ensemble, protocol: str, k: int, h: int, runs: Path = RUNS) -> list[str]:
    return [m for m in ens.members(protocol, k, h) if not (runs / m / "run.json").is_file()]


def build(ens: Ensemble, protocol: str, k: int, h: int, n_jobs: int = 8, force: bool = False) -> Optional[dict]:
    from scripts.experiments.own_encoder_queue import link_run_dir
    from src import run as runmod
    from src.eval import registry as R
    from src.eval import report

    tag = f"[{ens.name}]"
    run_id = f"own_{protocol}_{ens.name}_f{k}_s{h}"
    members = ens.members(protocol, k, h)
    missing = missing_members(ens, protocol, k, h)
    if missing:
        print(f"{tag} {run_id}: member(s) {missing} not finished; skipped", flush=True)
        return None
    if (RUNS / run_id / "run.json").is_file() and not force:
        print(f"{tag} {run_id}: exists; skipped", flush=True)
        return None
    run_dir = link_run_dir(run_id)
    t0 = time.time()
    test, train, consts = combine(
        [pd.read_parquet(RUNS / m / "preds_outer_fold_all.parquet") for m in members],
        [pd.read_parquet(RUNS / m / f"preds_train_pool_f{k}.parquet") for m in members], ens.zscore, ens.special)
    cfgs = [runmod.load_config(RUNS / m / "config.yaml") for m in members]
    cfg = dict(cfgs[0][0])
    meta = runmod.load_world(cfg)
    if protocol == "inner3":
        meta = runmod.inner_eval_world(meta, k, 3)
    labelled = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[labelled.index, "label"] = labelled["label"].astype(float)
    # the members' saved labels must be the policy's labels (same rows, same values)
    want = meta.set_index("record")["label"]
    if not np.array_equal(want.loc[test["record"]].to_numpy(), test["label"].to_numpy()):
        raise ValueError(f"{run_id}: saved labels disagree with the label policy")
    ev = cfg["eval"]
    results = runmod.run_battery(
        run_dir, meta, pd.Series(test["score"].to_numpy(), index=test["record"].to_numpy()), None, None,
        seed=h, n_bootstrap=int(ev.get("n_bootstrap", 1000)), ci_permutations=int(ev.get("ci_permutations", 16)),
        point_permutations=int(ev.get("interior_point_permutations", 1000)), n_jobs=n_jobs,
        p3_replicates=int(ev.get("p3_replicates", 5)), p3_prevalence=float(ev.get("p3_prevalence", 0.02)),
        train_scores_by_record=pd.Series(train["score"].to_numpy(), index=train["record"].to_numpy()))
    spec = spec_for(ens, members, [c[2] for c in cfgs])
    sha = config_sha(spec)
    split = f"outer_fold_{k}" + ("_inner3" if protocol == "inner3" else "")
    common = dict(model=ens.model(k), objective="mse_align", beta=1.0, split=split, seed=h,
                  config_sha=sha, provisional=False)
    git = R.git_sha()
    notes = f"task={TASK} policy={cfg['label_policy']} ensemble={'+'.join(members)}"
    written = runmod.register_results(
        run_id, run_dir, results, common, metrics=tuple(ev.get("metrics", report.DEFAULT_METRICS)),
        n_bootstrap=int(ev.get("n_bootstrap", 1000)), ci_permutations=int(ev.get("ci_permutations", 16)),
        point_permutations=int(ev.get("point_permutations", 10**4)),
        interior_point_permutations=int(ev.get("interior_point_permutations", 1000)), n_jobs=n_jobs,
        registry_path=None, git_sha=git, notes=notes)
    report.write_predictions(run_dir, f"train_pool_f{k}", train)
    (run_dir / "ensemble.json").write_text(
        json.dumps(spec if consts is None else {**spec, "zscore_constants": consts}, indent=2) + "\n")
    summary = {"run_id": run_id, "kind": "score_ensemble", "ensemble": ens.name, "outer_fold": k, "seed": h,
               "protocol": protocol, "members": members, "config_sha": sha, "spec": spec,
               "zscore_constants": consts, "n_test": int(len(test)), "n_train": int(len(train)),
               "n_registry_rows": len(written), "git_sha": git, "timestamp": R.utc_now(),
               "seconds_total": time.time() - t0, "train_preds": f"preds_train_pool_f{k}.parquet"}
    report.write_run_json(run_dir, summary)
    print(f"{tag} {run_id}: {len(written)} rows, {summary['seconds_total']:.0f}s", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensemble", choices=sorted(ENSEMBLES), required=True)
    ap.add_argument("--protocol", choices=["inner3", "outer"], required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for k in (int(x) for x in a.folds.split(",")):
        for h in (int(x) for x in a.seeds.split(",")):
            build(ENSEMBLES[a.ensemble], a.protocol, k, h, a.n_jobs, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
