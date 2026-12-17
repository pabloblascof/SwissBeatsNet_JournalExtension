"""Checks for a k-slot journal model folder with an ``output`` combination (S4C_IMPROVE.md §4; D-087, model_v2b).

Three subcommands, none of which builds, pushes or submits anything:

``combined``
    The final recipe's in-sample output scores, offline: ``ensemble_runs.combine`` applied to the slots'
    ``preds_train_all.parquet`` (the fit_final heads' scores of every training record), written as
    ``<out>/preds_train_all.parquet`` (+ ``constants.json``). This is the reference the container must
    reproduce, and what ``simulate_organiser_flows --preds`` compares with::

        python -m scripts.container.check_kslot_model combined --special x1_e3 \\
            --slot e1=results/final/own_final_mc_allfolds_s0 --slot m0=... --slot m1=... --out DIR

``equivalence``
    Container offline equivalence: ``JournalModel`` (CPU) scores a sample of public training records from
    their WFDB files; every slot's logit must equal its head's recorded in-sample score, the output logit
    must equal the offline combination, the threshold must equal the top-fraction quantile of the offline
    combined scores, and label / probability must follow from the output logit. Exit 1 on any mismatch
    above ``--tol``::

        python -m scripts.container.check_kslot_model equivalence --model model_v2b --combined DIR \\
            --slot e1=... --slot m0=... --slot m1=... [--n 300] [--seed 1]

``timing``
    Single-record wall time through ``JournalModel.predict_record`` -- the organisers run ``run_model.py``
    one record at a time -- on ``--device`` with ``--threads`` intra-op threads, after one warm-up record;
    extrapolated to the largest hidden set (SaMi-Trop 3, 53,444 records) against the 48 h limit::

        python -m scripts.container.check_kslot_model timing --model model_v2b --device cpu --threads 16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WFDB = REPO_ROOT / "data" / "wfdb"
LARGEST_SET = 53_444  # SaMi-Trop 3 after oversampling (arXiv:2510.02202 §2.3.1)
LIMIT_H = 48.0


def _slots(args: list[str]) -> dict[str, Path]:
    out = {}
    for s in args:
        name, _, path = s.partition("=")
        if not name or not path:
            raise SystemExit(f"--slot takes NAME=FIT_DIR, got {s!r}")
        out[name] = Path(path)
    return out


def _preds(fit: Path):
    import pandas as pd

    return pd.read_parquet(fit / "preds_train_all.parquet")


def combined(slots: dict[str, Path], special: str | None, zscore: bool, out: Path) -> dict[str, Any]:
    from scripts.experiments.ensemble_runs import combine

    frames = [_preds(p) for p in slots.values()]
    _, train, consts = combine(frames, frames, zscore, special)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "preds_train_all.parquet", index=False)
    info = {"slots": {n: str(p) for n, p in slots.items()}, "special": special, "zscore": zscore,
            "constants": consts, "n": int(len(train)),
            "q95": float(np.quantile(train["score"].to_numpy(dtype=np.float64), 0.95)),
            "note": "ensemble_runs.combine on the slots' preds_train_all.parquet (in-sample scores of every "
                    "training record); the offline reference for the container's output logit"}
    (out / "constants.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def equivalence(model_dir: Path, slots: dict[str, Path], combined_preds: Path, n: int, seed: int,
                tol: float) -> dict[str, Any]:
    import pandas as pd

    from scripts.container.simulate_organiser_flows import pick_records
    from src.container import journal_model as JM

    model = JM.JournalModel.load(model_dir, device="cpu")
    man = model.manifest
    records = pick_records(n, seed=seed)
    scores = model.predict([str(WFDB / r) for r in records])
    comb = pd.read_parquet(combined_preds).set_index("record")["score"]
    res: dict[str, Any] = {"model": str(model_dir), "n_records": len(records), "seed": seed, "slots": {}}
    for name, fit in slots.items():
        ref = _preds(fit).set_index("record")["score"].loc[records].to_numpy(dtype=np.float64)
        got = np.array([s.get(name, math.nan) for s in scores], dtype=np.float64)
        res["slots"][name] = {"max_abs_diff_vs_fit_scores": float(np.max(np.abs(got - ref)))}
    out = np.array([model.output_logit(s) for s in scores], dtype=np.float64)
    ref = comb.loc[records].to_numpy(dtype=np.float64)
    res["output"] = {"max_abs_diff_vs_offline_combination": float(np.max(np.abs(out - ref))),
                     "n_nonfinite": int((~np.isfinite(out)).sum())}
    q = float(np.quantile(comb.to_numpy(dtype=np.float64), 1.0 - man.binarization.fraction)) \
        if man.binarization.kind == "top_fraction" else math.nan
    res["threshold"] = {"manifest": man.binarization.threshold_logit, "offline_quantile": q,
                        "abs_diff": abs(man.binarization.threshold_logit - q)}
    labels, probs = model.predict_challenge([str(WFDB / r) for r in records])
    lab_ok = all(int(l) == int(o > man.binarization.threshold_logit) for l, o in zip(labels, out))
    prob_ok = all(abs(p - float(JM._sigmoid(o))) < 1e-12 for p, o in zip(probs, out))
    res["contract"] = {"labels_follow_output_logit": lab_ok, "probabilities_are_sigmoid_of_output": prob_ok,
                       "n_label_1": int(sum(labels))}
    worst = max([v["max_abs_diff_vs_fit_scores"] for v in res["slots"].values()]
                + [res["output"]["max_abs_diff_vs_offline_combination"], res["threshold"]["abs_diff"]])
    res["ok"] = bool(worst <= tol and lab_ok and prob_ok and res["output"]["n_nonfinite"] == 0)
    res["tol"] = tol
    return res


def timing(model_dir: Path, device: str, threads: int, n: int, seed: int) -> dict[str, Any]:
    import torch

    from scripts.container.simulate_organiser_flows import pick_records
    from src.container import journal_model as JM

    torch.set_num_threads(threads)
    t0 = time.perf_counter()
    model = JM.JournalModel.load(model_dir, device=device)
    load_s = time.perf_counter() - t0
    records = [str(WFDB / r) for r in pick_records(n + 1, seed=seed)]
    model.predict_record(records[0])  # warm-up
    per = []
    for r in records[1:]:
        t = time.perf_counter()
        label, prob = model.predict_record(r)
        per.append(time.perf_counter() - t)
        assert isinstance(label, int) and isinstance(prob, float) and math.isfinite(prob)
    per_arr = np.array(per)
    hours = LARGEST_SET * float(per_arr.mean()) / 3600.0
    return {"model": str(model_dir), "device": device, "threads": threads, "n_records": len(per),
            "n_slots": len(model.manifest.slots), "load_s": round(load_s, 2),
            "per_record_s": {"mean": float(per_arr.mean()), "median": float(np.median(per_arr)),
                             "p95": float(np.quantile(per_arr, 0.95)), "max": float(per_arr.max())},
            "largest_set_records": LARGEST_SET, "largest_set_hours": round(hours, 2), "limit_hours": LIMIT_H,
            "fraction_of_limit": round(hours / LIMIT_H, 3)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("combined")
    c.add_argument("--slot", action="append", required=True)
    c.add_argument("--special", default=None, choices=[None, "x1_e3"])
    c.add_argument("--zscore", action="store_true")
    c.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("equivalence")
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--slot", action="append", required=True)
    e.add_argument("--combined", type=Path, required=True, help="the combined preds_train_all.parquet")
    e.add_argument("--n", type=int, default=300)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--tol", type=float, default=1e-4)
    e.add_argument("--out", type=Path, default=None)
    t = sub.add_parser("timing")
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--device", default="cpu")
    t.add_argument("--threads", type=int, default=16)
    t.add_argument("--n", type=int, default=50)
    t.add_argument("--seed", type=int, default=2)
    t.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "combined":
        res = combined(_slots(a.slot), a.special, a.zscore, a.out)
        rc = 0
    elif a.cmd == "equivalence":
        res = equivalence(a.model, _slots(a.slot), a.combined, a.n, a.seed, a.tol)
        rc = 0 if res["ok"] else 1
    else:
        res = timing(a.model, a.device, a.threads, a.n, a.seed)
        rc = 0
    print(json.dumps(res, indent=1, default=float))
    if getattr(a, "out", None) is not None and a.cmd != "combined":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
