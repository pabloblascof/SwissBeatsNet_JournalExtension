"""Simulate the organisers' two possible post-Challenge flows without docker (D-053).

Usage::

    CUDA_VISIBLE_DEVICES= nice -n 10 python -m scripts.container.simulate_organiser_flows \\
        --out /tmp/sbn_flows [--n-records 200] [--workers 4] [--flows all]

What it does. Copies a small, fixed subset of the public training records into
``<out>/data`` (organiser-like layout: ``code_15/``, ``samitrop/``, ``ptbxl/``),
copies the pinned registered folder ``model/`` to ``<out>/registered_model``
(read-only, standing in for ``/challenge/registered_model``) and, for every flow,
starts from a fresh empty model folder -- what a clone plus a fresh
``/challenge/model`` mount gives -- and runs the organisers' unmodified
``train_model.py`` and/or ``run_model.py`` as subprocesses, CPU only:

=========================  =======================  ==========================
flow                       SBN_SUBMISSION_MODE      commands
=========================  =======================  ==========================
``anchor_run_only``        unset (today's code)     run_model.py
``anchor_train_run``       unset (today's code)     train_model.py, run_model.py
``b_train_run``            train_registered_recipe  train_model.py, run_model.py
``b_run_only``             train_registered_recipe  run_model.py
``c_train_run``            registered_folder        train_model.py, run_model.py
``c_run_only``             registered_folder        run_model.py
=========================  =======================  ==========================

Which model was scored is read from the logits ``JournalModel`` dumps when
``SBN_EXTRA_OUTPUT_DIR`` is set (only ever on our side) and compared with the
registered fit's recorded scores (``results/final/anchor_rebaseline_allfolds_s0/
preds_train_all.parquet``) and, for option (b), with the new fit's own
in-sample scores. No metric is computed and nothing is registered: these
records are training data, and the point is plumbing, not performance.

Nothing here builds, pushes or submits an image.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.container import submission as S  # noqa: E402
from src.container.journal_model import EXTRA_OUTPUT_FILE, MANIFEST_NAME  # noqa: E402

PREDS = REPO_ROOT / "results" / "final" / "anchor_rebaseline_allfolds_s0" / "preds_train_all.parquet"
METADATA = REPO_ROOT / "data" / "cache" / "metadata.parquet"
WFDB = REPO_ROOT / "data" / "wfdb"
MODEL_DIR = REPO_ROOT / "model"

FLOWS: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "anchor_run_only": (None, ("run",)),
    "anchor_train_run": (None, ("train", "run")),
    "b_train_run": (S.MODE_TRAIN, ("train", "run")),
    "b_run_only": (S.MODE_TRAIN, ("run",)),
    "c_train_run": (S.MODE_FOLDER, ("train", "run")),
    "c_run_only": (S.MODE_FOLDER, ("run",)),
    # the registered folder used directly as the model folder, flag unset (plain run_model.py inference)
    "folder_run_only": (None, ("run",)),
}


def pick_records(n: int, seed: int = 0) -> list[str]:
    """A fixed mix: CODE-15% exam-level positives, CODE-15% exams whose any_positive and header
    labels disagree, CODE-15% negatives, SaMi-Trop and PTB-XL (proportions 10/5/45/20/20 %)."""
    import pandas as pd

    m = pd.read_parquet(METADATA, columns=["record", "source", "label_exam_level", "label_any_positive"])
    rng = np.random.default_rng(seed)
    code = m[m.source == "CODE-15%"]
    groups = [
        (code[code.label_exam_level == 1], 0.10),
        (code[(code.label_exam_level == 0) & (code.label_any_positive == 1)], 0.05),
        (code[code.label_any_positive == 0], 0.45),
        (m[m.source == "SaMi-Trop"], 0.20),
        (m[m.source == "PTB-XL"], 0.20),
    ]
    out: list[str] = []
    for frame, frac in groups:
        k = int(round(frac * n))
        out += sorted(rng.choice(frame.record.to_numpy(), size=k, replace=False).tolist())
    return out[:n]


def copy_records(records: list[str], dst: Path) -> None:
    for r in records:
        (dst / r).parent.mkdir(parents=True, exist_ok=True)
        for ext in (".hea", ".dat"):
            shutil.copy(WFDB / f"{r}{ext}", dst / f"{r}{ext}")


def make_registered(dst: Path, source: Path = MODEL_DIR) -> None:
    """Copy the pinned files of ``source`` (read-only, like the image's /challenge/registered_model)."""
    dst.mkdir(parents=True)
    names = list(S.load_pins()["files"])
    for name in names:
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / name, dst / name)
        os.chmod(dst / name, stat.S_IRUSR | stat.S_IRGRP)
    for d in sorted({(dst / n).parent for n in names}, key=lambda p: -len(p.parts)):
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)


def _tail(text: str, n: int = 6) -> list[str]:
    lines = [l for l in text.splitlines() if l.strip() and "Warning" not in l and "warn(" not in l]
    return lines[-n:]


def run_flow(name: str, out: Path, data: Path, registered: Path, workers: int, threads: int,
             preds: Path = PREDS) -> dict[str, Any]:
    mode, steps = FLOWS[name]
    flow_dir = out / name
    if flow_dir.exists():
        shutil.rmtree(flow_dir)
    model, outputs, extra = flow_dir / "model", flow_dir / "outputs", flow_dir / "extra"
    model.mkdir(parents=True)  # the fresh mount: exists, empty
    if name == "folder_run_only":  # the exported folder itself is the model folder
        for p in sorted(registered.rglob("*")):
            if p.is_file():
                (model / p.relative_to(registered)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, model / p.relative_to(registered))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(flow_dir / "mpl"), WANDB_MODE="disabled",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), SBN_EXTRA_OUTPUT_DIR=str(extra),
               SBN_REGISTERED_MODEL_DIR=str(registered), SBN_TRAIN_WORKERS=str(workers),
               SBN_FEATURE_TMPDIR=str(flow_dir))
    env.pop(S.MODE_ENV, None)
    if mode is not None:
        env[S.MODE_ENV] = mode
    res: dict[str, Any] = {"flow": name, "SBN_SUBMISSION_MODE": mode, "steps": {}}
    cmds = {"train": [sys.executable, str(REPO_ROOT / "train_model.py"), "-d", str(data), "-m", str(model), "-v"],
            "run": [sys.executable, str(REPO_ROOT / "run_model.py"), "-d", str(data), "-m", str(model),
                    "-o", str(outputs)]}
    for step in steps:
        t0 = time.time()
        proc = subprocess.run(cmds[step], cwd=flow_dir, env=env, capture_output=True, text=True, timeout=7200)
        (flow_dir / f"{step}.stdout").write_text(proc.stdout)
        (flow_dir / f"{step}.stderr").write_text(proc.stderr)
        res["steps"][step] = {"returncode": proc.returncode, "seconds": round(time.time() - t0, 1),
                              "stderr_tail": _tail(proc.stderr) if proc.returncode else
                              [l for l in proc.stderr.splitlines() if "[" + S.MODE_FOLDER + "]" in l
                               or "[" + S.MODE_TRAIN + "]" in l or "WARNING" in l][:4]}
        if proc.returncode != 0:
            break
    res["model_folder_after"] = sorted(p.name for p in model.iterdir())
    res["scored"] = describe_scored(model, extra, data, registered, preds)
    return res


def scored_logit(row: dict[str, Any], manifest: dict[str, Any]) -> float:
    """The logit behind one dumped record's harness output: the manifest's k-slot ``output`` combination
    (``output_logit``, S4C_IMPROVE.md B4) when the manifest declares one, else its output slot's logit."""
    v = row.get("output_logit") if manifest.get("output") is not None else row["logits"][manifest["output_slot"]]
    return float("nan") if v is None else float(v)


def describe_scored(model: Path, extra: Path, data: Path, registered: Path, preds: Path = PREDS) -> dict[str, Any]:
    import pandas as pd

    dump = extra / EXTRA_OUTPUT_FILE
    if not dump.is_file():
        return {"model": "none (run_model.py did not score any record)"}
    rows = [json.loads(l) for l in dump.read_text().splitlines()]
    folder = model if (model / MANIFEST_NAME).is_file() else registered
    manifest = json.loads((folder / MANIFEST_NAME).read_text())
    logits = {str(Path(r["record"]).relative_to(data)): scored_logit(r, manifest) for r in rows}
    pins = S.load_pins()["files"]
    try:
        S.verify_registered_folder(folder, check_encoder=False)
        is_registered_bytes = True
    except S.RegisteredModelError:
        is_registered_bytes = False
    reg = pd.read_parquet(preds, columns=["record", "score"]).set_index("record")["score"]
    recs = sorted(logits)
    got = np.array([logits[r] for r in recs], dtype=float)
    d_reg = np.abs(got - reg.loc[recs].to_numpy())
    info: dict[str, Any] = {
        "n_scored": len(recs),
        "loaded_from": "model folder (-m)" if folder == model else "registered folder (fallback)",
        "manifest_sha256_matches_pin": S.sha256_file(folder / MANIFEST_NAME) == pins[MANIFEST_NAME],
        "folder_matches_all_pins": is_registered_bytes,
        "threshold_logit": manifest["binarization"]["threshold_logit"],
        "max_abs_logit_diff_vs_registered_scores": float(d_reg.max()),
    }
    fit = model / S.FIT_DIR_NAME
    if (fit / "run.json").is_file():
        run = json.loads((fit / "run.json").read_text())
        own = pd.read_parquet(fit / "preds_train_all.parquet").set_index("record")["score"]
        info.update({
            "fit": {k: run[k] for k in ("kind", "label_policy", "label_policy_registered", "n_train", "n_train_pos",
                                        "n_train_pos_by_source", "n_unlabelled_skipped", "n_preprocessing_failed",
                                        "seed", "config_sha", "seconds_features", "seconds_fit")},
            "max_abs_logit_diff_vs_own_fit_scores": float(np.abs(got - own.loc[recs].to_numpy()).max()),
            "pearson_r_vs_registered_scores": float(np.corrcoef(got, reg.loc[recs].to_numpy())[0, 1]),
        })
    if info["folder_matches_all_pins"] and info["max_abs_logit_diff_vs_registered_scores"] < 1e-5:
        info["model"] = "REGISTERED model (pinned bytes; logits equal the registered fit's scores)"
    elif "fit" in info:
        info["model"] = "registered RECIPE refitted on this data folder (new head and threshold)"
    else:
        info["model"] = "other"
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-records", type=int, default=200,
                    help="the recipe's batch is 100 with drop_last, so option (b) needs >= 100 labelled records")
    ap.add_argument("--workers", type=int, default=4, help="preprocessing workers in option (b)'s train step")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--flows", default="all", help=f"comma-separated subset of {list(FLOWS)}")
    ap.add_argument("--registered-dir", type=Path, default=MODEL_DIR,
                    help="the exported folder to stand in for /challenge/registered_model (default model/)")
    ap.add_argument("--pins", type=Path, default=None,
                    help=f"pins file for it (sets {S.PINS_ENV}; default {S.PINS_PATH.relative_to(REPO_ROOT)})")
    ap.add_argument("--preds", type=Path, default=PREDS,
                    help="the fit's in-sample scores the logits are compared with (default registration-v1's)")
    a = ap.parse_args(argv)
    flows = list(FLOWS) if a.flows == "all" else [f.strip() for f in a.flows.split(",") if f.strip()]
    if a.pins is not None:
        os.environ[S.PINS_ENV] = str(a.pins.resolve())  # this process and every flow's subprocesses
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    data, registered = out / "data", out / "registered_model"
    records = pick_records(a.n_records)
    if not data.exists():
        copy_records(records, data)
    if not registered.exists():
        make_registered(registered, a.registered_dir)
    summary = {"n_records": len(records), "records_by_prefix": {}, "flows": []}
    for r in records:
        k = r.split("/")[0]
        summary["records_by_prefix"][k] = summary["records_by_prefix"].get(k, 0) + 1
    for name in flows:
        print(f"== {name}", flush=True)
        res = run_flow(name, out, data, registered, a.workers, a.threads, a.preds)
        print(json.dumps(res, indent=2), flush=True)
        summary["flows"].append(res)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
