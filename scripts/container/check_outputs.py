"""Verify a harness output folder against its input folder (PLAN.md S7.4).

Usage::

    python -m scripts.container.check_outputs -d <data_folder> -o <output_folder> \\
        [--extra <SBN_EXTRA_OUTPUT_DIR>] [--score]

Checks, for every record ``find_records`` finds in the data folder:

* an output file ``<output_folder>/<record>.txt`` exists;
* its ``# Chagas label:`` parses (via the official ``helper_code.get_label``)
  to 0 or 1;
* its ``# Chagas probability:`` parses (``helper_code.get_probability``) to a
  finite float in ``[0, 1]``.

With ``--extra``, also checks that ``extra_slots.jsonl`` covers every record.
With ``--score`` and labelled headers (public data only), prints the Challenge
score and AUROC through ``src.eval.metrics`` -- the only metric path on this
branch; ``evaluate_model.py`` at the repo root imports the patched helper whose
AUROC is a hardcoded zero (HANDOFF.md section 3).

Exit status 0 when everything passes, 1 otherwise. Output is one JSON summary
line, so the orchestrator and the dry-run script can both consume it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M  # noqa: E402
from src.eval.metrics import OFFICIAL_HELPER, _load_isolated  # noqa: E402

helper = _load_isolated(OFFICIAL_HELPER, "_sbn_official_helper_check_outputs")


def _coverage_keys(rows: dict[str, dict]) -> set[str]:
    """Every path suffix (at a separator) of every row's record path.

    ``JournalModel`` writes the record path exactly as the harness passed it:
    ``test_data/<rec>`` inside the container (``run_model.py -d test_data``),
    an absolute host path in a local run. ``find_records`` yields ``<rec>``
    relative to the data folder, which may be a different absolute path on
    the host than inside the container, so ``relpath`` cannot match them; a
    record is covered when it equals a row path stripped of any leading
    directories.
    """
    keys: set[str] = set()
    for rec in rows:
        norm = os.path.normpath(rec)
        parts = norm.split(os.sep)
        for i in range(len(parts)):
            keys.add(os.sep.join(parts[i:]))
    return keys


def check(data_folder: str, output_folder: str, extra_dir: str | None = None, score: bool = False) -> dict:
    records = helper.find_records(data_folder)
    problems: list[str] = []
    labels_pred: list[int] = []
    probs: list[float] = []
    truth: list[int] = []
    n_missing = 0
    for r in records:
        out_file = os.path.join(output_folder, r + ".txt")
        if not os.path.isfile(out_file):
            n_missing += 1
            problems.append(f"missing output: {r}")
            continue
        text = helper.load_text(out_file)
        lab = helper.get_label(text, allow_missing=True)
        prob = helper.get_probability(text, allow_missing=True)
        if not (isinstance(lab, (int, float)) and lab in (0, 1)):
            problems.append(f"bad label {lab!r}: {r}")
        if not (isinstance(prob, float) and math.isfinite(prob) and 0.0 <= prob <= 1.0):
            problems.append(f"bad probability {prob!r}: {r}")
        labels_pred.append(int(lab) if lab in (0, 1) else 0)
        probs.append(float(prob) if isinstance(prob, float) and math.isfinite(prob) else 0.0)
        if score:
            hdr = helper.load_header(os.path.join(data_folder, r))
            t = helper.get_label(hdr, allow_missing=True)
            truth.append(int(t) if t in (0, 1) else -1)

    summary: dict = {"n_records": len(records), "n_missing": n_missing, "n_problems": len(problems),
                     "ok": not problems and len(records) > 0}
    if records and not n_missing:
        summary["n_positive_labels"] = int(sum(labels_pred))
        summary["fraction_positive_labels"] = float(sum(labels_pred) / len(labels_pred))
        summary["prob_min"], summary["prob_max"] = float(min(probs)), float(max(probs))

    if extra_dir:
        path = os.path.join(extra_dir, "extra_slots.jsonl")
        if not os.path.isfile(path):
            problems.append(f"missing {path}")
        else:
            seen: dict[str, dict] = {}
            with open(path) as f:
                for line in f:
                    row = json.loads(line)
                    seen[row["record"]] = row
            covered = _coverage_keys(seen)
            uncovered = [r for r in records if r not in covered]
            if uncovered:
                problems.append(f"extra_slots.jsonl misses {len(uncovered)} records, e.g. {uncovered[:3]}")
            slots = sorted({k for row in seen.values() for k in row.get("logits", {})})
            summary["extra_slots"] = slots
            summary["extra_rows"] = len(seen)
        summary["n_problems"] = len(problems)
        summary["ok"] = not problems and len(records) > 0

    if score and truth and all(t in (0, 1) for t in truth):
        if len(set(truth)) == 2:
            summary["challenge_score"] = M.challenge_score(truth, probs)
            summary["auroc"] = M.auroc(truth, probs)
            summary["auprc"] = M.auprc(truth, probs)
        else:
            summary["score_note"] = "single-class truth: Challenge score / AUROC undefined"
        summary["n_truth_positive"] = int(sum(truth))
    elif score:
        summary["score_note"] = "headers carry no labels (held-out style); nothing scored"
    summary["problems"] = problems[:20]
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--data_folder", required=True)
    ap.add_argument("-o", "--output_folder", required=True)
    ap.add_argument("--extra", default=None, help="SBN_EXTRA_OUTPUT_DIR of the run, to check slot coverage")
    ap.add_argument("--score", action="store_true", help="score against header labels via src.eval.metrics")
    args = ap.parse_args(argv)
    summary = check(args.data_folder, args.output_folder, args.extra, args.score)
    print(json.dumps(summary))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
