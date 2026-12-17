"""Ingest the organisers' published 2025 leaderboard into the registry (DECISIONS.md D-044).

Source: https://moody-challenge.physionet.org/2025/results/challenge_2025_results.tsv,
kept at ``data/external/challenge_2025_results.tsv`` (not committed; its sha256 is
written into every row's ``notes`` and ``config_sha``). One row per (team, cohort,
metric) for the Challenge score, AUROC and AUPRC of the REDS-II validation set and
the three test cohorts, plus the ranked test score. Accuracy and F-measure are not
ingested (D-036). Rows are external single-run numbers: no CI, ``seed`` 0,
``objective`` ``external_published``, ``notes`` ``task=external_published ...``;
they reach tables only through ``paper_ready(..., include_external=True)``.

Idempotent: teams whose rows exist already are skipped.

::

    python -m scripts.paper.ingest_published [--tsv PATH] [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import registry as R  # noqa: E402

URL = "https://moody-challenge.physionet.org/2025/results/challenge_2025_results.tsv"
DEFAULT_TSV = REPO_ROOT / "data" / "external" / "challenge_2025_results.tsv"
OBJECTIVE = "external_published"
#: (column cohort label, split, eval_set)
COHORTS = (
    ("REDS-II validation set", "external_validation", "REDS-II"),
    ("REDS-II test set", "external_test", "REDS-II"),
    ("SaMi-Trop 3 test set", "external_test", "SaMi-Trop_3"),
    ("ELSA-Brasil test set", "external_test", "ELSA-Brasil"),
)
METRICS = (("Challenge score", "tpr_at_5"), ("AUROC", "auroc"), ("AUPRC", "auprc"))


def slug(team: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", team).strip("_")


def rows_from_tsv(tsv: Path, *, git_sha: str, timestamp: str) -> list[dict]:
    data = tsv.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    out: list[dict] = []
    for rec in csv.DictReader(data.decode("utf-8").splitlines(), delimiter="\t"):
        team, sub = rec["Team Name"].strip(), rec["Challenge Submission ID"].strip()
        rank = rec["Rank"].strip()
        base = dict(run_id=f"published_{sub}", git_sha=git_sha, config_sha=digest, seed=0,
                    model=f"published_{slug(team)}", objective=OBJECTIVE, provisional=False, timestamp=timestamp)
        notes = (f"task={OBJECTIVE} source={URL} sha256={digest} team={team} submission={sub} "
                 f"rank={rank or 'unranked'} single published value, no CI (D-044)")

        def add(split: str, eval_set: str, metric: str, raw: str) -> None:
            raw = (raw or "").strip()
            try:
                value = float(raw)
            except ValueError:
                return  # blank or non-numeric cell: nothing published
            out.append(dict(base, split=split, eval_set=eval_set, metric=metric, value=value, notes=notes))

        add("external_test", "ranked_test_score", "tpr_at_5", rec.get("Challenge score (test set)", ""))
        for label, split, eval_set in COHORTS:
            for col, metric in METRICS:
                add(split, eval_set, metric, rec.get(f"{col} ({label})", ""))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    ap.add_argument("--registry", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rows = rows_from_tsv(a.tsv, git_sha=R.git_sha(), timestamp=R.utc_now())
    have = {r["run_id"] for r in R.read(a.registry) if r.get("objective") == OBJECTIVE}
    new = [r for r in rows if r["run_id"] not in have]
    print(f"[ingest_published] {len(rows)} rows from {a.tsv.name}; {len(new)} new "
          f"({len({r['run_id'] for r in new})} submissions)")
    if not a.dry_run:
        for r in new:
            R.append(r, a.registry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
