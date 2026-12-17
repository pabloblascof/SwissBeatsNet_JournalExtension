"""Ingest the organisers' score email for a focus-issue entry into the registry (S7.5, D-103).

Source: the organisers' email for one focus-issue entry, kept verbatim at
``data/external/focus_issue_<ID>_email.txt`` (gitignored like the rest of
``data/external``; its sha256 goes into every row's ``notes`` and ``config_sha``).
One row per (cohort, metric) for the Challenge score (TPR@5%), AUROC and AUPRC of
the REDS-II validation set and the three test cohorts. As in
``ingest_published.py`` (D-036), accuracy and F-measure are not ingested; they
remain in the email.

Rows are a single external run: no CI, ``seed`` 0, ``notes`` ``task=S7.5 ...``.
They are exempt from rule 5 by D-043/D-044 and reach the paper only through
``paper_ready(..., include_external=True)``. The three-cohort mean is not a row;
the email does not state it, so macros derive it from the three test rows.

Idempotent: a run_id already in the registry is skipped.

::

    python -m scripts.paper.ingest_heldout --email data/external/focus_issue_F32_email.txt \
        --model registered_model_v2c --objective mse_align [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import registry as R  # noqa: E402

TASK = "S7.5"
#: email row label -> (split, eval_set); eval_set names match ingest_published.COHORTS
COHORTS = {
    "validation": ("external_validation", "REDS-II"),
    "test-reds-ii": ("external_test", "REDS-II"),
    "test-samitrop-iii": ("external_test", "SaMi-Trop_3"),
    "test-elsa-brasil": ("external_test", "ELSA-Brasil"),
}
#: email column -> registry metric (None: kept in the email, not ingested; D-036)
COLUMNS = (("Challenge score", "tpr_at_5"), ("AUROC", "auroc"), ("AUPRC", "auprc"),
           ("Accuracy", None), ("F-measure", None))
_FIELD = re.compile(r"^\[(?P<key>[^\]]+)\]:\s*(?P<val>.+?)\s*$")


class EmailFormatError(ValueError):
    pass


def parse_email(text: str) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """Return (header fields, {cohort label: {column: value}}). Raises on anything unexpected."""
    fields: dict[str, str] = {}
    scores: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        m = _FIELD.match(line.strip())
        if m:
            fields[m["key"].strip()] = m["val"]
            continue
        parts = line.split()
        if parts and parts[0] in COHORTS:
            if len(parts) != 1 + len(COLUMNS):
                raise EmailFormatError(f"row {parts[0]!r} has {len(parts) - 1} values, expected {len(COLUMNS)}")
            if parts[0] in scores:
                raise EmailFormatError(f"row {parts[0]!r} appears twice")
            scores[parts[0]] = {c: float(v) for (c, _), v in zip(COLUMNS, parts[1:])}
    missing = set(COHORTS) - set(scores)
    if missing:
        raise EmailFormatError(f"rows missing: {sorted(missing)}")
    for key in ("submission ID", "commit"):
        if key not in fields:
            raise EmailFormatError(f"header field [{key}] missing")
    return fields, scores


def rows_from_email(path: Path, *, model: str, objective: str, git_sha: str, timestamp: str) -> list[dict]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    fields, scores = parse_email(data.decode("utf-8"))
    sub, commit = fields["submission ID"], fields["commit"]
    base = dict(run_id=f"heldout_{sub}", git_sha=git_sha, config_sha=digest, seed=0, model=model,
                objective=objective, provisional=False, timestamp=timestamp)
    notes = (f"task={TASK} source={path.name} sha256={digest} submission={sub} commit={commit} "
             f"timestamp_et={fields.get('timestamp', '?')!s} single organiser-scored run, no CI (D-043, D-103)")
    out = []
    for label, (split, eval_set) in COHORTS.items():
        for col, metric in COLUMNS:
            if metric is None:
                continue
            out.append(dict(base, split=split, eval_set=eval_set, metric=metric,
                            value=scores[label][col], notes=notes))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--objective", required=True)
    ap.add_argument("--registry", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rows = rows_from_email(a.email, model=a.model, objective=a.objective, git_sha=R.git_sha(),
                           timestamp=R.utc_now())
    have = {r["run_id"] for r in R.read(a.registry) if R.is_external(r)}
    new = [r for r in rows if r["run_id"] not in have]
    print(f"[ingest_heldout] {len(rows)} rows from {a.email.name}; {len(new)} new")
    for r in rows:
        print(f"  {r['split']:20s} {r['eval_set']:12s} {r['metric']:9s} {r['value']:.3f}")
    if not a.dry_run:
        for r in new:
            R.append(r, a.registry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
