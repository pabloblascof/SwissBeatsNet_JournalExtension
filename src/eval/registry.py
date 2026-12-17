"""Append-only results registry.

Every number that reaches the manuscript must exist as a row here first
(the project rules hard rule 1). Nothing else in the codebase may write to
``results/registry.jsonl`` -- append through :func:`append` so that schema
validation and the append-only guarantee hold in one place.

The schema is fixed in the project rules. Changing it is a decision for DECISIONS.md,
not a refactor.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO_ROOT / "results" / "registry.jsonl"

#: Keys every row must carry.
REQUIRED_FIELDS = (
    "run_id",
    "git_sha",
    "config_sha",
    "seed",
    "model",
    "objective",
    "split",
    "eval_set",
    "metric",
    "value",
    "provisional",
    "timestamp",
)

#: Keys a row may carry in addition to the required ones.
OPTIONAL_FIELDS = (
    "beta",
    "ci_low",
    "ci_high",
    "n_pos",
    "n_total",
    "notes",
)

ALLOWED_FIELDS = frozenset(REQUIRED_FIELDS + OPTIONAL_FIELDS)


class RegistryError(ValueError):
    """A row violates the registry contract."""


@dataclass(frozen=True)
class Row:
    """One (config, seed, eval_set, metric) measurement.

    ``ci_low``/``ci_high`` are the 1000x bootstrap interval. They are optional
    at the schema level because a diagnostic sweep may legitimately record a
    point estimate, but a row without them can never reach the paper: rule 5
    requires >=3 seeds and bootstrap CIs, and :func:`paper_ready` enforces it.
    """

    run_id: str
    git_sha: str
    config_sha: str
    seed: int
    model: str
    objective: str
    split: str
    eval_set: str
    metric: str
    value: float
    provisional: bool
    timestamp: str
    beta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_pos: int | None = None
    n_total: int | None = None
    notes: str | None = None

    def to_json(self) -> dict[str, Any]:
        """Drop unset optional fields so rows stay compact and diffable."""
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None or k in REQUIRED_FIELDS}


def utc_now() -> str:
    """ISO-8601 UTC timestamp, second resolution."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_sha(short: bool = False) -> str:
    """Current commit SHA, or ``"unknown"`` outside a work tree.

    A dirty work tree is flagged with a ``-dirty`` suffix: a result produced
    from uncommitted code is not reproducible from the SHA alone, and silently
    recording the parent commit would misattribute it.

    Dirtiness is measured with ``git status --porcelain``, not
    ``git diff --quiet HEAD``. The latter ignores untracked files, so a tree
    whose entire analysis codebase is untracked would stamp rows with a clean
    SHA -- exactly the state this branch was in while it was being scaffolded.
    """
    try:
        args = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
        sha = subprocess.check_output(
            args, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return f"{sha}-dirty" if status.strip() else sha
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def validate(row: dict[str, Any], *, index: int | None = None) -> None:
    """Raise :class:`RegistryError` if ``row`` violates the contract."""
    where = "" if index is None else f" (line {index})"

    missing = [k for k in REQUIRED_FIELDS if k not in row]
    if missing:
        raise RegistryError(f"missing required field(s) {missing}{where}")

    unknown = sorted(set(row) - ALLOWED_FIELDS)
    if unknown:
        raise RegistryError(
            f"unknown field(s) {unknown}{where}; extend the schema in the project rules "
            "and log the change in DECISIONS.md rather than adding ad-hoc keys"
        )

    if not isinstance(row["seed"], int) or isinstance(row["seed"], bool):
        raise RegistryError(f"seed must be an int, got {row['seed']!r}{where}")
    if not isinstance(row["provisional"], bool):
        raise RegistryError(
            f"provisional must be a bool, got {row['provisional']!r}{where}"
        )
    if not isinstance(row["value"], (int, float)) or isinstance(row["value"], bool):
        raise RegistryError(f"value must be numeric, got {row['value']!r}{where}")

    for key in ("run_id", "git_sha", "config_sha", "model", "objective", "split",
                "eval_set", "metric", "timestamp"):
        if not isinstance(row[key], str) or not row[key]:
            raise RegistryError(f"{key} must be a non-empty string{where}")

    lo, hi = row.get("ci_low"), row.get("ci_high")
    if (lo is None) != (hi is None):
        raise RegistryError(f"ci_low and ci_high must be set together{where}")
    if lo is not None:
        if not lo <= row["value"] <= hi:
            raise RegistryError(
                f"value {row['value']} outside its CI [{lo}, {hi}]{where}"
            )

    try:
        datetime.fromisoformat(row["timestamp"])
    except ValueError as exc:
        raise RegistryError(f"timestamp is not ISO-8601{where}: {exc}") from exc


def append(row: Row | dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Validate and append one row. Returns the row as written.

    Opens with ``"a"`` and never rewrites: the file is append-only by
    construction, not by convention.
    """
    payload = row.to_json() if isinstance(row, Row) else dict(row)
    payload.setdefault("timestamp", utc_now())
    payload.setdefault("git_sha", git_sha())
    validate(payload)

    target = path or REGISTRY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return payload


def read(path: Path | None = None) -> Iterator[dict[str, Any]]:
    """Yield every row, validating as it goes."""
    target = path or REGISTRY_PATH
    if not target.exists():
        return
    with open(target, encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RegistryError(f"line {i} is not valid JSON: {exc}") from exc
            validate(row, index=i)
            yield row


#: Named exemptions from rule 5 (DECISIONS.md D-043/D-044): numbers that are one
#: run by construction and carry no bootstrap CI -- the organisers' published
#: leaderboard and our single-shot external result. They are admitted only when
#: a caller asks for them (``paper_ready(..., include_external=True)``) and never
#: pool with internal runs (their ``objective`` is ``external_published`` or the
#: split names the external cohort run).
#: "literature": published values of other groups, cited with their source (author decision 2026-12-17, D-108).
EXTERNAL_TASKS = ("external_published", "S7.5", "literature")


def is_external(row: dict[str, Any]) -> bool:
    """True for a row filed under one of :data:`EXTERNAL_TASKS` (``task=`` in notes)."""
    notes = row.get("notes") or ""
    return any(f"task={t} " in notes + " " for t in EXTERNAL_TASKS)


#: S9 analysis rows (``scripts/experiments/register_analysis.py``): descriptive
#: and analysis statistics of the training corpora and of model features, filed
#: ``notes`` ``task=S9.<stream> source=<script>``.
ANALYSIS_TASK = "S9"
_ANALYSIS_TAG = re.compile(r"(?:^|\s)task=S9\.[a-z][a-z0-9_]*(?=[\s;]|$)")
#: ``model`` of an analysis row that describes a corpus, not a model.
ANALYSIS_DATASET_MODEL = "dataset"
#: Analysis metrics that are exact by construction (a census count of a fixed
#: corpus has no sampling interval).
EXACT_ANALYSIS_METRICS = frozenset({"count"})


def is_analysis(row: dict[str, Any]) -> bool:
    """True for a row filed under an S9 analysis stream (``task=S9.<stream>`` in notes)."""
    return bool(_ANALYSIS_TAG.search(row.get("notes") or ""))


def _latest_config(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows of the most recently registered ``config_sha`` in ``group``.

    An analysis re-run with changed parameters appends rows under a new
    ``config_sha`` (the registry is append-only); only the newest set may
    be cited, never a mean over both.
    """
    # timestamps have second resolution; file order (append-only) breaks ties
    newest = max(enumerate(group), key=lambda t: (str(t[1]["timestamp"]), t[0]))[1]["config_sha"]
    return [r for r in group if r["config_sha"] == newest]


def paper_ready(
    rows: Iterable[dict[str, Any]],
    *,
    min_seeds: int = 3,
    include_external: bool = False,
    include_analysis: bool = False,
) -> dict[tuple, list[dict[str, Any]]]:
    """Group rows that may be cited in the manuscript.

    A group is (model, objective, beta, split, eval_set, metric). It qualifies
    only if it has ``min_seeds`` distinct seeds, no row marked provisional, and
    a bootstrap CI on every row -- project rules 2 and 5. Everything else is
    silently excluded, because the alternative is a number in a table that no
    run supports. External single-run rows (:data:`EXTERNAL_TASKS`) are
    excluded unless ``include_external`` is set, and then qualify as a named
    exemption (D-044).

    ``include_analysis`` admits a second named exemption, off by default:
    S9 analysis rows that describe a *corpus* (``model ==
    "dataset"``, :func:`is_analysis`). A statistic of a fixed corpus (a
    record count, a mean age) has no training seed, so the >=3-seed rule
    cannot apply; such a group qualifies with one seed when no row is
    provisional and every row carries a bootstrap CI, except
    :data:`EXACT_ANALYSIS_METRICS` (``count``). Only the newest
    ``config_sha`` of a group is returned. Analysis rows about a *model*
    (``model`` = an encoder id) get no exemption: they meet the ordinary
    rule or stay out. This exemption needs a DECISIONS.md entry before a
    paper generator passes ``include_analysis=True``.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["model"],
            row["objective"],
            row.get("beta"),
            row["split"],
            row["eval_set"],
            row["metric"],
        )
        groups.setdefault(key, []).append(row)

    ready = {}
    for key, group in groups.items():
        if any(is_external(r) for r in group):
            # rule-5 exemption, by name only: every row external, none provisional
            if include_external and all(is_external(r) for r in group) and not any(r["provisional"] for r in group):
                ready[key] = group
            continue
        if include_analysis and key[0] == ANALYSIS_DATASET_MODEL and all(is_analysis(r) for r in group):
            # second named exemption (S9): corpus statistics have no seed
            latest = _latest_config(group)
            if any(r["provisional"] for r in latest):
                continue
            if any(r.get("ci_low") is None and r["metric"] not in EXACT_ANALYSIS_METRICS for r in latest):
                continue
            ready[key] = latest
            continue
        if any(r["provisional"] for r in group):
            continue
        if any(r.get("ci_low") is None for r in group):
            continue
        if len({r["seed"] for r in group}) < min_seeds:
            continue
        ready[key] = group
    return ready
