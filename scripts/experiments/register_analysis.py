"""S9 -- register analysis statistics in ``results/registry.jsonl``.

The S9 streams (data description, distribution shift, bias, label schemes,
model-feature analyses) produce numbers that may enter the manuscript, so
they must be registry rows (project rule 1). This module is the one road
for them: every value is computed by :mod:`src.eval.metrics` (the
descriptive statistics ``count``, ``share``, ``mean``, ``sd``, ``median``,
``q<percent>``, or an existing metric such as ``auroc``), and every row is
appended through :func:`src.eval.report.register_scalar`, hence
:func:`src.eval.registry.append` and its schema validation.

Row identity (fixed by the S9 plan)::

    run_id      analysis_<stream>_<name>          one analysis = one producing script run
    eval_set    S9.<stream>:<key>                 e.g. S9.data:age_mean_CODE-15%
    metric      count | share | mean | sd | median | q<pct> | auroc | ...
    model       "dataset" (a corpus statistic) or the encoder id (a statistic of its features)
    objective   "none";  beta  omitted (null)
    split       "all", or the fold split (outer_fold_<k>, ...)
    seed        0 (or the probe seed, for a model-feature statistic with several)
    config_sha  sha256 of {"script": <repo-relative path>, "params": <the script's parameters>}
    provisional false (true for an exploratory statistic that must never reach the paper)
    notes       task=S9.<stream> source=<script>; <how the value and its interval were made>

Idempotent: a statistic whose (run_id, model, split, seed, eval_set, metric,
config_sha) is already in the registry is skipped, so re-running a script
appends nothing. Changing a parameter changes ``config_sha`` and appends a
new set; :func:`src.eval.registry.paper_ready` (``include_analysis=True``)
and :func:`lookup` read only the newest one.

Intervals. Every statistic except ``count`` gets a 1000x percentile
bootstrap interval by default (rule 5): records are resampled, or whole
groups when ``groups=`` is given (patients: CODE-15% has several exams per
patient, and D-052 (c) found record-level intervals about a third too
narrow). A census ``count`` of a fixed corpus is exact and has no interval.

Citability. A corpus statistic (``model="dataset"``) has no training seed;
``paper_ready(..., include_analysis=True)`` admits it as a named rule-5
exemption (see its docstring; it needs a DECISIONS.md entry before a paper
generator uses it). A statistic of a model's features is an ordinary row:
>= 3 seeds with intervals, or it stays out of the paper.

Library::

    from scripts.experiments.register_analysis import Analysis

    an = Analysis("data", "demographics", script=__file__,
                  params={"metadata": "data/cache/metadata.parquet"})
    for source, df in meta.groupby("source"):
        an.describe(f"n_records_{source}", "count", df["record"])
        an.describe(f"age_mean_{source}", "mean", df["age"], groups=df["patient_key"])
        an.describe(f"female_share_{source}", "share", df["sex"] == "Female", groups=df["patient_key"])
    an.metric("age_only_auroc_CODE-15%", "auroc", labels=y, scores=age)   # (label, score) metrics
    an.scalar("source_probe_bacc", "balanced_accuracy", value=v, ci=(lo, hi), n_total=n,
              model="own_mc_mse_per_lead_b1_f1_s0", split="outer_fold_1")
    an.write_json(OUT / "demographics.json")   # the output file a note cites
    an.report()

    lookup("S9.data:age_mean_CODE-15%", "mean")   # newest matching row, or None

CLI::

    python -m scripts.experiments.register_analysis from-json OUT/demographics.json [--dry-run]
    python -m scripts.experiments.register_analysis list [--stream data] [--metric mean]
    python -m scripts.experiments.register_analysis lookup "S9.data:age_mean_CODE-15%" mean

``from-json`` registers a statistics file written by :meth:`Analysis.write_json`
(for example on a worker, then registered by one writer). There is
deliberately no command that registers a value typed on the command line:
every value has a script and an output file behind it (rule 2).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval import metrics as M  # noqa: E402
from src.eval import registry as R  # noqa: E402
from src.eval import report as REP  # noqa: E402

TASK_PREFIX = "S9"
RUN_ID_PREFIX = "analysis_"
OBJECTIVE = "none"
DATASET_MODEL = R.ANALYSIS_DATASET_MODEL

#: Metrics registered from (labels, scores) through :func:`src.eval.report.metric_with_ci`.
LABEL_SCORE_METRICS = tuple(REP.METRIC_FNS)
#: Registry names of existing metrics whose value the caller computes through
#: :mod:`src.eval.metrics` and passes to :meth:`Analysis.scalar` (with its interval).
SCALAR_METRICS = frozenset({
    "auroc", "auprc", "tpr_at_5", "prevalence_top5", "nnt", "balanced_accuracy", "accuracy",
    "f_measure", "delta_tpr_at_5", "delta_auroc", "brier", "ece",
    *M.RANK_CORRELATIONS,  # spearman, kendall (S9.warrant)
})

_STREAM = re.compile(r"^[a-z][a-z0-9_]*$")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_KEY = re.compile(r"^[^\s:]+$")
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
_SPLIT = re.compile(r"^[a-z0-9_]+$")


# --------------------------------------------------------------------------
# Identity helpers
# --------------------------------------------------------------------------


def normalise_stream(stream: str) -> str:
    """``"data"`` and ``"S9.data"`` both name the stream ``data``."""
    s = str(stream)
    if s.startswith(f"{TASK_PREFIX}."):
        s = s[len(TASK_PREFIX) + 1:]
    if not _STREAM.match(s):
        raise ValueError(f"stream must match {_STREAM.pattern} (optionally prefixed 'S9.'), got {stream!r}")
    return s


def script_relpath(script: str | Path) -> str:
    """Repo-relative POSIX path of the producing script (absolute if outside the repo)."""
    p = Path(script).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    raise TypeError(f"params must be JSON-serialisable; got {type(obj).__name__}: {obj!r}")


def config_sha(script: str | Path, params: Optional[dict[str, Any]] = None) -> str:
    """sha256 of the canonical JSON ``{"script": <repo-relative path>, "params": params}``."""
    payload = {"script": script_relpath(script), "params": _jsonable(params or {})}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_id_for(stream: str, name: str) -> str:
    return f"{RUN_ID_PREFIX}{normalise_stream(stream)}_{name}"


def eval_set_for(stream: str, key: str) -> str:
    return f"{TASK_PREFIX}.{normalise_stream(stream)}:{key}"


def known_metric(metric: str) -> bool:
    """A descriptive statistic, a (label, score) metric, or an established registry metric."""
    return M.is_descriptive_metric(metric) or metric in LABEL_SCORE_METRICS or metric in SCALAR_METRICS


def _identity(row: dict[str, Any]) -> tuple:
    return (row["run_id"], row["model"], row["split"], int(row["seed"]), row["eval_set"], row["metric"],
            row["config_sha"])


def existing_identities(registry_path: Optional[Path] = None) -> set[tuple]:
    """Identities of the analysis rows already registered (fast scan, no validation)."""
    path = Path(registry_path or R.REGISTRY_PATH)
    out: set[tuple] = set()
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if RUN_ID_PREFIX not in line:
                continue
            row = json.loads(line)
            if str(row.get("run_id", "")).startswith(RUN_ID_PREFIX):
                out.add(_identity(row))
    return out


@contextmanager
def registry_lock(registry_path: Optional[Path] = None):
    """Exclusive advisory lock (``flock``) on the registry file while one row is appended.

    Several S9 streams may register at once; the lock keeps their lines whole
    and in order. It is taken on the registry file itself, so no lock file
    appears in ``results/``.
    """
    path = Path(registry_path or R.REGISTRY_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _n_present(values) -> int:
    s = values if isinstance(values, pd.Series) else pd.Series(np.ravel(np.asarray(values, dtype=object)))
    return int(s.notna().sum())


def _n_entries(values) -> int:
    return int(len(values)) if hasattr(values, "__len__") else int(np.size(values))


# --------------------------------------------------------------------------
# The analysis object
# --------------------------------------------------------------------------


class Analysis:
    """One producing script run of one S9 stream: computes, registers and records statistics.

    ``stream`` -- the S9 stream (``"data"`` or ``"S9.data"``); ``name`` -- the
    analysis (``run_id`` = ``analysis_<stream>_<name>``); ``script`` -- the
    producing script (pass ``__file__``); ``params`` -- the script's relevant
    parameters (JSON-serialisable; hashed into ``config_sha``). ``model``,
    ``split`` and ``seed`` are defaults every call may override. ``dry_run``
    computes and records but appends nothing. ``registry_path`` is for tests.
    """

    def __init__(
        self,
        stream: str,
        name: str,
        *,
        script: str | Path,
        params: Optional[dict[str, Any]] = None,
        model: str = DATASET_MODEL,
        split: str = "all",
        seed: int = 0,
        provisional: bool = False,
        n_bootstrap: int = M.N_BOOTSTRAP,
        bootstrap_seed: int = 0,
        registry_path: Optional[Path] = None,
        dry_run: bool = False,
        git_sha: Optional[str] = None,
    ) -> None:
        self.stream = normalise_stream(stream)
        if not _NAME.match(str(name)):
            raise ValueError(f"analysis name must match {_NAME.pattern}, got {name!r}")
        self.name = str(name)
        self.script = script_relpath(script)
        self.params = _jsonable(params or {})
        self.config_sha = config_sha(script, self.params)
        self.run_id = run_id_for(self.stream, self.name)
        self.task = f"{TASK_PREFIX}.{self.stream}"
        self.model = self._check_model(model)
        self.split = self._check_split(split)
        self.seed = int(seed)
        self.provisional = bool(provisional)
        self.n_bootstrap = int(n_bootstrap)
        self.bootstrap_seed = int(bootstrap_seed)
        self.registry_path = Path(registry_path) if registry_path is not None else None
        self.dry_run = bool(dry_run)
        # one git call per analysis, not two per row (registry.append's default)
        self.git_sha = git_sha if git_sha is not None else R.git_sha()
        self.records: list[dict[str, Any]] = []
        self._existing: Optional[set[tuple]] = None

    # -- validation -------------------------------------------------------

    @staticmethod
    def _check_model(model: str) -> str:
        if not _MODEL.match(str(model)):
            raise ValueError(f"model must be 'dataset' or an encoder id matching {_MODEL.pattern}, got {model!r}")
        return str(model)

    @staticmethod
    def _check_split(split: str) -> str:
        if not _SPLIT.match(str(split)):
            raise ValueError(f"split must be 'all' or a fold split such as 'outer_fold_1', got {split!r}")
        return str(split)

    @staticmethod
    def _check_key(key: str) -> str:
        if not _KEY.match(str(key)):
            raise ValueError(f"statistic key must contain no whitespace and no ':', got {key!r}")
        return str(key)

    @property
    def notes_prefix(self) -> str:
        return f"task={self.task} source={self.script}"

    def eval_set(self, key: str) -> str:
        return eval_set_for(self.stream, self._check_key(key))

    # -- registration -----------------------------------------------------

    def _seen(self) -> set[tuple]:
        if self._existing is None:
            self._existing = existing_identities(self.registry_path)
        return self._existing

    def _register(
        self,
        key: str,
        metric: str,
        value: float,
        ci: Optional[tuple[float, float]],
        *,
        n_pos: Optional[int],
        n_total: Optional[int],
        detail: Optional[str],
        model: Optional[str],
        split: Optional[str],
        seed: Optional[int],
    ) -> dict[str, Any]:
        if not known_metric(metric):
            raise ValueError(
                f"unknown metric {metric!r}: use a descriptive statistic (count, share, mean, sd, median, "
                f"q<pct>), one of {LABEL_SCORE_METRICS}, or one of {sorted(SCALAR_METRICS)}; a new statistic "
                "is added to src/eval/metrics.py first"
            )
        model = self._check_model(model or self.model)
        split = self._check_split(split or self.split)
        seed = self.seed if seed is None else int(seed)
        eval_set = self.eval_set(key)
        lo, hi = (float("nan"), float("nan")) if ci is None else (float(ci[0]), float(ci[1]))
        rec: dict[str, Any] = dict(
            key=key, eval_set=eval_set, metric=metric, value=_num(value), ci_low=_num(lo), ci_high=_num(hi),
            n_pos=n_pos, n_total=n_total, notes=detail, model=model, split=split, seed=seed,
        )
        identity = (self.run_id, model, split, seed, eval_set, metric, self.config_sha)
        if not (isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))):
            rec["status"] = "non-finite"
        elif identity in self._seen():
            rec["status"] = "skipped"
        elif self.dry_run:
            rec["status"] = "dry-run"
        else:
            result = REP.ScalarResult(metric=metric, value=float(value), ci_low=lo, ci_high=hi,
                                      n_pos=n_pos, n_total=n_total, notes=detail)
            with registry_lock(self.registry_path):
                row = REP.register_scalar(
                    self.run_id, model, OBJECTIVE, None, split, seed, self.config_sha, eval_set, result,
                    provisional=self.provisional, notes=self.notes_prefix,
                    registry_path=self.registry_path, git_sha=self.git_sha,
                )
            rec["status"] = "written" if row is not None else "non-finite"
            if row is not None:
                self._seen().add(identity)
                rec["ci_low"], rec["ci_high"] = _num(row.get("ci_low")), _num(row.get("ci_high"))
        self.records.append(rec)
        return rec

    def describe(
        self,
        key: str,
        metric: str,
        values,
        *,
        groups=None,
        groups_name: str = "patients",
        n_bootstrap: Optional[int] = None,
        notes: Optional[str] = None,
        model: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """A descriptive statistic of ``values`` (``count``, ``share``, ``mean``, ``sd``, ``median``, ``q<pct>``).

        The value is :func:`src.eval.metrics.descriptive_metric` (``metric``)
        of ``values``; the interval is :func:`src.eval.metrics.bootstrap_stat`
        (``n_bootstrap`` replicates, default 1000; over ``groups`` when
        given). ``count`` gets no interval. Returns the record (with
        ``status`` written / skipped / dry-run / non-finite).
        """
        if not M.is_descriptive_metric(metric):
            raise ValueError(f"describe() takes a descriptive metric, got {metric!r}; use metric() or scalar()")
        fn = M.descriptive_metric(metric)
        value = fn(values)
        n_entries, n_present = _n_entries(values), _n_present(values)
        missing = n_entries - n_present
        parts = [f"stat={metric}"]
        n_pos: Optional[int] = None
        if metric == "count":
            boolean = M._is_boolean(values)
            n_total = n_present if boolean else n_entries
            if boolean:
                n_pos = int(value)
                parts.append("count of True entries")
            else:
                parts.append("count of non-missing entries")
            ci = None
            parts.append("exact (census count, no interval)")
        else:
            n_total = n_present
            if metric == "share":
                n_pos = int(round(float(value) * n_present)) if math.isfinite(float(value)) else None
            nb = self.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
            if nb > 0 and math.isfinite(float(value)):
                iv = M.bootstrap_stat(fn, values, groups=groups, n_bootstrap=nb, seed=self.bootstrap_seed)
                ci = (iv.ci_low, iv.ci_high) if math.isfinite(iv.ci_low) and math.isfinite(iv.ci_high) else None
                if groups is not None:
                    n_groups = int(pd.Series(np.ravel(np.asarray(groups, dtype=object))).nunique())
                    parts.append(f"ci={nb}x percentile bootstrap over {groups_name} (n_groups={n_groups})")
                else:
                    parts.append(f"ci={nb}x percentile bootstrap over records")
            else:
                ci = None
                parts.append("no interval")
        if missing:
            parts.append(f"missing={missing} of {n_entries} dropped")
        if notes:
            parts.append(notes)
        return self._register(key, metric, value, ci, n_pos=n_pos, n_total=n_total, detail="; ".join(parts),
                              model=model, split=split, seed=seed)

    def metric(
        self,
        key: str,
        metric: str,
        labels: Sequence[float],
        scores: Sequence[float],
        *,
        n_bootstrap: Optional[int] = None,
        notes: Optional[str] = None,
        model: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
        point_permutations: int = 10**4,
        n_jobs: int = 1,
    ) -> dict[str, Any]:
        """A (label, score) metric (``auroc``, ``auprc``, ``tpr_at_5``, ``prevalence_top5``, ``nnt``).

        Point estimate and label-stratified bootstrap interval come from
        :func:`src.eval.report.metric_with_ci` -- the same path as every
        model row. Labels must be binary 0/1.
        """
        if metric not in LABEL_SCORE_METRICS:
            raise ValueError(f"metric() takes one of {LABEL_SCORE_METRICS}, got {metric!r}")
        y = np.asarray(labels, dtype=np.float64)
        s = np.asarray(scores, dtype=np.float64)
        if y.shape != s.shape:
            raise ValueError(f"shape mismatch: {y.shape} vs {s.shape}")
        if np.isnan(y).any() or np.isnan(s).any():
            raise ValueError("labels and scores must have no NaN; drop the records first and say so in notes")
        if not np.isin(y, (0.0, 1.0)).all():
            raise ValueError("labels must be binary 0/1")
        n_pos, n_total = int(y.sum()), int(y.size)
        if n_pos in (0, n_total):
            raise ValueError(f"single-class frame (n_pos={n_pos}, n={n_total}); {metric} is undefined")
        nb = self.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
        iv, ci_note = REP.metric_with_ci(metric, y, s, n_bootstrap=nb, seed=self.bootstrap_seed,
                                         point_permutations=point_permutations, n_jobs=n_jobs)
        ci = (iv.ci_low, iv.ci_high) if nb > 0 and math.isfinite(iv.ci_low) and math.isfinite(iv.ci_high) else None
        parts = [f"stat={metric}", f"ci={nb}x label-stratified bootstrap over records" if ci else "no interval"]
        parts += [p for p in (ci_note, notes) if p]
        return self._register(key, metric, iv.value, ci, n_pos=n_pos, n_total=n_total, detail="; ".join(parts),
                              model=model, split=split, seed=seed)

    def scalar(
        self,
        key: str,
        metric: str,
        value: float,
        *,
        ci: Optional[tuple[float, float]] = None,
        n_pos: Optional[int] = None,
        n_total: Optional[int] = None,
        notes: Optional[str] = None,
        model: Optional[str] = None,
        split: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """A value the caller computed through :mod:`src.eval.metrics` (a probe's
        ``balanced_accuracy``, a paired difference, ...), with its interval.

        Say in ``notes`` how the value and interval were made.
        """
        return self._register(key, metric, value, ci, n_pos=n_pos, n_total=n_total, detail=notes,
                              model=model, split=split, seed=seed)

    # -- output -----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return dict(
            stream=self.stream, task=self.task, name=self.name, run_id=self.run_id, script=self.script,
            params=self.params, config_sha=self.config_sha, model=self.model, split=self.split, seed=self.seed,
            provisional=self.provisional, objective=OBJECTIVE, generated=R.utc_now(),
            stats=[{k: v for k, v in r.items() if k != "status"} for r in self.records],
        )

    def write_json(self, path: str | Path) -> Path:
        """Write every statistic of this analysis (registered or not) to ``path``.

        This is the output file a note cites beside the script, and the
        input of ``register_analysis from-json``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=False, allow_nan=False) + "\n",
                        encoding="utf-8")
        return path

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.records:
            out[r["status"]] = out.get(r["status"], 0) + 1
        return out

    def report(self, file=None) -> dict[str, int]:
        """Print and return the written / skipped / dry-run / non-finite counts."""
        c = self.counts()
        summary = ", ".join(f"{v} {k}" for k, v in sorted(c.items())) or "no statistics"
        print(f"[register_analysis] {self.run_id} (config_sha {self.config_sha[:12]}): {summary}",
              file=file or sys.stdout)
        return c


def _num(x) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


# --------------------------------------------------------------------------
# Reading back
# --------------------------------------------------------------------------


def read_rows(
    *,
    stream: Optional[str] = None,
    eval_set: Optional[str] = None,
    metric: Optional[str] = None,
    model: Optional[str] = None,
    split: Optional[str] = None,
    registry_path: Optional[Path] = None,
    latest: bool = True,
) -> list[dict[str, Any]]:
    """Analysis rows matching the filters (validated through :func:`src.eval.registry.read`).

    With ``latest`` (default), a statistic registered under several
    ``config_sha`` values keeps only the newest set (by timestamp).
    """
    prefix = None if stream is None else f"{TASK_PREFIX}.{normalise_stream(stream)}:"
    rows = []
    for r in R.read(registry_path):
        if not (str(r["run_id"]).startswith(RUN_ID_PREFIX) and R.is_analysis(r)):
            continue
        if prefix is not None and not str(r["eval_set"]).startswith(prefix):
            continue
        if eval_set is not None and r["eval_set"] != eval_set:
            continue
        if metric is not None and r["metric"] != metric:
            continue
        if model is not None and r["model"] != model:
            continue
        if split is not None and r["split"] != split:
            continue
        rows.append(r)
    if not latest:
        return rows
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["run_id"], r["model"], r["split"], r["eval_set"], r["metric"]), []).append(r)
    out = []
    for g in groups.values():
        out.extend(_newest_config(g))
    return out


def _newest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The most recently registered row: by timestamp (second resolution), then file order."""
    return max(enumerate(rows), key=lambda t: (str(t[1]["timestamp"]), t[0]))[1]


def _newest_config(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sha = _newest(group)["config_sha"]
    return [r for r in group if r["config_sha"] == sha]


def lookup(
    eval_set: str,
    metric: str,
    *,
    model: str = DATASET_MODEL,
    split: str = "all",
    seed: Optional[int] = None,
    registry_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    """The newest registered row for one statistic, or ``None``.

    For a figure or table generator: the number it draws is the registry's,
    never recomputed on the fly (rule 1). ``None`` means "not registered":
    draw nothing or a blocked marker, never a fallback value.
    """
    rows = [r for r in read_rows(eval_set=eval_set, metric=metric, model=model, split=split,
                                 registry_path=registry_path)
            if seed is None or int(r["seed"]) == int(seed)]
    if not rows:
        return None
    return _newest(rows)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def register_json(path: str | Path, *, registry_path: Optional[Path] = None, dry_run: bool = False,
                  git_sha: Optional[str] = None) -> Analysis:
    """Register every statistic of a file written by :meth:`Analysis.write_json`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    script = payload["script"]
    script_path = Path(script) if Path(script).is_absolute() else REPO_ROOT / script
    an = Analysis(payload["stream"], payload["name"], script=script_path, params=payload.get("params") or {},
                  model=payload.get("model", DATASET_MODEL), split=payload.get("split", "all"),
                  seed=int(payload.get("seed", 0)), provisional=bool(payload.get("provisional", False)),
                  registry_path=registry_path, dry_run=dry_run, git_sha=git_sha)
    if payload.get("config_sha") and payload["config_sha"] != an.config_sha:
        raise ValueError(f"{path}: config_sha {payload['config_sha'][:12]} does not match script+params "
                         f"({an.config_sha[:12]}); the file was edited or written by another version")
    for s in payload.get("stats", []):
        lo, hi = s.get("ci_low"), s.get("ci_high")
        ci = (lo, hi) if lo is not None and hi is not None else None
        an.scalar(s["key"], s["metric"], s["value"] if s.get("value") is not None else float("nan"), ci=ci,
                  n_pos=s.get("n_pos"), n_total=s.get("n_total"), notes=s.get("notes"),
                  model=s.get("model"), split=s.get("split"), seed=s.get("seed"))
    return an


def _fmt(x) -> str:
    return "" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=None, help="registry path (default results/registry.jsonl)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pj = sub.add_parser("from-json", help="register a statistics file written by Analysis.write_json")
    pj.add_argument("paths", nargs="+", type=Path)
    pj.add_argument("--dry-run", action="store_true")
    pl = sub.add_parser("list", help="list registered analysis rows (newest config only)")
    pl.add_argument("--stream")
    pl.add_argument("--metric")
    pl.add_argument("--model")
    pl.add_argument("--all-configs", action="store_true", help="include superseded config_sha sets")
    pk = sub.add_parser("lookup", help="print the newest row of one statistic as JSON")
    pk.add_argument("eval_set")
    pk.add_argument("metric")
    pk.add_argument("--model", default=DATASET_MODEL)
    pk.add_argument("--split", default="all")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "from-json":
        for p in args.paths:
            register_json(p, registry_path=args.registry, dry_run=args.dry_run).report()
        return 0
    if args.cmd == "list":
        rows = read_rows(stream=args.stream, metric=args.metric, model=args.model, registry_path=args.registry,
                         latest=not args.all_configs)
        for r in sorted(rows, key=lambda r: (r["eval_set"], r["metric"], r["model"], r["split"], r["seed"])):
            ci = f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}]" if r.get("ci_low") is not None else "(no CI)"
            print(f"{r['eval_set']}\t{r['metric']}\t{_fmt(r['value'])}\t{ci}\t{r['model']}\t{r['split']}"
                  f"\tseed={r['seed']}\t{r['run_id']}")
        print(f"{len(rows)} row(s)", file=sys.stderr)
        return 0
    if args.cmd == "lookup":
        row = lookup(args.eval_set, args.metric, model=args.model, split=args.split, registry_path=args.registry)
        if row is None:
            print(f"not registered: {args.eval_set} / {args.metric}", file=sys.stderr)
            return 1
        print(json.dumps(row, indent=1, sort_keys=True))
        return 0
    return 2


__all__ = [
    "Analysis",
    "DATASET_MODEL",
    "LABEL_SCORE_METRICS",
    "SCALAR_METRICS",
    "config_sha",
    "eval_set_for",
    "existing_identities",
    "known_metric",
    "lookup",
    "normalise_stream",
    "read_rows",
    "register_json",
    "registry_lock",
    "run_id_for",
    "script_relpath",
]


if __name__ == "__main__":
    raise SystemExit(main())
