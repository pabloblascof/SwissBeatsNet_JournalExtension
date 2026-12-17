"""Stage 3 baselines (PLAN.md S3.1-S3.3): prior art the anchor is compared against.

* :mod:`src.baselines.run_baseline` -- the runner. Same world, splits, label
  policy, leakage guard, battery and registry road as :mod:`src.run`, with a
  classical model in place of the head fit. Baselines: ``random`` (S3.1),
  ``demographics`` / ``demographics_plus_labels`` (S3.2), ``classical_gbm``
  (S3.3).
* :mod:`src.baselines.features_classical` -- the hand-crafted feature cache
  (HRV, intervals, per-lead moments and band powers) that ``classical_gbm``
  reads.

Registry rows carry ``model = baseline_<name>``, ``objective = supervised``
(``none`` for random), ``beta = null`` and ``notes = task=S3.x
policy=<label_policy>`` (ARCHITECTURE.md, Notes convention).
"""

BASELINES = ("random", "demographics", "demographics_plus_labels", "classical_gbm")

#: PLAN.md task ID per baseline, written into every registry row's notes.
TASK_BY_BASELINE = {
    "random": "S3.1",
    "demographics": "S3.2",
    "demographics_plus_labels": "S3.2",
    "classical_gbm": "S3.3",
}

__all__ = ["BASELINES", "TASK_BY_BASELINE"]
