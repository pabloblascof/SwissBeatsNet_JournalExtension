"""Build score-ensemble pseudo-runs as their members land, in priority order and in parallel.

Source: ``docs/journal/S4C_IMPROVE.md`` amendment B4.

``ensemble_runs`` builds one (ensemble, protocol, fold, head seed) at a time, in about 25 minutes. This
scheduler walks a priority list, launches every build whose members have all finished (``run.json``), keeps at
most ``--parallel`` builds running, and repeats until every listed pseudo-run exists (or ``STOP_WAVE_B``).
B4's decision set comes first: comparator C = ``cmens_e1`` and its re-formations, inner fold 3, folds 1-4.
The reporting builds follow.

    nohup python -m scripts.experiments.ensemble_scheduler --parallel 6 &

Idempotent: a pseudo-run whose ``run.json`` exists is never rebuilt. A build that fails is retried once.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments import ensemble_runs as ER  # noqa: E402

STOP = REPO / "logs" / "jobs" / "own_encoder" / "STOP_WAVE_B"
#: (ensemble, protocol, folds) in priority order
PLAN: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    # B4 decision set: inner fold 3, folds 1-4 (every variant contains E1)
    ("cmens_e1", "inner3", (1, 2, 3, 4)),
    ("cmens_e1_tailneg", "inner3", (1, 2, 3, 4)),
    ("cmens_e1r", "inner3", (1, 2, 3, 4)),
    ("ens_all", "inner3", (1, 2, 3, 4)),
    ("cmens_e1_aug", "inner3", (1, 2, 3, 4)),
    ("cmens_e1_attnpool", "inner3", (1, 2, 3, 4)),
    ("e3_cmens_e1", "inner3", (1, 2, 3, 4)),
    # reporting: the confirmation of the wave-A choice on the outer folds, then fold 0 (E1's pilot)
    ("cmens_e1", "outer", (0, 1, 2, 3, 4)),
    ("cmens_e1", "inner3", (0,)),
    ("ens_all", "inner3", (0,)),
)


#: S4C wave C (amendment C1, D-089): Track A's re-formed recipes on inner fold 3, folds 1-4
WAVEC_PLAN: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("e3_cmens_e1_nlpw", "inner3", (1, 2, 3, 4)),
    ("e3_cmens_e1_agematch", "inner3", (1, 2, 3, 4)),
    ("e3_cmens_e1_ftw2", "inner3", (1, 2, 3, 4)),
)
PLANS = {"b4": PLAN, "wavec": WAVEC_PLAN}
STOPS = {"b4": STOP, "wavec": REPO / "logs" / "jobs" / "wavec" / "STOP_WAVEC"}


def todo(plan=PLAN) -> list[tuple[str, str, int, int]]:
    out = []
    for name, proto, folds in plan:
        for k in folds:
            for h in (0, 1, 2):
                if not (ER.RUNS / f"own_{proto}_{name}_f{k}_s{h}" / "run.json").is_file():
                    out.append((name, proto, k, h))
    return out


def ready(item) -> bool:
    name, proto, k, h = item
    return not ER.missing_members(ER.ENSEMBLES[name], proto, k, h)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--plan", choices=sorted(PLANS), default="b4")
    a = ap.parse_args(argv)
    plan, stop = PLANS[a.plan], STOPS[a.plan]
    running: dict[tuple, subprocess.Popen] = {}
    tries: dict[tuple, int] = {}
    log = REPO / "logs" / "jobs" / ("own_encoder" if a.plan == "b4" else "wavec") / "ensemble_scheduler.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    while not stop.exists():
        for item, proc in list(running.items()):
            if proc.poll() is not None:
                running.pop(item)
                print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} finished {item} rc={proc.returncode}", flush=True)
        pending = todo(plan)
        if not pending and not running:
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} all planned pseudo-runs exist", flush=True)
            return 0
        for item in pending:
            if len(running) >= a.parallel:
                break
            if item in running or tries.get(item, 0) >= 2 or not ready(item):
                continue
            name, proto, k, h = item
            tries[item] = tries.get(item, 0) + 1
            fh = open(log, "a")
            running[item] = subprocess.Popen(
                ["nice", "-n", "5", sys.executable, "-m", "scripts.experiments.ensemble_runs", "--ensemble", name,
                 "--protocol", proto, "--folds", str(k), "--seeds", str(h), "--n-jobs", str(a.n_jobs)],
                cwd=REPO, stdout=fh, stderr=fh, start_new_session=True)
            print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} started {item}", flush=True)
        time.sleep(a.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
