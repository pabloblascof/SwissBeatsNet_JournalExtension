"""S4C wave A, variant X1 ``cmens`` (docs/journal/S4C_IMPROVE.md amendment A2, D-074).

Record score = the equal-weight mean of two heads' logits, nothing fitted:

* the base arm C head (anchor head recipe on the fold-specific arm C encoder
  ``own_cpilot_mse_per_lead_b1_f<k>_s0``), and
* the anchor head recipe on the MIMIC-only MSE encoder
  ``own_m_mse_per_lead_b1_ext_s0`` (arm M; it never saw Chagas data),

paired by (outer fold, head seed), written as the pseudo-run
``results/runs/own_<protocol>_cmens_f<k>_s<h>``. The builder is
:mod:`scripts.experiments.ensemble_runs` (``--ensemble cmens``); this module
keeps the CLI the wave-A driver calls. X1's spec, and so its ``config_sha``,
is unchanged by the generalisation.

    python -m scripts.experiments.s4c_ensemble --protocol inner3 --folds 0,1,2,3,4 --seeds 0,1,2
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments import ensemble_runs as ER  # noqa: E402

ARM_M = ER.ARM_M
TASK = ER.TASK
arm_c = ER.arm_c


def member_runs(protocol: str, k: int, h: int) -> list[str]:
    return ER.ENSEMBLES["cmens"].members(protocol, k, h)


def build(protocol: str, k: int, h: int, n_jobs: int = 8, force: bool = False) -> dict | None:
    return ER.build(ER.ENSEMBLES["cmens"], protocol, k, h, n_jobs, force)


def main(argv: list[str] | None = None) -> int:
    return ER.main(["--ensemble", "cmens", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
