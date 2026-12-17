"""After the wave-A read-out: release the wave-B runs that wait for its choice (S4C_IMPROVE.md B2 items 1 and 4).

The own-encoder waiter holds every after-read-out family behind a ``RELEASE_<family>`` file
(``scripts/jobs/own_encoder_waiter.after_readout_jobs``). This script writes the files for the wave-A choice
and nothing else.

When the choice is fold-specific (base arm C, E2, or an arm C head variant), the seed-1 MIMIC encoder no
longer serves any E3 case. The script then also writes ``CANCEL_m_mse_s1``, and the waiter stops that run at
its next epoch boundary, freeing its GPUs for E3's third case and FTw (coordinator 2026-10-12). Record that in
DECISIONS.md when it happens.

    python -m scripts.experiments.s4c_release --readout results/experiments/s4c_wave_a_readout.json [--dry-run]
    python -m scripts.experiments.s4c_release --choice "E0 m" [--dry-run]

Nothing is released while the read-out is incomplete or a combination step is pending.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOGDIR = REPO / "logs" / "jobs" / "own_encoder"

#: wave-A choice -> (families to release, cancel the seed-1 MIMIC encoder?, notes)
PLAN: dict[str, tuple[tuple[str, ...], bool, str]] = {
    "base arm C": (("E3_c", "FTW_c"), True, "H4/H5/H6 on arm C already run"),
    "E0 m": (("FTW_m",), False, "E3 case 1 is the running seed-1 MIMIC encoder; H4/H5/H6 on arm M already run"),
    "E1 mc": (("E3_e1", "H5_e1", "H6_e1", "FTW_e1"), False,
              "E3 case 2 needs the seed-1 MIMIC encoder (it gates on it)"),
    "E2 cm_joint": (("E3_e2", "H5_e2", "H6_e2", "FTW_e2"), True, "H4 on E2 already queued by the wave-B driver"),
    "X1 cmens": ((), False, "no FTw on an ensemble; E3 = e3_x1 from the seed-1 MIMIC encoder; H4/H5/H6 via "
                            "cmens_tailneg / cmens_aug / cmens_attnpool"),
    # head-variant choices: E3 case 3 encoders (arm C seed 1), the driver's compositions (B1.1, B2.1, B3) and,
    # on H1 / H2, FTw with the variant's train_sources (B2.1); FTw is not run on H3
    "H1 negcode": (("E3_c", "HV_h1", "FTW_h1"), True, "H4/H5/H6 composed with negcode; FTw with its rows (B2.1)"),
    "H2 codeonly": (("E3_c", "HV_h2", "FTW_h2"), True, "H4/H5/H6 composed with codeonly; FTw with its rows (B2.1)"),
    "H3 leace": (("E3_c", "HV_h3"), True, "H4/H5 composed with leace; H6 and FTw not applicable (B2.1, B3)"),
}


def plan_for(choice: str) -> tuple[list[Path], list[Path], str]:
    if choice not in PLAN:
        raise ValueError(f"unknown wave-A choice {choice!r}; one of {sorted(PLAN)}")
    fams, cancel, note = PLAN[choice]
    releases = [LOGDIR / f"RELEASE_{f}" for f in fams]
    cancels = [LOGDIR / "CANCEL_m_mse_s1"] if cancel else []
    return releases, cancels, note


def choice_from_readout(path: Path) -> str:
    d = json.loads(path.read_text())["selection"]["decision"]
    if d.get("chosen") is None:
        raise SystemExit("the wave-A read-out is incomplete: nothing to release")
    if d.get("combination_needed"):
        raise SystemExit("wave A requires its combination step first: nothing to release")
    return str(d["chosen"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--readout", type=Path)
    g.add_argument("--choice")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    choice = a.choice if a.choice else choice_from_readout(a.readout)
    releases, cancels, note = plan_for(choice)
    print(f"[release] wave-A choice: {choice}; {note}")
    for p in [*releases, *cancels]:
        print(f"[release]   {'would write' if a.dry_run else 'write'} {p.relative_to(REPO)}")
        if not a.dry_run:
            p.write_text(f"wave-A choice: {choice}\n")
    if cancels and not a.dry_run:
        print("[release] the seed-1 MIMIC encoder will stop at its next epoch boundary: record it in DECISIONS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
