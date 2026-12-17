"""S4C wave D read-out (S4C_IMPROVE.md D1, D-093): E1 at its epoch-30 checkpoint vs E1 alone (model_v2c).

C1's rule as a family of one, reusing ``wavec_readout``'s judging code with the comparator replaced:
T3m primary, one-sided fold-clustered p < 0.05, mean ΔT3m >= +0.010, 4/4 folds positive, and the guards
(T3 >= -0.005, each T3m component >= -0.010, ``L2_P2_near_normal`` >= -0.010, AUROC >= -0.005, the RBBB veto, and
stability <= comparator + 0.05 logit). Registry rows only; ``--status-only`` prints counts, never values.

    python -m scripts.experiments.waved_readout --status-only
    python -m scripts.experiments.waved_readout --out results/experiments/waved_readout
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.experiments import wavec_readout as W  # noqa: E402
from src.eval import registry as R  # noqa: E402

CANDIDATE = "D1 e1_e30"
COMPARATOR = "E1 alone"
CANDIDATE_RUN = staticmethod(lambda k, h: f"own_inner3_own_mc_mse_e30_per_lead_b1_f{k}_s0_f{k}_s{h}").__func__


@contextlib.contextmanager
def wave_d():
    """Point ``wavec_readout``'s judging code at wave D for the duration of the block, then restore it.

    ``wavec_readout`` keeps its comparator and run map as module globals; patching them at import time broke
    ``tests/test_wavec_readout.py`` whenever both modules were collected in one session.
    """
    saved = (W.COMPARATOR, dict(W.RUNS), W.STABILITY_GUARDED)
    W.COMPARATOR = COMPARATOR
    W.RUNS[CANDIDATE] = CANDIDATE_RUN
    W.STABILITY_GUARDED = (CANDIDATE,)
    try:
        yield
    finally:
        W.COMPARATOR, W.STABILITY_GUARDED = saved[0], saved[2]
        W.RUNS.clear()
        W.RUNS.update(saved[1])


def status(idx: W.RunIndex) -> list[str]:
    sets = [W.PRIMARY, *W.GUARDS, (W.VETO_SET, W.VETO_METRIC)]
    lines = []
    for n in (W.COMPARATOR, CANDIDATE):
        have = sum(idx.row(W.RUNS[n](k, h), es, m) is not None for k in W.FOLDS for h in W.SEEDS for es, m in sets)
        st = sum(idx.row(W.RUNS[n](k, h), *W.STABILITY) is not None for k in W.FOLDS for h in W.SEEDS)
        runs = sum((REPO_ROOT / "results" / "runs" / W.RUNS[n](k, h) / "run.json").is_file()
                   for k in W.FOLDS for h in W.SEEDS)
        n_cells = len(W.FOLDS) * len(W.SEEDS)
        lines.append(f"{n}: runs {runs}/{n_cells}; decision rows {have}/{n_cells * len(sets)}; stability rows {st}/{n_cells}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REPO_ROOT / "results" / "registry.jsonl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--status-only", action="store_true")
    a = ap.parse_args(argv)
    idx = W.RunIndex(list(R.read(a.registry)))
    with wave_d():
        return _report(idx, a)


def _report(idx: W.RunIndex, a: argparse.Namespace) -> int:
    if a.status_only:
        print("\n".join(status(idx)))
        return 0
    res = W.track_a(idx, [CANDIDATE])
    d = res["decision"]
    if d.get("chosen") == "model_v2b (comparator)":
        d.update(chosen="model_v2c (comparator, E1 alone)", reason="D1 does not pass (D1 item 5)")
    v = res["candidates"][CANDIDATE]
    p, g = v["primary"], v["guards"]
    lines = ["# S4C wave D read-out (S4C_IMPROVE.md D1; D-093)", "",
             "Comparator E1 alone (`model_v2c`), inner fold 3, folds 1–4 × head seeds 0–2, paired, fold-clustered.", "",
             f"- ΔT3m {W._f(p)}; one-sided p {p.get('p_one_sided', float('nan')):.4f}",
             "- guards: " + "; ".join(f"`{k}` {W._f(x)} ({'ok' if v['guard_ok'][k] else 'FAIL'})" for k, x in g.items()),
             f"- RBBB veto: {v['rbbb_veto']}", f"- stability: {v['stability']}",
             f"- checks: {v['checks']}", f"- **pass: {v['pass']}**", "",
             f"**Decision:** {d.get('chosen')} — {d.get('reason')}", "", "## Reported, never decisive", ""]
    lines += [f"- `{k}` {W._f(x)}" for k, x in v["reported"].items()]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.with_suffix(".md").write_text(text)
        a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
