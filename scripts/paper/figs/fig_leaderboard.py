"""Figure ``leaderboard_supp`` (supplement): what the 2025 entries' methods explain (R9), and the shared access
to the organisers' published scores used by the main figure ``fig_field``.

One panel, from the S9.competitors statistics (``scripts/experiments/s9_competitors.py``): method features of the
ranked deep-network entries against the ranked mean score and the ELSA-Brasil score -- probability that an entry
with the feature outscores one without it, with its 95% bootstrap interval over entries (registered rows
``S9.competitors:cmp_deep_feat_<f>_psup_<outcome>``); last row, hand-crafted features against every other
analysable ranked entry (``cmp_feat_handcrafted_features_psup_*``).

The per-cohort strips and the REDS-II / ELSA-Brasil scatter of the former ``leaderboard`` figure are in
``fig_field``, which imports :func:`published`, :func:`_swarm` and the statistics lookup from here. Values the
registry does not hold are not drawn.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.paper import figstyle as fs  # noqa: E402
from src.eval import registry as R  # noqa: E402

NAME = "leaderboard_supp"
OURS_SUBMISSION = "2813"
COHORTS = (("REDS-II", "REDS-II"), ("SaMi-Trop_3", "SaMi-Trop 3"), ("ELSA-Brasil", "ELSA-Brasil"))
_TEAM = re.compile(r"team=(.*?) submission=(\d+) rank=(\S+)")
SPLIT = "external_test"

#: Panel (d): (feature key, label), grouped; the hand-crafted row uses the all-entries frame.
FEATURE_ROWS = (
    ("pretrained_encoder", "Pretrained encoder"),
    ("ssl_pretraining", "Self-supervised pretraining"),
    ("frozen_encoder", "Frozen pretrained encoder"),
    ("external_data", "Data beyond the three corpora"),
    ("label_noise_handling", "Label-reliability treatment"),
    ("soft_labels", "Soft or smoothed labels"),
    ("ptbxl_excluded", "PTB-XL left out"),
    ("metric_aligned_loss", "Top-of-ranking loss"),
    ("domain_adversarial", "Domain-adversarial training"),
    ("demographics", "Age/sex as input"),
    ("ensemble", "Ensemble at inference"),
)
OUTCOMES = (("mean_score", "Mean score over the three cohorts", True), ("elsa_tpr", "ELSA-Brasil score", False))
#: Beeswarm collision distance (data units) per metric in panels (a)-(b); lateral slot step = _swarm's ``step``.
SWARM_DY = {"tpr_at_5": 0.010, "auroc": 0.016}
SWARM_STEP = 0.045


def published() -> dict[str, dict]:
    """Per entry: published test values keyed '<eval_set>|<metric>', plus team and ranked flag."""
    out: dict[str, dict] = {}
    for row in R.read():
        if row.get("objective") != "external_published" or row.get("split") != SPLIT:
            continue
        m = _TEAM.search(row.get("notes") or "")
        if not m:
            continue
        team, sub, rank = m.group(1), m.group(2), m.group(3)
        e = out.setdefault(sub, {"team": team, "ranked": rank not in ("#N/A", "nan", "None", "unranked")})
        e[f"{row['eval_set']}|{row['metric']}"] = float(row["value"])
    return out


_CACHE: dict[tuple[str, str], dict] = {}


def _load_stats() -> None:
    """Read the S9.competitors rows once (newest config per statistic), keyed (eval_set, metric)."""
    from scripts.experiments.register_analysis import read_rows
    _CACHE.clear()
    for r in read_rows(stream="competitors", model="dataset", split=SPLIT):
        _CACHE[(r["eval_set"], r["metric"])] = r


def _lookup(key: str, metric: str):
    """The registered row ``S9.competitors:<key>`` / ``metric``, or None (then nothing is drawn)."""
    return _CACHE.get((f"S9.competitors:{key}", metric))


def _swarm(values: np.ndarray, width: float = 0.32, dy: float = 0.006, step: float = SWARM_STEP) -> np.ndarray:
    """Deterministic beeswarm offsets: place points in value order at the first free lateral slot."""
    order = np.argsort(values, kind="stable")
    offs = np.zeros(len(values))
    placed: list[tuple[float, float]] = []
    slots = [0.0] + [s * k * step for k in range(1, 40) for s in (1, -1)]
    for i in order:
        v = values[i]
        for o in slots:
            if abs(o) > width:
                o = 0.0
                break
            if all(abs(v - pv) >= dy or abs(o - po) >= step * 0.9 for pv, po in placed):
                break
        offs[i] = o
        placed.append((v, o))
    return offs


def feature_label(prefix: str, label: str) -> str:
    """Row label of panel (d) with 'entries with the feature / entries analysed'.

    The denominator is the feature's own count row (``n_total``: the entries whose paper states the feature),
    not the size of the frame, which is larger when some papers are silent on the feature.
    """
    n = _lookup(f"{prefix}_n_with", "count")
    if n is None or n.get("n_total") is None:
        return label
    return f"{label} ({int(n['value'])}/{int(n['n_total'])})"


def _features(ax) -> list[str]:
    rows = [(f"cmp_deep_feat_{k}", k, lab) for k, lab in FEATURE_ROWS]
    rows.append(("cmp_feat_handcrafted_features", "handcrafted_features", "Hand-crafted features, classical learner"))
    labels, drawn = [], []
    for i, (prefix, key, lab) in enumerate(rows):
        labels.append(feature_label(prefix, lab))
        for j, (o, olab, filled) in enumerate(OUTCOMES):
            r = _lookup(f"{prefix}_psup_{o}", "auroc")
            if r is None:
                continue
            y = i + (j - 0.5) * 0.34
            col = fs.INK if filled else fs.INK_2
            ax.errorbar(r["value"], y, xerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]],
                        linestyle="none", marker="o", markersize=4.2, elinewidth=0.8, capsize=1.4,
                        color=col, markerfacecolor=col if filled else fs.SURFACE, markeredgecolor=col,
                        markeredgewidth=0.9, zorder=3)
            drawn.append(f"S9.competitors:{prefix}_psup_{o} auroc")
    ax.axhline(len(FEATURE_ROWS) - 0.5, color=fs.INK_2, linewidth=0.5)
    fs.reference_line(ax, 0.5, orientation="v")
    ax.set_yticks(range(len(rows)), labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(-0.02, 1.02)  # whisker caps at 0 and 1 stay visible (figure review LB-2)
    ax.set_xlabel("Probability that an entry with the feature scores higher")
    fs.grid(ax, "x")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="none", color=fs.INK if f else fs.INK_2,
                      markerfacecolor=(fs.INK if f else fs.SURFACE), markeredgewidth=0.9, markersize=4.2, label=l)
               for _, l, f in OUTCOMES]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    return drawn


def build(out_dir: Path | None = None) -> list[Path]:
    out_dir = Path(out_dir) if out_dir is not None else fs.FIG_DIR
    _load_stats()
    fig, ax = fs.new_figure("double", 9.0)
    drawn = _features(ax)
    paths = fs.savefig(fig, NAME, out_dir)

    def n(key: str) -> str:
        r = _lookup(key, "count")
        return "?" if r is None else str(int(r["value"]))

    n_deep, n_hand, n_all = n("cmp_deep_method_entries"), n("cmp_feat_handcrafted_features_n_with"), n("cmp_method_entries")
    n_other = str(int(n_all) - int(n_hand)) if "?" not in (n_all, n_hand) else "?"
    caption = (
        f"Method features of the 2025 entries and their scores. For the ranked deep-network entries whose paper "
        f"describes the ranked model ({n_deep}), the probability that an entry with a feature scores higher than one "
        "without it (0.5: no association; Mann-Whitney common-language effect size), for the mean Challenge score "
        "over the three hidden cohorts (filled circles) and the ELSA-Brasil score (open circles); whiskers: "
        f"{fs.INTERVALS['entry_bootstrap']}; brackets: entries with the feature / entries whose paper states "
        "whether they use it, so the denominators differ. Below the rule: the "
        f"{n_hand} hand-crafted-feature entries against the other {n_other} analysable ranked entries. Features "
        "were transcribed from each team's CinC 2025 paper; associations are exploratory (groups of 3-15 entries, "
        "many features, methods that co-occur).")
    sources = [
        "S9.competitors:cmp_deep_feat_<feature>_psup_{mean_score,elsa_tpr} auroc; cmp_deep_feat_<feature>_n_with count; "
        "cmp_deep_method_entries count; cmp_feat_handcrafted_features_psup_* auroc; cmp_method_entries count; "
        "cmp_feat_handcrafted_features_n_with count (scripts/experiments/s9_competitors.py -> "
        "analysis/r9_competitors/competitors_registry.json)",
        "method features: data/external/cinc2025_entries.json (CinC 2025 papers, https://cinc.org/archives/2025/)",
    ]
    notes = (f"Rows drawn: {len(drawn)}. Two ranked entries are left out (ECGenius: the ranked model is not "
             "described; CHA-CruzControl: an all-negative submission bug).")
    paths.append(fs.write_caption(NAME, caption, sources=sources, out_dir=out_dir, notes=notes))
    return paths


if __name__ == "__main__":
    for p in build():
        print(p)
