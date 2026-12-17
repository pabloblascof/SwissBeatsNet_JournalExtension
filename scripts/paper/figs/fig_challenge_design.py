"""Figure ``challenge_design``: how much the 2025 hidden-test scores can resolve (R13, S9.flaws).

Two panels, every entry of the organisers' results file that has test scores
(65 scored, 39 ranked; registry rows ``task=external_published``, D-044/D-045):

(a) ELSA-Brasil: Challenge score (TPR@5%) against AUROC, with what a random
    ranking gives (TPR 686/13,739 of the positives; AUROC 0.5) and the one-sided
    5% critical values of a random ranking (hypergeometric for TPR@5%, the
    Mann-Whitney null variance for AUROC) for 280 positives among 13,739.
(b) REDS-II, the only cohort scored twice: validation against test Challenge
    score, with the identity line.

Entry 2813 (SwissBeatsNet) is the CinC entry's orange square; F32, the
registered model's single organiser-scored run (registry run ``heldout_F32``,
task S7.5, read through ``_heldout``), is the registered model's blue circle;
every other entry is an ink circle (``fs.entry_kw``: filled = ranked, open =
scored but unranked). Summary statistics printed on the panels are ``S9.flaws``
registry rows (``scripts/experiments/s9_flaws_leaderboard.py``). Nothing is
drawn for a quantity the registry does not hold.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from matplotlib.lines import Line2D  # noqa: E402

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper.figs import _heldout as H  # noqa: E402
from src.eval import registry as R  # noqa: E402

NAME = "challenge_design"
OURS_SUBMISSION = "2813"  # CinC submission 2813 = SwissBeatsNet's ranked entry (D-045)
ELSA_N, ELSA_POS = 13739, 280
_TEAM = re.compile(r"team=(.*?) submission=(\d+) rank=(\S+)")


def published() -> dict[str, dict]:
    """Per entry: published values keyed '<eval_set>|<split>|<metric>', plus team and rank."""
    out: dict[str, dict] = {}
    for row in R.read():
        if not R.is_external(row) or "external_published" not in (row.get("notes") or ""):
            continue
        m = _TEAM.search(row["notes"])
        if not m:
            continue
        team, sub, rank = m.group(1), m.group(2), m.group(3)
        e = out.setdefault(sub, {"team": team, "ranked": rank not in ("#N/A", "nan", "None")})
        e[f"{row['eval_set']}|{row['split']}|{row['metric']}"] = float(row["value"])
    return out


def _lookup(key: str, metric: str):
    try:
        from scripts.experiments.register_analysis import lookup
        return lookup(f"S9.flaws:{key}", metric, model="dataset", split="external_test")
    except Exception:  # registry not readable: draw nothing for it
        return None


def chance_lines() -> dict[str, float]:
    """Random-ranking expectation and one-sided 5% critical values for ELSA-Brasil."""
    budget = int(0.05 * ELSA_N)
    tp = np.arange(0, ELSA_POS + 1)
    p = stats.hypergeom.sf(tp - 1, ELSA_N, ELSA_POS, budget)
    tp_crit = int(tp[np.argmax(p < 0.05)])
    se0 = math.sqrt((ELSA_POS + (ELSA_N - ELSA_POS) + 1) / (12.0 * ELSA_POS * (ELSA_N - ELSA_POS)))
    return dict(tpr_random=budget / ELSA_N, tpr_crit=tp_crit / ELSA_POS, tp_crit=tp_crit,
                auroc_crit=0.5 + stats.norm.ppf(0.95) * se0)


def _f32_value(f32: dict, key: str):
    """F32's value for a ``published()`` key '<eval_set>|<split>|<metric>' (``None`` if not registered)."""
    eval_set, split, metric = key.split("|")
    return (f32 if split == "external_test" else H.f32(split)).get((eval_set, metric))


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    pub = published()
    anchor, reg = fs.model_style("anchor"), fs.model_style("e1")
    f32 = H.f32()
    ch = chance_lines()
    fig = fs.new_figure("double", 7.6)[0]
    fig.clf()
    ax1, ax2 = fig.subplots(1, 2)
    small = fs.FONT_SIZES["small"]
    drawn_f32: list[str] = []

    def tag(ax, text, xy, xytext):
        """Direct label with a hairline leader, placed in an empty region (data coordinates)."""
        ax.annotate(text, xy, xytext=xytext, textcoords="data", fontsize=small, color=fs.INK, ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.INK_2, shrinkA=1.5, shrinkB=3.0))

    def scatter(ax, xkey, ykey, tag_2813=None, tag_f32=None):
        for ranked in (False, True):
            pts = [(e[xkey], e[ykey]) for s_, e in pub.items()
                   if s_ != OURS_SUBMISSION and e["ranked"] == ranked and xkey in e and ykey in e]
            if pts:
                x, y = np.array(pts).T
                ax.plot(x, y, zorder=2, **fs.entry_kw(ranked, 3.4))
        e = pub.get(OURS_SUBMISSION, {})
        if xkey in e and ykey in e:
            ax.plot([e[xkey]], [e[ykey]], zorder=5, **anchor.marker_kw(5.0))
            if tag_2813 is not None:
                tag(ax, "2813", (e[xkey], e[ykey]), tag_2813)
        fx, fy = _f32_value(f32, xkey), _f32_value(f32, ykey)
        if fx is not None and fy is not None:
            ax.plot([fx], [fy], zorder=6, **fs.highlight_kw(5.8))
            drawn_f32.extend([xkey, ykey])
            if tag_f32 is not None:
                tag(ax, "F32", (fx, fy), tag_f32)

    # (a) ELSA-Brasil
    scatter(ax1, "ELSA-Brasil|external_test|auroc", "ELSA-Brasil|external_test|tpr_at_5",
            tag_2813=(0.548, 0.032), tag_f32=(0.474, 0.018))
    fs.reference_line(ax1, ch["tpr_random"], orientation="h")
    fs.reference_line(ax1, 0.5, orientation="v")
    crit = dict(color=fs.INK_2, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
    ax1.axhline(ch["tpr_crit"], **crit)
    ax1.axvline(ch["auroc_crit"], **crit)
    ax1.text(0.657, ch["tpr_random"] - 0.002, "random ranking", fontsize=small, color=fs.INK_2, ha="right",
             va="top")
    ax1.text(0.657, ch["tpr_crit"] + 0.002, "one-sided p = 0.05", fontsize=small,
             color=fs.INK_2, ha="right", va="bottom")
    row = _lookup("lb_elsa_tpr_above_chance_ranked", "share")
    if row is not None and row.get("n_total"):
        k = int(round(row["value"] * row["n_total"]))
        ax1.text(0.657, 0.006, f"{row['n_total'] - k} of {row['n_total']} ranked entries\nnot above random",
                 ha="right", va="bottom", fontsize=small, color=fs.INK)
    ax1.set_xlabel("ELSA-Brasil AUROC")
    ax1.set_ylabel("ELSA-Brasil Challenge score (TPR@5%)")
    ax1.set_xlim(0.44, 0.66)
    ax1.set_xticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax1.set_ylim(0.0, 0.18)
    fs.panel_label(ax1, "a")

    # (b) REDS-II validation vs test
    scatter(ax2, "REDS-II|external_validation|tpr_at_5", "REDS-II|external_test|tpr_at_5",
            tag_2813=(0.445, 0.215), tag_f32=(0.335, 0.185))
    lim = (0.0, 0.5)
    ax2.plot(lim, lim, color=fs.BASELINE_RULE, lw=0.8, zorder=1)
    mrow, srow = _lookup("lb_reds_test_minus_val_scored", "mean"), _lookup("lb_reds_test_minus_val_scored", "sd")
    if mrow is not None and srow is not None:
        mean_txt = f"{mrow['value']:+.3f}".replace("-", "\u2212")
        ax2.text(0.03, 0.97, f"test \u2212 validation: mean {mean_txt},\nSD {srow['value']:.3f} "
                             f"({mrow['n_total']} scored entries)",
                 transform=ax2.transAxes, ha="left", va="top", fontsize=small, color=fs.INK)
    ax2.set_xlim(*lim)
    ax2.set_ylim(*lim)
    ax2.set_xlabel("REDS-II validation Challenge score")
    ax2.set_ylabel("REDS-II test Challenge score")
    fs.panel_label(ax2, "b")

    handles = [Line2D([], [], label="Ranked entry", **fs.entry_kw(True, 3.4)),
               Line2D([], [], label="Unranked entry", **fs.entry_kw(False, 3.4)),
               Line2D([], [], label=f"{anchor.label} (ranked)", **anchor.marker_kw(5.0))]
    if drawn_f32:
        handles.append(Line2D([], [], label=f"{reg.label} (F32, unranked)", **fs.highlight_kw(5.8)))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), handletextpad=0.3,
               columnspacing=1.4)

    paths = fs.savefig(fig, NAME, out_dir)
    caption = (
        "What the 2025 hidden-test scores can resolve. (a) ELSA-Brasil, scored at native prevalence: Challenge "
        "score (true-positive rate among the 5% highest-scored records, TPR@5%) against the area under the "
        "receiver operating characteristic curve (AUROC) for every entry with test scores. Grey dashed: a random "
        f"ranking (TPR@5% {ch['tpr_random']:.3f}, AUROC 0.500); dark dashed: its one-sided p = 0.05 critical "
        f"values for 280 positives among 13,739 records (TPR@5% {ch['tpr_crit']:.3f}, AUROC "
        f"{ch['auroc_crit']:.3f}). (b) REDS-II, the only cohort scored on both the validation and the test set; "
        "grey line: equality. Square: CinC entry 2813; ringed circle: the registered model's single "
        "organiser-scored run (focus-issue entry F32, unranked); circles: other entries (filled: ranked; open: "
        "unranked). Single published values; no interval exists.")
    paths.append(fs.write_caption(NAME, caption, out_dir=out_dir, sources=[
        "registry rows task=external_published (organisers' results file, D-044/D-045): eval_set ELSA-Brasil "
        "(tpr_at_5, auroc; split external_test), REDS-II (tpr_at_5; splits external_validation, external_test)",
        "registry run heldout_F32 (model registered_model_v2c, task=S7.5, organisers' email, D-103): "
        "ELSA-Brasil tpr_at_5, auroc (split external_test); REDS-II tpr_at_5 (splits external_validation, "
        "external_test) -- scripts/paper/figs/_heldout.py",
        "S9.flaws:lb_elsa_tpr_above_chance_ranked share; S9.flaws:lb_reds_test_minus_val_scored mean, sd "
        "(scripts/experiments/s9_flaws_leaderboard.py -> analysis/s9_flaws/leaderboard_design.json)",
        "construction counts: Reyna et al., arXiv:2510.02202 (ELSA-Brasil 13,739 records, 2.04% positive)",
    ], notes=(f"Chance lines are computed in the generator from the construction counts ({ch['tp_crit']} true "
              "positives at the TPR@5% limit, hypergeometric; AUROC limit from the Mann-Whitney null variance); "
              "they are not results. The summary text in (b) and the count in (a) are S9.flaws rows over the "
              "published entries (F32 is not among them). F32 values drawn: "
              + ", ".join(f"{k} = {_f32_value(f32, k)}" for k in dict.fromkeys(drawn_f32)) + ".")))
    return paths


if __name__ == "__main__":
    for p in build(fs.FIG_DIR):
        print(p)
