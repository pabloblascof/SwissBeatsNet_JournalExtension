"""Figure ``fig_lodo`` (main Fig. 5): what transfers between corpora is the abnormal phenotype; without PTB-XL as
negatives, European right bundle branch block is flagged as Chagas disease.

(a), (b) Leave one corpus out: each held-out corpus's target frames, trained on all three corpora (open) against
    the corpus held out (filled), for the MIMIC-IV-ECG-only encoder and the registered model
    (``fig_generalisation.panel_loco``): (a) the hidden-cohort analogues (TPR@5%), (b) CODE-15% (AUROC), on separate
    axes so that the two metrics are never read on one scale.
(c) PTB-XL records flagged at the threshold that flags 5% of the same fold's CODE-15% records, by phenotype, with
    PTB-XL in the head's training data (open) or held out (filled) (``fig_generalisation.panel_flags``).

Numbers: registry rows of task S9.lodo (D-097) through ``scripts/paper/generalisation.py``. The variance and
overfitting panels of the former ``generalisation`` figure are ``generalisation_supp``.
"""

from __future__ import annotations

from pathlib import Path

from scripts.paper import figstyle as fs
from scripts.paper import generalisation as GEN
from scripts.paper.figs import fig_generalisation as GF
from src.eval import registry as R

NAME = "fig_lodo"


def build(out_dir: Path) -> list[Path]:
    d = GEN.data_of(list(R.read()))
    fig, (ax_a, ax_b, ax_c) = fs.new_figure("double", 7.6, ncols=3,
                                            gridspec_kw=dict(width_ratios=[1.1, 0.35, 0.97]))
    lv = GF.panel_loco(ax_a, d, GF.LOCO_TPR)
    lv.update(GF.panel_loco(ax_b, d, GF.LOCO_AUROC))
    flags = GF.panel_flags(ax_c, d)
    fig.legend(handles=GF.lodo_handles(), loc="outside upper center", ncol=2, columnspacing=2.0,
               handletextpad=0.4)
    fs.panel_label(ax_a, "a")
    fs.panel_label(ax_b, "b")
    fs.panel_label(ax_c, "c")
    paths = fs.savefig(fig, NAME, out_dir)

    def pct(v):
        return f"{100 * v[0]:.0f}%" if v[0] >= 0.1 else f"{100 * v[0]:.1f}%"

    m_out, e_out = flags.get(("M", "rbbb", "out")), flags.get(("E1", "rbbb", "out"))
    rbbb = ""
    if m_out and e_out:
        rbbb = (f" Without PTB-XL, the MIMIC-IV-ECG-only encoder flags {pct(m_out)} of its right bundle branch "
                f"block records; the registered model, whose encoder saw PTB-XL unlabeled, {pct(e_out)}.")
    caption = (
        "Leaving one corpus out. Heads trained with (open) or without (filled) the named corpus. (a) TPR@5% "
        "(true-positive rate among the 5% highest-scored records) in frames emulating each hidden cohort. "
        "(b) Area under the receiver operating characteristic curve on CODE-15%. (c) PTB-XL records above the "
        f"threshold that flags 5% of CODE-15%, by phenotype. Mean of 15 runs; whiskers: {fs.INTERVALS['fold_t']}."
        + rbbb)
    drawn = "; ".join(f"{k}: {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" for k, v in sorted({**lv, **flags}.items()))
    paths.append(fs.write_caption(NAME, caption, sources=GF.SOURCES, out_dir=out_dir, notes=(
        "The MIMIC-IV-ECG-only encoder never saw any Challenge corpus; the registered model's fold encoders saw the "
        "pool records of all three without labels. Phenotype in (c): six conduction and rhythm labels from PTB-XL's "
        f"SCP statements. Values drawn (encoder, frame or stratum, setting: mean [interval]): {drawn}.")))
    return paths
