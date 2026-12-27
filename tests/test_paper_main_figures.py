"""Main-figure generators of the journal paper: the held-out helper, fig_registered, fig_phenotype, fig_design.

Synthetic inputs only where a test asserts behaviour (no registry read): the registered thresholds come from the
frozen registration text, fig_registered carries the internal panel only, the phenotype panel pools a
cell exactly as the table build does, and the study-design schematic prints design constants only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.paper import figstyle as fs  # noqa: E402
from scripts.paper.figs import _heldout as H  # noqa: E402



def test_registered_thresholds_come_from_registration_v2_section_7():
    from scripts.paper import macros as M
    thr = H.registered_thresholds()
    assert thr == {"tol_cohort": M.P2_TOL_COHORT, "tol_mean": M.P2_TOL_MEAN, "auroc_bound": M.P1_AUROC_BOUND}


def test_registered_thresholds_are_never_invented(tmp_path):
    f = tmp_path / "REGISTRATION.md"
    f.write_text("# x\n\n## 7. Registered predictions\n\nNo thresholds stated.\n\n## 8. Other\n")
    with pytest.raises(ValueError):
        H.registered_thresholds(f)


def test_heldout_rows_are_selected_by_task_model_and_newest_timestamp():
    base = dict(split="external_test", eval_set="ELSA-Brasil", metric="auroc")
    rows = (
        dict(base, model=H.F32_MODEL, value=0.5, timestamp="2026-11-01", notes="task=S7.5 source=x"),
        dict(base, model=H.F32_MODEL, value=0.6, timestamp="2026-11-02", notes="task=S7.5 source=x"),
        dict(base, model=H.F32_MODEL, value=0.9, timestamp="2026-11-03", notes="task=S9.shift source=y"),
        dict(base, model="published_SwissBeatsNet", value=0.525, timestamp="2026-10-01",
             notes="task=external_published source=z team=SwissBeatsNet submission=2813 rank=12 single"),
        dict(base, model="published_Other", value=0.7, timestamp="2026-10-01",
             notes="task=external_published source=z team=Other submission=28130 rank=1 single"),
    )
    assert H.heldout(H.F32_MODEL, rows=rows) == {("ELSA-Brasil", "auroc"): 0.6}
    assert H.heldout(H.DEMOGRAPHICS_MODEL, rows=rows) == {}
    assert H.published_2813(rows=rows) == {("ELSA-Brasil", "auroc"): 0.525}


def test_registered_figure_is_the_internal_panel_only(tmp_path, monkeypatch):
    """Review 2026-11-16 (decision 3): the held-out panels duplicated tab:heldout and fig:field and were dropped;
    fig_registered draws the reporting-fold differences alone, with no held-out or second-run text."""
    from matplotlib.text import Text

    from scripts.paper.figs import fig_registered as F
    monkeypatch.setattr(F, "differences", lambda rows: {})
    monkeypatch.setattr(F.R, "read", lambda *a, **k: iter([]))
    seen: dict = {}
    real = fs.savefig

    def spy(fig, name, out_dir=None, **kw):
        seen["axes"] = len(fig.axes)
        seen["texts"] = [t.get_text() for t in fig.findobj(Text)]
        return real(fig, name, out_dir, **kw)

    monkeypatch.setattr(F.fs, "savefig", spy)
    F.build(tmp_path)
    assert seen["axes"] == 1
    assert not any("Held-out" in t or "pending" in t or "Challenge score" in t for t in seen["texts"])
    cap = (tmp_path / "fig_registered.caption.md").read_text()
    assert "(b)" not in cap.split("**Sources.**")[0]


def test_phenotype_cell_pools_exactly_like_the_table_build():
    from scripts.paper import build as B
    from scripts.paper.figs import fig_phenotype as P
    key = ("baseline_resnet1d", "bce", None)
    ready: dict = {}
    for k in range(5):
        for s in range(3):
            row = dict(model=key[0], objective=key[1], beta=None, split=f"outer_fold_{k}", seed=s,
                       eval_set="L2_P2_abnormal", metric="tpr_at_5", value=0.4 + 0.01 * k + 0.001 * s,
                       ci_low=0.3 + 0.01 * k, ci_high=0.5 + 0.02 * k, notes="")
            ready.setdefault(key + (f"outer_fold_{k}", "L2_P2_abnormal", "tpr_at_5"), []).append(row)
    cfg = B.Configuration("Supervised 1D ResNet", (key,))
    c = P.table_cell(ready, cfg, "L2_P2_abnormal")
    assert c is not None and c.n_rows == 15
    assert B.cell(ready, cfg, "L2_P2_abnormal", "tpr_at_5") == f"{c.value:.3f} \\small{{[{c.lo:.3f}, {c.hi:.3f}]}}"
    assert P.table_cell(ready, cfg, "L2_P2_near_normal") is None


def test_design_schematic_prints_design_constants_only(tmp_path, monkeypatch):
    from matplotlib.text import Text

    from scripts.paper.figs import fig_design as D
    monkeypatch.setattr(D.H, "demographics", lambda *a, **k: {})
    seen: dict = {}
    real = fs.savefig

    def spy(fig, name, out_dir=None, **kw):
        seen["texts"] = [t.get_text() for t in fig.findobj(Text)]
        return real(fig, name, out_dir, **kw)

    monkeypatch.setattr(D.fs, "savefig", spy)
    D.build(tmp_path)
    text = " ".join(seen["texts"])
    # rates, durations, folds, the frame's length and prevalence, the cohort and entry names -- no metric value
    allowed = {"400", "7.3", "10.2", "500", "10", "5", "8", "2", "2025", "3", "15", "32", "2813"}
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    assert numbers <= allowed, numbers - allowed
    assert "result pending" in text
    assert "no rows yet" in (tmp_path / "fig_design.caption.md").read_text()


def test_every_paper_figure_has_its_generator_and_writes_under_its_name():
    from scripts.paper import make_figures as MF
    found = MF.discover()
    for out, gen in {**MF.MAIN_FIGURES, **MF.SUPPLEMENT_FIGURES}.items():
        assert gen in found, (out, gen)
        assert f'NAME = "{out}"' in found[gen].read_text(), (out, gen)


def test_lodo_never_puts_tpr_and_auroc_on_one_axis():
    """Figure review LODO-2: the CODE-15% AUROC frame has its own axis; a mixed panel is refused."""
    import matplotlib.pyplot as plt

    from scripts.paper.figs import fig_generalisation as GF
    assert {f[2] for f in GF.LOCO_TPR} == {"tpr_at_5"} and {f[2] for f in GF.LOCO_AUROC} == {"auroc"}
    assert len(GF.LOCO_TPR) + len(GF.LOCO_AUROC) == len(GF.LOCO_FRAMES)
    fig, ax = fs.new_figure("single", 5.0)
    with pytest.raises(ValueError, match="one metric per axis"):
        GF.panel_loco(ax, None, GF.LOCO_FRAMES)
    plt.close(fig)


def test_held_out_panels_ring_the_registered_marker_and_name_the_published_entry():
    """Figure review X1/X5: on held-out panels the registered run is the ringed circle and 2813 is the published
    entry; internal panels call the refitted anchor the CinC encoder."""
    from scripts.paper.figs import fig_field as F
    from scripts.paper.figs import fig_subgroups as SG
    labels = {h.get_label(): h for h in F.legend_handles()}
    reg = next(h for lab, h in labels.items() if lab.startswith("SwissBeatsNet (retrained)"))
    assert reg.get_markeredgecolor() == fs.INK and reg.get_label() == "SwissBeatsNet (retrained)"
    assert "SwissBeatsNet (original)" in labels
    assert [h.get_label() for h in SG.model_handles()] == ["SwissBeatsNet", "SwissBeatsNet (original)", "SwissBeatsNet (in-domain only)"]
