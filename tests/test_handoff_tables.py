"""The handoff tables are what the manuscript writer reads instead of the
registry, so their guarantees are tested on a synthetic registry: cells are
means and CI envelopes of exactly the selected rows, citability is
``paper_ready``'s verdict, run families that share a registry key stay apart,
a cell never pools two label policies, non-reporting splits never pool,
missing families say "no rows yet" instead of crashing, and the D-038
selection rule is applied as registered."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.paper import handoff_tables as ht
from src.eval.registry import utc_now, validate

CI = 0.02
SEEDS = (0, 1, 2)


def row(run_id: str, eval_set: str, metric: str, value: float, *, model="anchor_good_disco",
        objective="mse_align", beta=1.0, split="outer_fold_0", seed=0, n_pos=100, ci=True,
        provisional=False, notes="task=S0.1 policy=any_positive") -> dict:
    r = {"run_id": run_id, "git_sha": "abc", "config_sha": "cfg", "seed": seed, "model": model,
         "objective": objective, "beta": beta, "split": split, "eval_set": eval_set, "metric": metric,
         "value": value, "provisional": provisional, "timestamp": utc_now(), "n_pos": n_pos, "notes": notes}
    if ci:
        r["ci_low"], r["ci_high"] = value - CI, value + CI
    validate(r)
    return r


ANCHOR_SETS = {
    ("outer_fold_all", "tpr_at_5"): 0.40,
    ("outer_fold_all", "auroc"): 0.85,
    ("P2_near_normal", "tpr_at_5"): 0.30,
    ("P3_hard_negatives", "tpr_at_5"): 0.45,
    ("P5_worst_group", "tpr_at_5"): 0.25,
    ("L2_P2_near_normal", "tpr_at_5"): 0.24,
    ("L2_hard", "tpr_at_5"): 0.52,
    ("P1_powerline_60_s2", "delta_tpr_at_5"): 0.03,
}


def anchor_rows(folds=(0, 1)) -> list[dict]:
    out = []
    for f in folds:
        for s in SEEDS:
            for (es, m), v in ANCHOR_SETS.items():
                out.append(row(f"anchor_rebaseline_f{f}_s{s}", es, m, v + 0.01 * s + 0.1 * f,
                               split=f"outer_fold_{f}", seed=s, n_pos=100 + f))
    return out


def arm_rows(arm: str, beta: str, bump: float) -> list[dict]:
    """An S4.1 arm on fold 0: 3 pretraining encoders x 3 head seeds."""
    out = []
    for ps in SEEDS:
        for hs in SEEDS:
            rid = f"obj_{arm}_b{beta}_s{ps}_f0_s{hs}"
            for (es, m), v in ANCHOR_SETS.items():
                out.append(row(rid, es, m, v + bump, model=f"{arm}_per_lead_b{beta}_f0_s{ps}", objective=arm,
                               beta=float(beta), seed=hs, notes="task=S4.1 policy=any_positive"))
    return out


def write(tmp: Path, rows: list[dict]) -> Path:
    p = tmp / "registry.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def cells(payload: dict, section: str, title_part: str = "") -> list[dict]:
    out = []
    for s in payload["sections"]:
        if s["id"] == section:
            for t in s["tables"]:
                if t["kind"] == "long" and title_part in t["title"]:
                    out += t["rows"]
    return out


def one(rows: list[dict], config_part: str, es: str, m: str) -> dict:
    hits = [r for r in rows if config_part in r["config"] and r["eval_set"] == es and r["metric"] == m]
    assert len(hits) == 1, hits
    return hits[0]


@pytest.fixture
def built(tmp_path: Path) -> dict:
    rows = anchor_rows()
    # A single-seed baseline: listed, never citable.
    rows += [row("baseline_resnet1d_f0_s0", "outer_fold_all", "tpr_at_5", 0.3, model="baseline_resnet1d",
                 objective="supervised", beta=None, notes="task=S3.4 policy=any_positive")]
    # Two run families sharing one registry key (the stmem_offshelf_sep case).
    for s in SEEDS:
        rows.append(row(f"stmem_offshelf_f0_s{s}", "outer_fold_all", "tpr_at_5", 0.41, model="stmem_offshelf",
                        objective="st_mem_offshelf", beta=None, seed=s, notes="task=S3.5 policy=any_positive"))
        rows.append(row(f"stmem_offshelf_sep_f0_s{s}", "outer_fold_all", "tpr_at_5", 0.20, model="stmem_offshelf",
                        objective="st_mem_offshelf", beta=None, seed=s, notes="task=S3.5 policy=any_positive"))
    # A downstream family whose seeds record two label policies: must block.
    for s, pol in zip(SEEDS, ("any_positive", "any_positive", "drop_conflicting")):
        rows.append(row(f"improve_head_mix_f0_s{s}", "outer_fold_all", "tpr_at_5", 0.5, seed=s,
                        split="outer_fold_0_head_mix", notes=f"task=S5.1 policy={pol}"))
    # A provisional family.
    for s in SEEDS:
        rows.append(row(f"ft_k4_lr1e-5_f0_s{s}", "outer_fold_all", "tpr_at_5", 0.43, model="ft_k4_lr1e-5",
                        objective="finetune", beta=None, seed=s, provisional=True, notes="task=S5.1"))
    # A selection-fold row that must never pool.
    rows.append(row("anchor_rebaseline_f0_s0", "outer_fold_all", "tpr_at_5", 0.99, split="inner_fold_1"))
    # S4.1 arms: one clearly better on everything, one clearly worse.
    rows += arm_rows("none", "0", -0.01) + arm_rows("contrastive_align", "0.25", 0.5)
    # S2.3 probes of the contrastive arm's encoders: one probe seed per encoder
    # (centred and the superseded uncentred cosine); the none arm has two only.
    for arm, beta, encoders in (("contrastive_align", "0.25", SEEDS), ("none", "0", SEEDS[:2])):
        for ps in encoders:
            model = f"{arm}_per_lead_b{beta}_f0_s{ps}"
            for es in ("S23_interlead_cosine_centred_cls", "S23_interlead_cosine_cls"):
                rows.append(row(f"repr2_{model}_f0_s0", es, "cosine", 0.8 + 0.01 * ps, model=model, objective=arm,
                                beta=float(beta), notes="task=S2.3 policy=any_positive"))
    reg = write(tmp_path, rows)
    return ht.build(reg, tmp_path / "out")


def test_outputs_and_header(built: dict, tmp_path: Path) -> None:
    md = (tmp_path / "out" / ht.MD_NAME).read_text()
    assert md.startswith("# 06")
    assert "GENERATED by `scripts/paper/handoff_tables.py`" in md
    assert f"registry rows: {built['registry_rows']}" in md
    assert "git sha:" in md
    js = json.loads((tmp_path / "out" / ht.JSON_NAME).read_text())
    assert js["registry_rows"] == built["registry_rows"]
    assert [s["id"] for s in js["sections"]] == ["1", "1b", "1c"] + [str(i) for i in range(2, 11)]  # 1b: D-067; 1c: D-092


def test_anchor_cell_is_mean_and_envelope_of_reporting_rows(built: dict) -> None:
    c = one(cells(built, "1", "Pooled"), "anchor", "outer_fold_all", "tpr_at_5")
    vals = [0.40 + 0.01 * s + 0.1 * f for f in (0, 1) for s in SEEDS]
    assert c["mean"] == pytest.approx(sum(vals) / len(vals))  # the inner-fold 0.99 row is excluded
    assert c["ci_low_min"] == pytest.approx(min(vals) - CI)
    assert c["ci_high_max"] == pytest.approx(max(vals) + CI)
    assert c["folds"] == [0, 1] and c["seeds"] == [0, 1, 2] and c["n_rows"] == 6
    assert c["n_pos_by_fold"] == {"0": [100], "1": [101]}
    assert c["status"] == "CITABLE" and c["citable"]
    assert built["dropped_nonreporting"] == 1


def test_perfold_table(built: dict) -> None:
    pf = [t for s in built["sections"] if s["id"] == "1" for t in s["tables"] if t["kind"] == "perfold"][0]
    r = [x for x in pf["rows"] if x["eval_set"] == "outer_fold_all" and x["metric"] == "tpr_at_5"][0]
    assert set(r["by_fold"]) == {"0", "1"}
    assert r["by_fold"]["1"]["mean"] == pytest.approx(0.51)


def test_single_seed_and_provisional_are_not_citable(built: dict) -> None:
    b = one(cells(built, "4", "Raw"), "ResNet", "outer_fold_all", "tpr_at_5")
    assert not b["citable"] and "<3 seeds" in b["status"]
    ft = one(cells(built, "6"), "fine-tune", "outer_fold_all", "tpr_at_5")
    assert not ft["citable"] and "provisional" in ft["status"]


def test_shared_registry_key_kept_apart(built: dict) -> None:
    raw = cells(built, "4", "Raw")
    native = one(raw, "native preprocessing", "outer_fold_all", "tpr_at_5")
    sep = one(raw, "SEP token", "outer_fold_all", "tpr_at_5")
    assert native["mean"] == pytest.approx(0.41) and sep["mean"] == pytest.approx(0.20)
    assert native["registry_key_shared_with"] == ["stmem_offshelf_sep"]
    assert any("stmem_offshelf_sep" in c for c in built["caveats"])


def test_mixed_policies_block_the_cell(built: dict) -> None:
    c = one(cells(built, "6"), "improve_head_mix", "outer_fold_all", "tpr_at_5")
    assert c["mean"] is None and not c["citable"] and "BLOCKED" in c["status"]


def test_missing_families_say_no_rows(built: dict, tmp_path: Path) -> None:
    pol = [t for s in built["sections"] if s["id"] == "3" for t in s["tables"]][0]
    assert pol["rows"]  # the anchor is the any_positive row
    base = [t for s in built["sections"] if s["id"] == "4" for t in s["tables"] if t["kind"] == "long"][0]
    assert any("Jidling" in m and ht.NO_ROWS in m for m in base["missing"])
    md = (tmp_path / "out" / ht.MD_NAME).read_text()
    assert ht.NO_ROWS in md
    assert "INCOMPLETE" in md  # no S4X stage-2 rows at all


def test_study_arm_pools_encoders(built: dict) -> None:
    c = one(cells(built, "5", "Head fits"), "S4.1 contrastive_align", "outer_fold_all", "tpr_at_5")
    assert c["n_rows"] == 9 and c["n_encoders"] == 3 and c["citable"]
    assert c["mean"] == pytest.approx(0.90)


def test_selection_rule(built: dict) -> None:
    sel = [t for s in built["sections"] if s["id"] == "9" for t in s["tables"] if t["title"].startswith("Selection")][0]
    raw, l2 = sel["rows"]
    assert raw["primary"] == "P2_near_normal" and l2["primary"] == "L2_P2_near_normal"
    # Anchor fold 0 = 3 rows only, never fold 1.
    assert raw["anchor"]["primary"]["n_rows"] == 3
    assert raw["anchor"]["primary"]["mean"] == pytest.approx(0.31)
    for s in (raw, l2):
        assert s["qualifiers"]["ci_low_mean"] == ["S4.1 contrastive_align β=0.25"]
        assert s["qualifiers"]["ci_low_min"] == ["S4.1 contrastive_align β=0.25"]
        none = [c for c in s["candidates"] if c["config"] == "S4.1 none β=0"][0]
        assert not none["qualifies_ci_low_mean"]


def test_empty_registry_does_not_crash(tmp_path: Path) -> None:
    payload = ht.build(write(tmp_path, []), tmp_path / "out")
    assert payload["registry_rows"] == 0
    md = (tmp_path / "out" / ht.MD_NAME).read_text()
    assert ht.NO_ROWS in md


def test_leaderboard_only_from_external_rows(built: dict) -> None:
    """Section 10 is built from registry rows filed under task=external_published
    (D-044); with none in the fixture it says so and prints no numbers."""
    lb = [s for s in built["sections"] if s["id"] == "10"][0]
    assert "D-044" in lb["title"]
    assert len(lb["tables"]) == 1 and lb["tables"][0]["text"].startswith("no rows yet")


def test_representation_cells_gated_at_arm_level(built: dict) -> None:
    """Pooled-arm S2.3 cells use build.arm_level_ready's gate: three encoders
    with one probe seed each are citable at the arm level, two are not, and
    the uncentred cosine is never citable (D-034)."""
    rep = cells(built, "5", "`cls`")
    centred = one(rep, "S4.1 contrastive_align", "S23_interlead_cosine_centred_cls", "cosine")
    assert centred["citable"] and centred["status"].startswith("CITABLE (arm level: 3 ")
    assert centred["mean"] == pytest.approx(0.81)
    two = one(rep, "S4.1 none", "S23_interlead_cosine_centred_cls", "cosine")
    assert not two["citable"] and "replicate(s) < 3" in two["status"]
    unc = one(rep, "S4.1 contrastive_align", "S23_interlead_cosine_cls", "cosine")
    assert not unc["citable"] and unc["status"].startswith("SUPERSEDED")


def test_inner_selection_split_is_not_a_reporting_fold(tmp_path: Path) -> None:
    """``outer_fold_<k>_inner<j>`` is selection inside fold k's training pool (D-050), not fold k."""
    for split, fold in (("outer_fold_2", 2), ("outer_fold_0_len7", 0), ("outer_fold_1_policy_drop_conflicting", 1),
                        ("outer_fold_3_s4x_anchorhead", 3), ("outer_fold_4_head_cb_demo_sam0p1", 4),
                        ("outer_fold_0_inner3", None), ("outer_fold_0_s4x_inner1", None), ("inner_fold_1", None)):
        assert ht.row_fold({"split": split}) == fold, split
    rows = anchor_rows(folds=(0,)) + [row("anchor_rebaseline_f0_s0", "outer_fold_all", "tpr_at_5", 0.99,
                                          split="outer_fold_0_inner3")]
    payload = ht.build(write(tmp_path, rows), tmp_path / "out")
    c = one(cells(payload, "1", "Pooled"), "anchor", "outer_fold_all", "tpr_at_5")
    assert c["n_rows"] == 3 and c["folds"] == [0] and c["mean"] == pytest.approx(0.41)
    assert payload["dropped_nonreporting"] == 1


def family_rows(family: str, model: str, objective: str, suffix: str, folds, bump: float) -> list[dict]:
    """A wave-0 style family: the anchor's values + ``bump`` on a D-020 suffixed split."""
    out = []
    for f in folds:
        for s in SEEDS:
            for (es, m), v in ANCHOR_SETS.items():
                out.append(row(f"{family}_f{f}_s{s}", es, m, v + 0.01 * s + 0.1 * f + bump, model=model,
                               objective=objective, split=f"outer_fold_{f}_{suffix}", seed=s,
                               notes="task=S4X policy=any_positive"))
    return out


def _paired(payload: dict, section: str, title_part: str) -> list[dict]:
    return [r for s in payload["sections"] if s["id"] == section for t in s["tables"]
            if t["kind"] == "paired" and title_part in t["title"] for r in t["rows"]]


def test_wave0_compared_like_with_like(tmp_path: Path) -> None:
    """Every reference cell pools exactly the folds of the cells beside it -- a five-fold wave-0 arm is never set
    against the anchor's fold 0 -- the demographic arms are referenced to anchor_demo, and the paired table
    matches fold and head seed."""
    five = (0, 1, 2, 3, 4)
    rows = anchor_rows(five)
    rows += family_rows("anchor_len7", "anchor_good_disco_len7", "mse_align", "len7", five, 0.002)
    rows += family_rows("cci", "anchor_good_disco", "mse_align_cci", "cci", (0, 1), -0.001)
    rows += family_rows("cci_demo", "anchor_good_disco", "mse_align_cci", "cci_demo", five, 0.05)
    rows += family_rows("anchor_demo", "anchor_good_disco", "mse_align", "demo", (0, 1, 2, 3), 0.04)
    rows += family_rows("s4x_mgc_llr", "mgc_good_disco", "mgc", "s4x_mgc", (0,), 0.0)
    payload = ht.build(write(tmp_path, rows), tmp_path / "out")
    es, m = "L2_P2_near_normal", "tpr_at_5"

    def anchor_mean(folds):
        vals = [ANCHOR_SETS[(es, m)] + 0.01 * s + 0.1 * f for f in folds for s in SEEDS]
        return sum(vals) / len(vals)

    w0 = [r for r in cells(payload, "7", "Wave 0 vs the anchor") if (r["eval_set"], r["metric"]) == (es, m)]
    refs = {r["config"]: r for r in w0 if r.get("fold_matched_reference")}
    assert set(refs) == {"anchor (re-baselined), folds 0–4", "anchor (re-baselined), folds 0–1"}
    assert refs["anchor (re-baselined), folds 0–4"]["n_rows"] == 15
    assert refs["anchor (re-baselined), folds 0–4"]["mean"] == pytest.approx(anchor_mean(five))
    assert refs["anchor (re-baselined), folds 0–1"]["folds"] == [0, 1]
    assert refs["anchor (re-baselined), folds 0–1"]["mean"] == pytest.approx(anchor_mean((0, 1)))
    l7 = one(w0, "L7", es, m)
    assert l7["folds"] == list(five) and l7["mean"] - refs["anchor (re-baselined), folds 0–4"]["mean"] == \
        pytest.approx(0.002)
    assert not any(c.endswith(", fold 0") for c in refs)  # the old fold-0-only anchor row is gone
    assert not any("demographics" in r["config"] or "CCI + demographics" in r["config"] for r in w0)

    demo = [r for r in cells(payload, "7", "demographic arms") if (r["eval_set"], r["metric"]) == (es, m)]
    one(demo, "CCI + demographics", es, m)
    ref = [r for r in demo if r.get("fold_matched_reference")]
    assert len(ref) == 1 and ref[0]["config"].startswith(ht.FAMILY_LABELS["anchor_demo"])
    # anchor_demo has no fold 4: the reference says so and is not citable rather than pooling fewer folds.
    assert ref[0]["folds"] == [0, 1, 2, 3] and not ref[0]["citable"]
    assert ref[0]["status"].startswith("NOT FOLD-MATCHED (reference has no rows on fold 4)")

    mgc = [r for r in cells(payload, "7", "MGC") if (r["eval_set"], r["metric"]) == (es, m)]
    mref = [r for r in mgc if r.get("fold_matched_reference")]
    assert [r["config"] for r in mref] == ["anchor (re-baselined), fold 0"] and mref[0]["n_rows"] == 3

    paired = {(r["config"], r["eval_set"]): r for r in _paired(payload, "7", "Wave 0 paired")}
    p = paired[(ht.FAMILY_LABELS["anchor_len7"], es)]
    assert p["n_pairs"] == 15 and p["mean_diff"] == pytest.approx(0.002) and p["reference"] == "anchor (re-baselined)"
    p = paired[(ht.FAMILY_LABELS["cci"], es)]
    assert p["n_pairs"] == 6 and p["mean_diff"] == pytest.approx(-0.001)
    p = paired[(ht.FAMILY_LABELS["cci_demo"], es)]
    assert p["n_pairs"] == 12 and p["mean_diff"] == pytest.approx(0.01)
    assert p["reference"] == ht.FAMILY_LABELS["anchor_demo"]
    md = (tmp_path / "out" / ht.MD_NAME).read_text()
    assert "| configuration | reference | eval_set |" in md and "Wave 0 vs the anchor (fold 0)" not in md


# --------------------------------------------------------------------------
# D-067: the journal model (arm C) section
# --------------------------------------------------------------------------


def journal_rows(folds=(0, 1)) -> list[dict]:
    """Arm C: one encoder per fold, reporting on its own fold, 3 head seeds; plus an inner-protocol run
    that must never pool, and S6/S2.3 rows."""
    out = []
    for f in folds:
        enc = f"own_cpilot_mse_per_lead_b1_f{f}_s0"
        for s in SEEDS:
            rid = f"own_outer_{enc}_f{f}_s{s}"
            for (es, m), v in ANCHOR_SETS.items():
                out.append(row(rid, es, m, v - 0.02 + 0.01 * s + 0.1 * f, model=enc, split=f"outer_fold_{f}", seed=s,
                               notes="task=S4.OWN policy=any_positive"))
            out.append(row(rid, "L2_P2n_code_near_normal", "tpr_at_5", 0.10 + 0.01 * s, model=enc,
                           split=f"outer_fold_{f}", seed=s, notes="task=S1.9 policy=any_positive backfill=1"))
            out.append(row(rid, "S66_all", "nnt", 3.0 + f, model=enc, split=f"outer_fold_{f}", seed=s,
                           notes="task=S6.6 policy=any_positive from_saved_preds=1"))
            out.append(row(f"repr_{enc}_f{f}_s{s}", "S23_interlead_cosine_centred_cls", "cosine", 0.33, model=enc,
                           split=f"outer_fold_{f}", seed=s, notes="task=S2.3 policy=any_positive"))
        out.append(row(f"own_inner3_{enc}_f{f}_s0", "outer_fold_all", "tpr_at_5", 0.99, model=enc,
                       split=f"outer_fold_{f}_inner3", notes="task=S4.OWN policy=any_positive"))
    return out


def test_journal_section_pools_fold_encoders_beside_the_anchor(tmp_path: Path) -> None:
    rows = anchor_rows() + journal_rows()
    for s in SEEDS:  # the anchor's S6.6 rows, so the S6 section has both
        for f in (0, 1):
            rows.append(row(f"anchor_rebaseline_f{f}_s{s}", "S66_all", "nnt", 2.0, split=f"outer_fold_{f}", seed=s,
                            notes="task=S6.6 policy=any_positive from_saved_preds=1"))
    payload = ht.build(write(tmp_path, rows), tmp_path / "out")
    sec = cells(payload, "1b", "Pooled")
    c = one(sec, "arm C (provenance-clean, journal model)", "outer_fold_all", "tpr_at_5")
    expect = [r for r in rows if r["run_id"].startswith("own_outer_") and r["eval_set"] == "outer_fold_all"
              and r["metric"] == "tpr_at_5"]
    assert c["n_rows"] == 6 and c["n_encoders"] == 2 and c["citable"]
    assert c["mean"] == pytest.approx(sum(r["value"] for r in expect) / 6)  # the inner-protocol 0.99 never pools
    a = one(sec, "anchor (re-baselined)", "outer_fold_all", "tpr_at_5")
    assert a["n_rows"] == 6
    assert one(sec, "arm C", "L2_P2n_code_near_normal", "tpr_at_5")["citable"]
    # Paired against the anchor on (fold, head seed).
    paired = [t for s in payload["sections"] if s["id"] == "1b" for t in s["tables"] if t["kind"] == "paired"][0]
    p = [r for r in paired["rows"] if r["eval_set"] == "outer_fold_all" and r["metric"] == "tpr_at_5"][0]
    assert p["n_pairs"] == 6 and p["mean_diff"] == pytest.approx(-0.02)
    # S2.3: the five-fold arm C probes are per-group citable (3 probe seeds per fold).
    rep = one(cells(payload, "1b", "S2.3"), "arm C", "S23_interlead_cosine_centred_cls", "cosine")
    assert rep["citable"] and rep["n_rows"] == 6
    # S6: the fold encoders are ONE configuration next to the anchor, not five families.
    s6 = cells(payload, "8", "S6.6")
    labels = [r["config"] for r in s6 if r["eval_set"] == "S66_all"]
    assert labels[:2] == ["anchor (re-baselined)", "arm C (provenance-clean, journal model)"]
    assert not any("own_outer" in lab for lab in labels)
    md = (tmp_path / "out" / ht.MD_NAME).read_text()
    assert "## 1b. Journal model: arm C (provenance-clean) beside the anchor" in md and "D-067" in md
