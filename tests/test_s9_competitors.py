"""Tests for the S9.competitors stream: the per-team JSON, the statistics, and the registration path."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.experiments import s9_competitors as C
from scripts.paper.ingest_published import slug as ingest_slug

REPO = Path(__file__).resolve().parents[1]
JSON_PATH = REPO / "data" / "external" / "cinc2025_entries.json"


@pytest.fixture(scope="module")
def doc():
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def published():
    return C.load_published()


# --------------------------------------------------------------------------
# JSON records
# --------------------------------------------------------------------------


def test_every_ranked_entry_has_a_record(doc, published):
    df = C.join(published, doc)
    missing = df.loc[df["ranked"] & ~df["has_record"], "team"].tolist()
    assert missing == [], f"ranked entries without a JSON record: {missing}"
    assert int(df["ranked"].sum()) == 39


def test_registry_model_matches_ingest_slug(doc):
    for e in doc["entries"]:
        assert e["registry_model"] == f"published_{ingest_slug(e['team'])}", e["team"]


def test_records_use_the_vocabulary(doc):
    voc = doc["vocabulary"]
    for e in doc["entries"] + [doc["journal_model"]]:
        m = e["method"]
        assert m["family"] in voc["family"], e["team"]
        assert m["pretraining"] in voc["pretraining"], e["team"]
        assert m["encoder_regime"] in voc["encoder_regime"], e["team"]
        if m["code15_labels"] is not None:
            assert m["code15_labels"] in voc["code15_labels"], e["team"]
        for t in m["label_handling"]:
            assert t in voc["label_handling"], (e["team"], t)
        for t in m["imbalance"]:
            assert t in voc["imbalance"], (e["team"], t)
        assert e["tag"] in doc["tags"], e["team"]
        assert e["sources"], e["team"]


def test_ranked_records_match_the_published_rank(doc, published):
    by_model = published.set_index("model")
    for e in doc["entries"]:
        if not e["ranked"]:
            continue
        row = by_model.loc[e["registry_model"]]
        assert int(row["rank"]) == e["rank"], e["team"]
        assert int(e["submission_id"]) == int(row["run_id"].removeprefix("published_")), e["team"]


def test_journal_model_is_not_a_challenge_entry(doc):
    j = doc["journal_model"]
    assert j["ranked"] is False and j["submission_id"] is None
    assert j["method"]["per_lead_model"] and j["method"]["encoder_regime"] == "frozen"
    assert j["method"]["demographics_input"] is False


def test_paper_reported_validation_agrees_with_the_registry(doc):
    """Each paper's hidden-validation score equals the registry's REDS-II validation row (rounding <= 0.005)."""
    from src.eval import registry as R
    val = {r["model"]: r["value"] for r in R.read() if r.get("objective") == "external_published"
           and r["split"] == "external_validation" and r["metric"] == "tpr_at_5"}
    checked = 0
    for e in doc["entries"]:
        hv = e["reported"].get("hidden_validation")
        if hv is None:
            continue
        assert e["registry_model"] in val, e["team"]
        assert abs(hv - val[e["registry_model"]]) <= 0.005, (e["team"], hv, val[e["registry_model"]])
        checked += 1
    assert checked >= 30
    # the JSON never stores a hidden-test score: those come from the registry only (rule 1)
    for e in doc["entries"]:
        assert not any(k.startswith("hidden_test") for k in e["reported"]), e["team"]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def _pairwise_psup(lab, s):
    a, b = s[lab == 1], s[lab == 0]
    tot = sum((x > y) + 0.5 * (x == y) for x, y in itertools.product(a, b))
    return tot / (len(a) * len(b))


def test_prob_superiority_matches_pairwise_count_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = np.round(rng.random(17), 1)  # forces ties
        lab = (rng.random(17) < 0.4).astype(int)
        if lab.sum() in (0, 17):
            continue
        assert C.prob_superiority(lab, s) == pytest.approx(_pairwise_psup(lab, s), abs=1e-12)


def test_permutation_p_bounds_and_extremes():
    s = np.arange(10, dtype=float)
    lab = np.array([0] * 5 + [1] * 5)
    p = C.permutation_p(lab, s, n_perm=20_000)
    # complete separation: exact two-sided p = 2 / C(10,5) = 0.0079
    assert p == pytest.approx(2 / 252, abs=0.004)
    lab2 = np.array([0, 1] * 5)
    assert 0.5 < C.permutation_p(lab2, s, n_perm=5_000) <= 1.0


def test_holm_is_monotone_and_bounded():
    p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}
    h = C.holm(p)
    assert h["a"] == pytest.approx(0.04)
    assert h["c"] == pytest.approx(0.09)
    assert h["b"] == pytest.approx(0.09)  # monotone: never below the previous adjusted value
    assert h["d"] == pytest.approx(0.5)
    assert all(0 <= v <= 1 for v in h.values())


def test_ours_position_counts(published):
    pos = C.ours_position(published)
    ours = published[published["model"] == C.OURS_MODEL].iloc[0]
    for c in C.COHORTS:
        col = f"tpr_at_5_{c}"
        assert pos[f"scored|{col}"]["entries_above"] == int((published[col] > ours[col]).sum())
        assert pos[f"scored|{col}"]["rank"] == pos[f"scored|{col}"]["entries_above"] + 1
    assert pos["scored|tpr_at_5_ELSA-Brasil"]["n"] == 65


def test_method_frames_exclude_declared_failures(doc, published):
    df = C.join(published, doc)
    dm = C.method_frame(df)
    assert not set(C.EXCLUDED_FROM_METHODS) & set(dm["team"])
    assert len(dm) == 37
    deep = C.deep_frame(df)
    assert not deep["handcrafted_features"].any()


def test_register_dry_run_writes_nothing(tmp_path, doc, published):
    df = C.join(published, doc)
    reg = tmp_path / "registry.jsonl"
    # copy only the external rows into a temporary registry so existing identities are honoured
    reg.write_text("")
    counts = C.register(df, tmp_path, dry_run=True, registry_path=reg, n_bootstrap=50)
    assert set(counts) == {"dry-run"}
    assert reg.read_text() == ""
    out = json.loads((tmp_path / "competitors_registry.json").read_text())
    keys = [s["key"] for s in out["stats"]]
    assert all(re.fullmatch(r"[^\s:]+", k) for k in keys)
    assert len(keys) == len(set((s["key"], s["metric"]) for s in out["stats"]))
    psup = [s for s in out["stats"] if s["metric"] == "auroc"]
    assert psup and all(0.0 <= s["value"] <= 1.0 for s in psup)
    assert all(s["ci_low"] <= s["value"] <= s["ci_high"] for s in psup if s["ci_low"] is not None)


def test_leaderboard_figure_builds(tmp_path):
    from scripts.paper.figs import fig_leaderboard as F
    paths = F.build(tmp_path)
    names = sorted(p.name for p in paths)
    assert names == ["leaderboard_supp.caption.md", "leaderboard_supp.pdf", "leaderboard_supp.png"]
    cap = (tmp_path / "leaderboard_supp.caption.md").read_text()
    assert "?" not in cap.split("**Sources.**")[0], "a caption count is missing from the registry"
    assert "S9.competitors" in cap


def test_leaderboard_feature_labels_use_each_features_own_denominator():
    """Panel (d) counts read 'with / analysed for that feature', not 'with / frame size' (papers can be silent)."""
    from scripts.paper.figs import fig_leaderboard as F
    F._load_stats()
    frame = int(F._lookup("cmp_deep_method_entries", "count")["value"])
    denominators = []
    for key, lab in F.FEATURE_ROWS:
        prefix = f"cmp_deep_feat_{key}"
        row = F._lookup(f"{prefix}_n_with", "count")
        assert row is not None, key
        label = F.feature_label(prefix, lab)
        assert label.endswith(f"({int(row['value'])}/{int(row['n_total'])})"), (key, label)
        denominators.append(int(row["n_total"]))
    assert max(denominators) == frame
    assert min(denominators) < frame, "no feature with unknown values: the denominator check is vacuous"


def test_field_2813_and_f32_sit_in_their_own_lanes_outside_the_swarm():
    """fig_field: 2813 is not in the swarm (drawn in its own lane), and no swarm point reaches the lanes."""
    from scripts.paper.figs import fig_field as FF
    from scripts.paper.figs import fig_leaderboard as F
    pub = F.published()
    for metric, dy in F.SWARM_DY.items():
        for i, (es, pos) in enumerate(FF.strip_positions(pub, metric, dy).items()):
            assert F.OURS_SUBMISSION not in pos, (metric, es)
            y = FF.row_y(i)
            lane_top = y + max(FF.LANE_2813, FF.LANE_F32) + 0.06
            assert all(py > lane_top for _, py in pos.values()), (metric, es)
