"""S4C wave A head variants (docs/journal/S4C_IMPROVE.md, D-073): H1/H2 head-training sources,
H3 LEACE source erasure (head, run, fit_final and container), and that the defaults change nothing."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import run as runmod  # noqa: E402
from src.models import heads as H  # noqa: E402
from src.train import head as TH  # noqa: E402


def _planted(n=900, L=3, D=16, seed=0):
    """Features whose mean depends on a 3-class source and (weaker) on a binary label."""
    rng = np.random.default_rng(seed)
    src = rng.integers(0, 3, size=n)
    y = (rng.random(n) < 0.3).astype(int)
    x = rng.normal(size=(n, L, D)) @ rng.normal(size=(D, D)) * 0.3
    shift = rng.normal(size=(3, L, D)) * 2.0
    x += shift[src] + 0.8 * y[:, None, None] * rng.normal(size=(1, L, D))
    return x.astype(np.float32), y, np.array(["CODE-15%", "PTB-XL", "SaMi-Trop"])[src]


# --- LEACE -------------------------------------------------------------------


def test_leace_removes_every_linear_trace_of_the_concept():
    x, y, src = _planted()
    eraser = H.ConceptErasure(H.EnsembleHead(n_leads=3, emb_dim=16), "leace_source", 3, 16).double()
    info = TH.fit_leace(eraser, torch.from_numpy(x), src)
    assert info["classes"] == ["CODE-15%", "PTB-XL", "SaMi-Trop"] and info["rank_per_lead"] == [2, 2, 2]
    assert info["max_abs_cross_cov_after"] < 1e-9 * max(1.0, info["max_abs_cross_cov_before"])
    with torch.no_grad():
        xe = eraser.transform(torch.from_numpy(x).double()).numpy()
    z = np.eye(3)[np.unique(src, return_inverse=True)[1]]
    for l in range(3):
        cov = (xe[:, l] - xe[:, l].mean(0)).T @ (z - z.mean(0)) / len(z)
        assert np.abs(cov).max() < 1e-8
    # a linear probe can no longer tell the sources apart (balanced accuracy at chance, 1/3)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    raw = LogisticRegression(max_iter=2000).fit(x.reshape(len(x), -1), src)
    era = LogisticRegression(max_iter=2000).fit(xe.reshape(len(x), -1), src)
    assert balanced_accuracy_score(src, raw.predict(x.reshape(len(x), -1))) > 0.95
    assert balanced_accuracy_score(src, era.predict(xe.reshape(len(x), -1))) < 0.45


def test_leace_matches_the_closed_form_on_one_lead():
    x, _, src = _planted(n=600, L=1, D=8, seed=3)
    eraser = H.ConceptErasure(H.EnsembleHead(n_leads=1, emb_dim=8), "leace_source", 1, 8).double()
    TH.fit_leace(eraser, torch.from_numpy(x), src)
    X = x[:, 0].astype(np.float64)
    Z = np.eye(3)[np.unique(src, return_inverse=True)[1]]
    Xc, Zc = X - X.mean(0), Z - Z.mean(0)
    S = Xc.T @ Xc / len(X)
    Sxz = Xc.T @ Zc / len(X)
    lam, V = np.linalg.eigh(S)
    W, Wp = (V / np.sqrt(lam)) @ V.T, (V * np.sqrt(lam)) @ V.T
    U, s, _ = np.linalg.svd(W @ Sxz, full_matrices=False)
    U = U[:, s > 1e-10 * s.max()]
    P = Wp @ U @ U.T @ W
    want = X - (X - X.mean(0)) @ P.T
    with torch.no_grad():
        got = eraser.transform(torch.from_numpy(x).double()).numpy()[:, 0]
    assert np.allclose(got, want, atol=1e-8)


def test_erasure_head_round_trips_through_its_spec():
    x, y, src = _planted(L=12, D=16, n=400)
    h = H.build_head("non_linear", n_leads=12, emb_dim=16, erase="leace_source")
    assert isinstance(h, H.ConceptErasure) and H.find_erasure(h) is h
    TH.fit_leace(h, torch.from_numpy(x), src)
    spec = H.head_spec(h)
    assert spec["erase"] == "leace_source"
    h2 = H.build_head(**spec)
    h2.load_state_dict(h.state_dict(), strict=True)
    h.eval(), h2.eval()
    with torch.no_grad():
        assert torch.equal(h(torch.from_numpy(x[:5])), h2(torch.from_numpy(x[:5])))
    with pytest.raises(RuntimeError, match="never fitted"):
        H.build_head(**spec)(torch.from_numpy(x[:2]))
    d = H.build_head("non_linear", n_leads=12, emb_dim=16, erase="leace_source", demographics=True)
    assert H.find_erasure(d) is not None and H.build_head(**H.head_spec(d)).spec() == d.spec()


def test_fit_head_with_erasure_and_defaults_unchanged():
    x, y, src = _planted(L=12, D=16, n=500)
    cfg = TH.HeadConfig(epochs=1, batch_size=50, erase="leace_source")
    head, log = TH.fit_head(x, y, cfg, seed=0, concept=src)
    assert isinstance(head, H.ConceptErasure) and log["erasure"]["rank_per_lead"] == [2] * 12
    with pytest.raises(ValueError, match="concept"):
        TH.fit_head(x, y, cfg, seed=0)
    base, log0 = TH.fit_head(x, y, TH.HeadConfig(epochs=1, batch_size=50), seed=0)
    assert type(base) is H.EnsembleHead and log0["erasure"] is None
    for bad in ({"erase": "nope"}, {"train_sources": "CODE-15%"}, {"train_sources": []},
                {"erase": "leace_source", "input_norm": "standardise"}):
        with pytest.raises(ValueError):
            TH.HeadConfig(**bad)


# --- the defaults change nothing ----------------------------------------------


@pytest.mark.parametrize("cfg_rel,run_id", [
    ("configs/anchor_rebaseline.yaml", "anchor_rebaseline_f0_s0"),
    ("configs/own_encoder_heads/own_cpilot_mse_per_lead_b1_f1_s0_outer.yaml",
     "own_outer_own_cpilot_mse_per_lead_b1_f1_s0_f1_s0"),
])
def test_base_configs_hash_and_plan_as_before(cfg_rel, run_id):
    """The anchor and the arm C base head configs keep their config_sha and their training rows."""
    run_json = REPO / "results" / "runs" / run_id / "run.json"
    if not run_json.is_file() or not (REPO / cfg_rel).is_file():
        pytest.skip("recorded run not on this host")
    rec = json.loads(run_json.read_text())
    cfg, _, sha = runmod.load_config(REPO / cfg_rel)
    assert sha == rec["config_sha"]
    hc = TH.HeadConfig.from_dict(cfg["head"])
    assert hc.train_sources is None and hc.erase == "none" and hc.neg_weighting is None  # wave B H4 too
    assert hc.aug_views == 0  # wave B H5
    assert hc.kind == "non_linear" and cfg["feature_kind"] == "cls"  # wave B H6 (attn_pool on tokens) is opt-in
    meta = runmod.load_world(cfg)
    lab = runmod.select_labels(meta, cfg["label_policy"])
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    rows = runmod.plan_rows(meta, cfg, int(rec["outer_fold"]), int(rec["seed"]))
    assert len(rows["train"]) == rec["n_train"] and len(rows["test"]) == rec["n_test"]
    assert runmod.concept_inputs(meta, rows["train"], hc.erase) == {}
    assert runmod.tailneg_inputs(meta, rows["train"], hc.neg_weighting, int(rec["outer_fold"])) == {}
    assert runmod.aug_inputs(cfg, meta, rows["train"], hc.aug_views, int(rec["outer_fold"])) == {}


# --- src.run end to end on the mini world ----------------------------------------


def test_run_train_sources_and_erasure(tmp_path):
    from test_run import make_config, make_world

    make_world(tmp_path)
    base = dict(eval=dict(battery=False, n_bootstrap=5, point_permutations=20))
    s1 = runmod.run(make_config(tmp_path, run_name="h1", head=dict(epochs=2, batch_size=50,
                                                                    train_sources=["CODE-15%", "SaMi-Trop"]),
                                **base), seed=0, outer_fold=1, verbose=False)
    tr = pd.read_parquet(tmp_path / "runs" / "h1_f1_s0" / "preds_train_pool_f1.parquet")
    assert set(tr.source) == {"CODE-15%", "SaMi-Trop"} and s1["n_train_by_source"].get("PTB-XL") is None
    s2 = runmod.run(make_config(tmp_path, run_name="h2", head=dict(epochs=2, batch_size=50,
                                                                    train_sources=["CODE-15%"]), **base),
                    seed=0, outer_fold=1, verbose=False)
    assert set(s2["n_train_by_source"]) == {"CODE-15%"}
    te = pd.read_parquet(tmp_path / "runs" / "h2_f1_s0" / "preds_outer_fold_all.parquet")
    assert {"PTB-XL", "SaMi-Trop"} <= set(te.source)  # scoring is unchanged
    s3 = runmod.run(make_config(tmp_path, run_name="h3", head=dict(epochs=2, batch_size=50, erase="leace_source"),
                                **base), seed=0, outer_fold=1, verbose=False)
    assert s3["head_log"]["erasure"]["classes"] == ["CODE-15%", "PTB-XL", "SaMi-Trop"]
    blob = torch.load(tmp_path / "runs" / "h3_f1_s0" / "head.pt", weights_only=True)
    assert blob["spec"]["erase"] == "leace_source"


# --- the container ------------------------------------------------------------------


def test_container_serves_an_erasure_head_behind_its_manifest_key(tmp_path):
    from scripts.container import export_model as EM
    from src.container import journal_model as JM

    smoke = tmp_path / "smoke"
    assert EM.main(["--out", str(smoke), "--from-anchor", "--tiny-encoder", "--binarization",
                    "logit_threshold:0.0", "--seed", "2"]) == 0
    emb = int(json.loads((smoke / "journal_manifest.json").read_text())["slots"][0]["encoder_arch"]["embed_dim"])
    x, y, src = _planted(L=12, D=emb, n=300)
    head = H.build_head("non_linear", n_leads=12, emb_dim=emb, erase="leace_source")
    TH.fit_leace(head, torch.from_numpy(x), src)
    run_dir = tmp_path / "fit"
    run_dir.mkdir()
    runmod.save_head(run_dir, head, "non_linear", "cls")
    shutil.copyfile(smoke / "encoder.pt", run_dir / "encoder.pt")
    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final={run_dir}", "--binarization", "logit_threshold:0.0"]) == 0
    m = json.loads((out / "journal_manifest.json").read_text())
    assert m["slots"][0]["erase"] == "leace_source"
    model = JM.JournalModel.load(out, device="cpu")
    loaded = model.heads["final"]
    assert isinstance(loaded, H.ConceptErasure)
    head.eval()
    with torch.no_grad():
        assert torch.allclose(loaded(torch.from_numpy(x[:4])), head(torch.from_numpy(x[:4])))
    # the manifest key must agree with the head file
    m["slots"][0].pop("erase")
    (out / "journal_manifest.json").write_text(json.dumps(m))
    with pytest.raises(JM.ManifestError, match="erase"):
        JM.JournalModel.load(out, device="cpu")
    m["slots"][0]["erase"] = "bogus"
    with pytest.raises(JM.ManifestError):
        JM.validate_manifest(m)
