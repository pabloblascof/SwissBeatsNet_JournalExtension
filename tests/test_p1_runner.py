"""src/compass/p1_runner.py and src.data.signals.preprocess_array.

Real-data parts use the converted SaMi-Trop records under ``data/wfdb/samitrop``
(skipped when absent). Every artefact goes to ``tmp_path``: the P1 cache, the
run directory and the registry are never the project's own.

Labels on the SaMi-Trop smoke records are *synthetic* (alternating 0/1): the
cohort is 100% positive, and the runner needs both classes to produce a
``tpr_at_5``. Nothing here is a result.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.compass import p1_corruptions as P
from src.compass import p1_runner as PR
from src.data import signals as S
from src.eval import registry as R

REPO = Path(__file__).resolve().parents[1]
WFDB = REPO / "data" / "wfdb"
SAMI = WFDB / "samitrop"
TEST_DEVICE = os.environ.get("SBN_TEST_DEVICE", "cpu")


def _sami_records(n: int) -> list[str]:
    if not SAMI.is_dir():
        return []
    heas = sorted(p.stem for p in SAMI.iterdir() if p.suffix == ".hea")
    return [f"samitrop/{r}" for r in heas[:n]]


def _first_records(subdir: str, n: int, scan: int = 200) -> list[str]:
    """Up to ``n`` records of ``data/wfdb/<subdir>`` (``code_15/<exam>``, ``ptbxl/00000/<rec>``).

    CODE-15% has 685k directory entries, so only the first ``scan`` headers
    that ``os.scandir`` yields are sorted; any record must be bit-exact, so
    which ones is immaterial.
    """
    root = WFDB / subdir
    if not root.is_dir():
        return []
    found: list[str] = []
    with os.scandir(root) as it:
        for e in it:
            if e.name.endswith(".hea"):
                found.append(f"{subdir}/{e.name[:-4]}")
                if len(found) >= scan:
                    break
    return sorted(found)[:n]


needs_sami = pytest.mark.skipif(len(_sami_records(40)) < 40, reason="samitrop WFDB not on disk")


@pytest.fixture(scope="module")
def pinned():
    """The anchor's neurokit pipeline is ~70x slower unpinned on a loaded 80-core host."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        yield


# --------------------------------------------------------------------------- #
# preprocess_array == preprocess_record
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("corpus, records, fs_want", [
    pytest.param("samitrop", _sami_records(30), 400, marks=needs_sami, id="samitrop-400Hz-pad"),
    pytest.param("ptbxl", _first_records("ptbxl/00000", 5), 500,
                 marks=pytest.mark.skipif(len(_first_records("ptbxl/00000", 5)) < 5, reason="ptbxl WFDB not on disk"),
                 id="ptbxl-500Hz-trim"),
    pytest.param("code_15", _first_records("code_15", 5), 400,
                 marks=pytest.mark.skipif(len(_first_records("code_15", 5)) < 5, reason="code_15 WFDB not on disk"),
                 id="code15-400Hz"),
])
def test_preprocess_array_equals_preprocess_record_on_30_records(pinned, corpus, records, fs_want):
    """Bit-exact on every corpus: the pad branch (7.3/10.2 s at 400 Hz) and the trim branch (10 s at 500 Hz)."""
    from src.data.metadata import official_helper

    helper = official_helper()
    for rec in records:
        x, _fields = helper.load_signals(str(WFDB / rec))
        fs = S.read_sampling_rate(WFDB, rec)
        assert fs == fs_want, rec
        a = PR.load_raw(WFDB, rec)
        assert a[1] == fs and np.array_equal(a[0], x)
        got = S.preprocess_array(x, fs)
        want = S.preprocess_record(WFDB, rec)
        assert got.dtype == np.float32 and got.shape == (2250, 12)
        assert np.array_equal(got, want), rec


def test_preprocess_array_short_and_long_inputs_follow_the_anchor_rule(pinned):
    rng = np.random.default_rng(0)
    # 7.3 s at 400 Hz -> 1825 samples at 250 Hz, symmetric zero pad to 2250.
    x = rng.standard_normal((2920, 12))
    y = S.preprocess_array(x, 400)
    assert y.shape == (2250, 12)
    left = (2250 - 1825) // 2
    assert np.all(y[:left] == 0) and np.all(y[-(2250 - 1825 - left):] == 0)
    assert np.abs(y[left:left + 1825]).sum() > 0
    # 12 s at 500 Hz -> 3000 samples, trimmed to the first 2250.
    z = S.preprocess_array(rng.standard_normal((6000, 12)), 500)
    assert z.shape == (2250, 12) and np.abs(z[-1]).sum() > 0
    with pytest.raises(ValueError):
        S.preprocess_array(rng.standard_normal((100, 8)), 400)


# --------------------------------------------------------------------------- #
# corruption is a pure function of the record id
# --------------------------------------------------------------------------- #


def test_corrupt_one_reproduces_apply_suite_cells():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4096, 12)) * 0.5
    rec = "code_15/1234567"
    suite = P.apply_suite(x, 400, P.make_rng(P.record_seed_from_id(rec)))
    for (name, tier), (y, _fs) in suite.items():
        assert np.array_equal(PR.corrupt_one(x, 400, rec, name, tier), y), (name, tier)
    # a different record id gives a different realisation
    assert not np.array_equal(PR.corrupt_one(x, 400, "code_15/7654321", "powerline_50", 2),
                              suite[("powerline_50", 2)][0])


def test_variant_names_roundtrip():
    names = PR.variant_names()
    assert names[0] == "clean" and len(names) == 1 + 7 * 3
    assert names[1:4] == ["resample_s1", "resample_s2", "resample_s3"]
    assert PR.parse_variant("baseline_wander_s2") == ("baseline_wander", 2)
    assert PR.parse_variant("clean") == (None, None)
    assert PR.variant_names(("lead_dropout",), (3, 1)) == ["clean", "lead_dropout_s1", "lead_dropout_s3"]
    with pytest.raises(KeyError):
        PR.variant_names(("nope",))
    with pytest.raises(ValueError):
        PR.parse_variant("powerline_50_sx")


# --------------------------------------------------------------------------- #
# subsample
# --------------------------------------------------------------------------- #


def _synthetic_meta(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.6, 0.1, 0.3])
    label = np.where(source == "SaMi-Trop", 1.0, np.where(source == "PTB-XL", 0.0, (rng.random(n) < 0.1).astype(float)))
    label[rng.random(n) < 0.02] = np.nan  # dropped by the policy
    return pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": source, "label": label,
                         "outer_fold": rng.integers(0, 5, n)})


def test_select_subsample_composition_and_determinism():
    meta = _synthetic_meta()
    k = 2
    rows = PR.select_subsample(meta, k, max_negatives=200, seed=0)
    sub = meta.iloc[rows]
    assert np.all(np.diff(rows) > 0)
    assert (sub["outer_fold"] == k).all() and sub["label"].notna().all()
    fold = meta[(meta.outer_fold == k) & meta.label.notna()]
    assert (sub["label"] == 1).sum() == (fold["label"] == 1).sum()  # every positive
    assert (sub["label"] == 0).sum() == 200
    # stratified: negative shares match the fold's within rounding
    neg_fold = fold[fold.label == 0]["source"].value_counts(normalize=True)
    neg_sub = sub[sub.label == 0]["source"].value_counts(normalize=True)
    for s in neg_fold.index:
        assert abs(neg_fold[s] - neg_sub.get(s, 0.0)) < 0.02
    assert np.array_equal(rows, PR.select_subsample(meta, k, max_negatives=200, seed=0))
    assert not np.array_equal(rows, PR.select_subsample(meta, k, max_negatives=200, seed=1))
    # more negatives than exist -> all of them; zero -> positives only
    all_rows = PR.select_subsample(meta, k, max_negatives=10**6, seed=0)
    assert len(all_rows) == len(fold)
    pos_only = PR.select_subsample(meta, k, max_negatives=0, seed=0)
    assert (meta.iloc[pos_only]["label"] == 1).all() and len(pos_only) == (fold.label == 1).sum()
    info = PR.subsample_summary(meta, rows, k, 200, 0, "any_positive")
    assert info["n"] == len(rows) and info["n_neg"] == 200 and set(info["by_source"]) <= {"CODE-15%", "SaMi-Trop", "PTB-XL"}
    assert info["records_sha256"] == S.records_sha256(meta["record"].tolist())


# --------------------------------------------------------------------------- #
# build + score end to end on 40 SaMi-Trop records
# --------------------------------------------------------------------------- #

N_SMOKE, N_OUTER, N_INNER, DIM = 40, 3, 4, 64
K = 1
ENC_ID = "tiny_p1_test"


def _make_world(tmp_path):
    """Metadata with the contract columns for 40 real records, all in outer fold K, synthetic labels."""
    from src.data.metadata import COLUMNS

    records = _sami_records(N_SMOKE)
    n = len(records)
    rng = np.random.default_rng(0)
    label = (np.arange(n) % 2).astype(float)
    exam = np.array([int(r.split("/")[-1]) for r in records])
    patient = [f"samitrop:{e}" for e in exam]
    meta = pd.DataFrame({
        "record": records, "source": "SaMi-Trop", "exam_id": exam, "patient_key": patient,
        "age": rng.uniform(30, 80, n), "sex": rng.choice(["Male", "Female"], n),
        "chagas_raw": label.astype(int), "ever_positive": label.astype(int),
        "label_any_positive": label, "label_majority_pos": label, "label_majority_neg": label,
        "label_drop_conflicting": label, "label_exam_level": label,
        "1dAVb": np.nan, "RBBB": np.nan, "LBBB": np.nan, "SB": np.nan, "ST": np.nan, "AF": np.nan,
        "normal_ecg": rng.choice([0.0, 1.0], n), "n_abnormal": np.nan, "near_normal_six": np.nan,
        "label_provenance": "synthetic_test", "fs": 400, "n_samples": 2920, "duration_s": 7.3,
        "age_band": rng.choice(["<40", "40-60", ">60"], n), "outer_fold": -1, "inner_fold": -1,
    })
    assert list(meta.columns) == COLUMNS
    splits = {"version": 1, "seed": 1, "n_outer": N_OUTER, "n_inner": N_INNER, "stratify": ["source"],
              "sha256_of_patient_table": "x", "outer": {p: K for p in patient},
              "inner": {p: i % N_INNER for i, p in enumerate(patient)}}
    (tmp_path / "cache").mkdir()
    meta.to_parquet(tmp_path / "cache" / "metadata.parquet", index=False)
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    return meta


def _tiny_encoder(tmp_path):
    from src.objectives.model import build_st_mem, save_encoder

    arch = {"seq_len": 2250, "patch_size": 50, "embed_dim": DIM, "depth": 1, "num_heads": 2,
            "decoder_embed_dim": 32, "decoder_depth": 1, "decoder_num_heads": 2, "mlp_ratio": 2}
    torch.manual_seed(0)
    enc = build_st_mem(arch, num_leads=1)
    enc.arch = arch
    enc.mode = "per_lead"
    path = save_encoder(enc, tmp_path / "runs" / ENC_ID / "encoder.pt")
    return enc, path


def _make_run(tmp_path, run_name="p1mini", label_policy="any_positive"):
    from src.models.heads import EnsembleHead
    from src.run import load_config, save_head

    cfg = dict(
        run_name=run_name, model=ENC_ID, objective="mse_align", beta=0.5, label_policy=label_policy,
        outer_fold=K, head=dict(kind="non_linear", epochs=1),
        eval=dict(battery=True, n_bootstrap=10, ci_permutations=4, point_permutations=50,
                  interior_point_permutations=8, metrics=["tpr_at_5", "auroc"]),
        splits=str(tmp_path / "splits.json"), metadata=str(tmp_path / "cache" / "metadata.parquet"),
        features_root=str(tmp_path / "cache" / "features"), results_root=str(tmp_path / "runs"),
        registry_path=str(tmp_path / "registry.jsonl"), provisional=True, task="S0.1",
    )
    run_dir = tmp_path / "runs" / f"{run_name}_f{K}_s0"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    _cfg, _text, sha = load_config(run_dir / "config.yaml")
    (run_dir / "run.json").write_text(json.dumps({"run_id": run_dir.name, "seed": 0, "outer_fold": K,
                                                  "config_sha": sha, "git_sha": "test"}))
    torch.manual_seed(1)
    save_head(run_dir, EnsembleHead(12, DIM, "non_linear"), "non_linear", "cls")
    return run_dir, sha


@needs_sami
def test_build_and_score_end_to_end(tmp_path, pinned):
    meta = _make_world(tmp_path)
    enc, ckpt = _tiny_encoder(tmp_path)
    out_root = tmp_path / "cache" / "features"
    corrs, tiers = ("powerline_50", "lead_dropout"), (1, 3)

    from src.run import load_world, select_labels
    world = load_world({"metadata": str(tmp_path / "cache" / "metadata.parquet"), "splits": str(tmp_path / "splits.json")})
    lab = select_labels(world, "any_positive")
    world["label"] = np.nan
    world.loc[lab.index, "label"] = lab["label"].astype(float)
    assert (world["outer_fold"] == K).all()

    summary = PR.build_p1_features(ENC_ID, world, K, WFDB, out_root, TEST_DEVICE, encoder=enc,
                                   corruptions=corrs, tiers=tiers, jobs=4, batch_size=16,
                                   encoder_sha256="f" * 64, max_negatives=15, seed=0, chunk_size=3,
                                   label_policy="any_positive")
    d = PR.p1_dir(out_root, ENC_ID, K)
    assert summary["complete"] and summary["n_failed"] == 0
    assert summary["variants"] == ["clean", "powerline_50_s1", "powerline_50_s3", "lead_dropout_s1", "lead_dropout_s3"]
    assert summary["rate_preprocess_variant_rec_per_s"] > 0 and summary["rate_encode_variant_rec_per_s"] > 0
    # Bounded producer: 35 rows in slices of 2 x batch_size = 32 -> two slices; the CPU
    # rate is the pool's own time, which is at most the pool's wall time.
    assert summary["slice_rows"] == 32 and summary["n_slices"] == 2 and summary["n_rows_built"] == 35
    assert 0 < summary["seconds_preprocess"] <= summary["seconds_pool_wall"] + 1e-6
    assert summary["n_variant_records_preprocessed"] == summary["n_variant_records_encoded"] == 35 * 5
    rows, info = PR.read_subsample(d)
    assert info["n_pos"] == 20 and info["n_neg"] == 15 and len(rows) == 35
    assert info["by_source"] == {"SaMi-Trop": {"n": 35, "n_pos": 20, "n_neg": 15}}
    for v in summary["variants"]:
        m = PR.read_variant_meta(d, v)
        assert m["complete"] and m["shape"] == [35, 12, DIM] and m["sha256"] == "f" * 64
        assert (d / f"{v}.cls.f32").stat().st_size == 35 * 12 * DIM * 4
    assert PR.read_variant_meta(d, "lead_dropout_s3")["parameters"] == P.LeadDropout.parameters(3)
    assert PR.read_variant_meta(d, "clean")["parameters"] is None
    assert json.loads((d / "meta.json").read_text())["suite"]["powerline_50"]["1"]

    # The cache is what the anchor path would compute: clean features == encode(preprocess_record).
    from src.models.anchor import encode
    clean_mm, _ = PR.open_variant(d, "clean", "cls")
    i = 7
    x = torch.from_numpy(S.preprocess_record(WFDB, world["record"].iloc[rows[i]])[None])
    want = encode(enc.to(TEST_DEVICE), x.to(TEST_DEVICE))["cls"][0].cpu().numpy()
    assert np.allclose(clean_mm[i], want, atol=1e-5)
    # and a corrupted variant differs from clean
    dropout_mm, _ = PR.open_variant(d, "lead_dropout_s3", "cls")
    assert not np.allclose(dropout_mm[i], clean_mm[i])

    # Resume: nothing to do, no pool started.
    again = PR.build_p1_features(ENC_ID, world, K, WFDB, out_root, TEST_DEVICE, encoder=enc,
                                 corruptions=corrs, tiers=tiers, jobs=4)
    assert again["complete"] and again["todo_variants"] == []
    # Another fold's subsample is refused as this fold's cache.
    with pytest.raises(ValueError):
        PR.check_subsample_matches(world.iloc[::-1].reset_index(drop=True), info)

    # Failed rows are retried. Mark row 3 of one complete variant as failed (done==2,
    # zero features) and row 5 of another as never done (done==0, so incomplete).
    v_fail, v_todo, r_fail, r_todo = "powerline_50_s1", "lead_dropout_s1", 3, 5
    keep_fail = np.array(PR.open_variant(d, v_fail, "cls")[0][r_fail])
    keep_todo = np.array(PR.open_variant(d, v_todo, "mean")[0][r_todo])
    for v, r, code in ((v_fail, r_fail, 2), (v_todo, r_todo, 0)):
        done = S.open_done_bitmap(d / v, 35, mode="r+")
        done[r] = code
        done.flush()
        mm = np.memmap(d / f"{v}.cls.f32", dtype=np.float32, mode="r+", shape=(35, 12, DIM))
        mm[r] = 0.0
        mm.flush()
        PR._write_variant_meta(d, v, done, n=35, width=DIM, encoder_id=ENC_ID, encoder_sha256="f" * 64, subsample=info)
    assert PR.read_variant_meta(d, v_fail)["complete"] and PR.read_variant_meta(d, v_fail)["failed_rows"] == [r_fail]
    assert not PR.read_variant_meta(d, v_todo)["complete"]
    # Default: the incomplete variant is reopened and its todo row rebuilt; the
    # complete-with-failures one is left alone.
    third = PR.build_p1_features(ENC_ID, world, K, WFDB, out_root, TEST_DEVICE, encoder=enc,
                                 corruptions=corrs, tiers=tiers, jobs=2, batch_size=16)
    assert third["todo_variants"] == [v_todo] and third["n_rows_built"] == 1 and third["complete"]
    assert np.allclose(PR.open_variant(d, v_todo, "mean")[0][r_todo], keep_todo, atol=1e-5)
    assert PR.read_variant_meta(d, v_fail)["failed_rows"] == [r_fail]
    # retry_failed: the failed row is rebuilt and comes back identical (deterministic corruption).
    fourth = PR.build_p1_features(ENC_ID, world, K, WFDB, out_root, TEST_DEVICE, encoder=enc,
                                  corruptions=corrs, tiers=tiers, jobs=2, batch_size=16, retry_failed=True)
    assert fourth["todo_variants"] == [v_fail] and fourth["n_rows_built"] == 1 and fourth["n_failed"] == 0
    m = PR.read_variant_meta(d, v_fail)
    assert m["complete"] and m["failed_rows"] == [] and m["n_failed"] == 0
    assert np.allclose(PR.open_variant(d, v_fail, "cls")[0][r_fail], keep_fail, atol=1e-5)

    # --- score ---
    run_dir, sha = _make_run(tmp_path)
    registry = tmp_path / "registry.jsonl"
    with pytest.raises(ValueError):
        PR.score_p1(run_dir, ENC_ID, K + 1, TEST_DEVICE, out_root=out_root)
    with pytest.raises(ValueError):
        PR.score_p1(run_dir, "anchor_good_disco", K, TEST_DEVICE, out_root=out_root)
    # Only 4 of the 21 cells are built: P1_worst is not "worst over corruptions and
    # tiers", so registering is refused (naming the missing cells) unless allowed.
    with pytest.raises(RuntimeError, match=r"4/21.*resample_s1"):
        PR.score_p1(run_dir, ENC_ID, K, TEST_DEVICE, out_root=out_root, verbose=False)
    assert not registry.exists()
    frames = PR.score_p1(run_dir, ENC_ID, K, TEST_DEVICE, out_root=out_root, verbose=False, allow_partial=True)
    assert set(frames) == {"P1_powerline_50_s1", "P1_powerline_50_s3", "P1_lead_dropout_s1", "P1_lead_dropout_s3"}
    f = frames["P1_lead_dropout_s3"]
    assert list(f.columns[:5]) == ["record", "patient_key", "source", "label", "score"]
    assert "clean_score" in f.columns and len(f) == 35 and set(f["label"]) == {0, 1}
    assert not np.allclose(f["score"], f["clean_score"])
    assert (run_dir / "preds_P1_clean.parquet").exists() and (run_dir / "preds_P1_lead_dropout_s3.parquet").exists()

    rows_reg = list(R.read(registry))
    assert rows_reg
    by_set = {}
    for r in rows_reg:
        by_set.setdefault(r["eval_set"], set()).add(r["metric"])
    assert set(by_set) == set(frames) | {"P1_worst"}
    for name in frames:
        assert by_set[name] == {"tpr_at_5", "auroc", "delta_tpr_at_5"}
    assert by_set["P1_worst"] == {"tpr_at_5"}
    for r in rows_reg:
        assert "task=S2.4" in r["notes"] and "policy=any_positive" in r["notes"]
        assert "n_variants=4/21" in r["notes"] and "subsample_policy=" not in r["notes"]
        assert r["run_id"] == run_dir.name and r["split"] == f"outer_fold_{K}"
        assert r["model"] == ENC_ID and r["objective"] == "mse_align" and r["beta"] == 0.5
        assert r["config_sha"] == sha and r["provisional"] is True and r["seed"] == 0
    worst = [r for r in rows_reg if r["eval_set"] == "P1_worst"][0]
    assert "worst corruption/tier=P1_" in worst["notes"]
    delta = [r for r in rows_reg if r["metric"] == "delta_tpr_at_5"]
    assert len(delta) == 4 and all(r["n_pos"] == 20 for r in delta)
    p1json = json.loads((run_dir / "p1.json").read_text())
    assert p1json["n_registry_rows"] == len(rows_reg) and p1json["encoder_sha256"] == "f" * 64
    assert len(p1json["missing_variants"]) == 17 and p1json["allow_partial"] and p1json["subsample_policy"] is None

    # Append-only registry: a second scoring is refused unless forced, and then noted.
    from src.run import ExistingRunError
    with pytest.raises(ExistingRunError):
        PR.score_p1(run_dir, ENC_ID, K, TEST_DEVICE, out_root=out_root, verbose=False, allow_partial=True)
    PR.score_p1(run_dir, ENC_ID, K, TEST_DEVICE, out_root=out_root, force=True, verbose=False, allow_partial=True)
    rows2 = list(R.read(registry))
    assert len(rows2) == 2 * len(rows_reg)
    assert all("supersedes P1 rows" in r["notes"] for r in rows2[len(rows_reg):])

    # A run under another label policy than the subsample's gets the mismatch noted.
    run_dir2, _ = _make_run(tmp_path, run_name="p1other", label_policy="majority_tie_positive")
    PR.score_p1(run_dir2, ENC_ID, K, TEST_DEVICE, out_root=out_root, verbose=False, allow_partial=True)
    rows3 = [r for r in R.read(registry) if r["run_id"] == run_dir2.name]
    assert rows3 and all("policy=majority_tie_positive" in r["notes"] and "subsample_policy=any_positive" in r["notes"]
                         for r in rows3)
    assert json.loads((run_dir2 / "p1.json").read_text())["subsample_policy"] == "any_positive"


@needs_sami
def test_cli_build_and_score_smoke(tmp_path, pinned, monkeypatch):
    """The two subcommands through main() with a checkpoint on disk."""
    _make_world(tmp_path)
    enc, ckpt = _tiny_encoder(tmp_path)
    out_root = tmp_path / "cache" / "features"
    rc = PR.main(["build", "--encoder-id", ENC_ID, "--outer-fold", str(K), "--device", TEST_DEVICE,
                  "--encoder-ckpt", str(ckpt), "--metadata", str(tmp_path / "cache" / "metadata.parquet"),
                  "--splits", str(tmp_path / "splits.json"), "--wfdb", str(WFDB), "--out-root", str(out_root),
                  "--corruptions", "calibration", "--tiers", "2", "--jobs", "3", "--max-negatives", "5",
                  "--batch-size", "8"])
    assert rc == 0
    d = PR.p1_dir(out_root, ENC_ID, K)
    m = PR.read_variant_meta(d, "calibration_s2")
    assert m["complete"] and m["n"] == 25 and len(m["sha256"]) == 64
    run_dir, _ = _make_run(tmp_path)
    with pytest.raises(RuntimeError):  # one cell of 21: P1_worst is refused without --allow-partial
        PR.main(["score", "--run-id", run_dir.name, "--results-root", str(tmp_path / "runs"),
                 "--out-root", str(out_root), "--device", TEST_DEVICE])
    rc = PR.main(["score", "--run-id", run_dir.name, "--results-root", str(tmp_path / "runs"),
                  "--out-root", str(out_root), "--device", TEST_DEVICE, "--allow-partial"])
    assert rc == 0
    reg = list(R.read(tmp_path / "registry.jsonl"))
    assert {r["eval_set"] for r in reg} == {"P1_calibration_s2", "P1_worst"}
    assert all("n_variants=1/21" in r["notes"] for r in reg)
    with pytest.raises(ValueError):  # anchor id without a checkpoint is refused before any work
        PR.load_encoder("someone_else", "cpu", None)
