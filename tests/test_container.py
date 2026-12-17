"""S7.2 / S7.4 -- the Challenge container path for the journal model.

The load-bearing test is ``test_run_model_cli_end_to_end``: it runs the
organisers' *unmodified* ``run_model.py`` in a subprocess, on CPU, against a
smoke model folder built by ``scripts/container/export_model.py
--from-anchor --tiny-encoder``, and checks the output files with the official
``helper_code`` parsers. That is the contract a submission is judged on; if it
breaks, the single shot is wasted.

The other tests pin the pieces: manifest validation fails at load time (not on
record 40,000), probabilities are sigmoids in [0, 1], batch and single-record
inference agree, one unreadable record yields ``(0, 0.0)`` instead of an
exception, extra-slot logits are dumped only when ``SBN_EXTRA_OUTPUT_DIR`` is
set, and the top-fraction threshold is the stated quantile of the run's scores.

Everything runs on CPU with a tiny random encoder, so no GPU minutes are spent.
The real good_disco encoder is exercised by the local dry run, not here.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.container import journal_model as JM  # noqa: E402
from src.eval.metrics import OFFICIAL_HELPER, _load_isolated  # noqa: E402
from scripts.container import export_model as EM  # noqa: E402
from scripts.container import check_outputs as CO  # noqa: E402

helper = _load_isolated(OFFICIAL_HELPER, "_sbn_official_helper_for_container_test")

SAMITROP = REPO_ROOT / "data" / "wfdb" / "samitrop"
N_RECORDS = 5

#: Only the tests that read WFDB records need the data; manifest validation,
#: export and the failure guards run in a data-less CI too.
needs_data = pytest.mark.skipif(not SAMITROP.is_dir(), reason="data/wfdb/samitrop not on disk")


# --- fixtures ---------------------------------------------------------------


@pytest.fixture(scope="module")
def records_dir(tmp_path_factory) -> Path:
    """Five SaMi-Trop records copied into a scratch folder (never touch data/)."""
    if not SAMITROP.is_dir():
        pytest.skip("data/wfdb/samitrop not on disk")
    dst = tmp_path_factory.mktemp("records")
    heas = sorted(SAMITROP.glob("*.hea"))[:N_RECORDS]
    assert len(heas) == N_RECORDS
    for h in heas:
        shutil.copy(h, dst / h.name)
        shutil.copy(h.with_suffix(".dat"), dst / h.with_suffix(".dat").name)
    return dst


@pytest.fixture(scope="module")
def smoke_model(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("smoke_model")
    rc = EM.main(["--out", str(out), "--from-anchor", "--tiny-encoder", "--smoke-slots", "final,ablation",
                  "--binarization", "logit_threshold:0.0", "--seed", "1"])
    assert rc == 0
    assert (out / JM.MANIFEST_NAME).is_file()
    return out


@pytest.fixture(scope="module")
def model(smoke_model) -> JM.JournalModel:
    return JM.JournalModel.load(smoke_model, device="cpu")


def _record_paths(records_dir: Path) -> list[str]:
    return [str(records_dir / h.stem) for h in sorted(records_dir.glob("*.hea"))]


# --- the contract: organisers' run_model.py, unmodified, in a subprocess -----


@needs_data
def test_run_model_cli_end_to_end(smoke_model, records_dir, tmp_path):
    out = tmp_path / "outputs"
    extra = tmp_path / "extra"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SBN_EXTRA_OUTPUT_DIR=str(extra), MPLCONFIGDIR=str(tmp_path / "mpl"))
    proc = subprocess.run(
        [sys.executable, "run_model.py", "-d", str(records_dir), "-m", str(smoke_model), "-o", str(out), "-v"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "smoke" in proc.stderr.lower()  # the smoke warning must be loud

    records = helper.find_records(str(records_dir))
    assert len(records) == N_RECORDS
    for r in records:
        text = helper.load_text(str(out / f"{r}.txt"))
        assert text.splitlines()[0] == r  # record name on the first line, as save_outputs writes it
        label = helper.get_label(text)
        prob = helper.get_probability(text)
        assert label in (0, 1)
        assert isinstance(prob, float) and math.isfinite(prob) and 0.0 <= prob <= 1.0
        assert label == int(prob > 0.5)  # logit_threshold 0.0 <=> probability 0.5

    summary = CO.check(str(records_dir), str(out), str(extra), score=True)
    assert summary["ok"], summary
    assert summary["extra_slots"] == ["ablation", "final"]
    assert summary["extra_rows"] == N_RECORDS
    # SaMi-Trop is all-positive, so the score is undefined here; the check must say so, not crash.
    assert "score_note" in summary


@needs_data
def test_check_outputs_flags_missing_and_bad_files(records_dir, tmp_path):
    out = tmp_path / "bad"
    out.mkdir()
    records = helper.find_records(str(records_dir))
    helper.save_outputs(str(out / f"{records[0]}.txt"), records[0], 1, 1.5)  # prob out of range
    helper.save_outputs(str(out / f"{records[1]}.txt"), records[1], 2, 0.2)  # label not in {0,1}
    summary = CO.check(str(records_dir), str(out))
    assert not summary["ok"]
    assert summary["n_missing"] == N_RECORDS - 2
    assert any("bad probability" in p for p in summary["problems"])
    assert any("bad label" in p for p in summary["problems"])


# --- JournalModel semantics --------------------------------------------------


@needs_data
def test_probability_is_sigmoid_of_output_slot_logit(model, records_dir):
    recs = _record_paths(records_dir)
    scores = model.predict(recs)
    labels, probs = model.predict_challenge(recs)
    for s, lab, p in zip(scores, labels, probs):
        logit = s["final"]
        assert math.isfinite(logit)
        assert p == pytest.approx(1 / (1 + math.exp(-logit)), abs=1e-12)
        assert 0.0 <= p <= 1.0
        assert lab == int(logit > 0.0)
        assert set(s) == {"final", "ablation"}


@needs_data
def test_batch_and_single_agree(model, records_dir):
    recs = _record_paths(records_dir)
    _, batch = model.predict_challenge(recs)
    single = [model.predict_record(r)[1] for r in recs]
    np.testing.assert_allclose(batch, single, rtol=0, atol=1e-5)


@needs_data
def test_returns_python_scalars(model, records_dir):
    lab, prob = model.predict_record(_record_paths(records_dir)[0])
    assert type(lab) is int and type(prob) is float


@needs_data
def test_bad_record_yields_zero_not_exception(model, records_dir, tmp_path, capsys):
    good = _record_paths(records_dir)[0]
    broken = tmp_path / "broken"
    broken.mkdir()
    shutil.copy(Path(good + ".hea"), broken / "x.hea")  # header without its .dat file
    before = model.n_failed
    labels, probs = model.predict_challenge([good, str(broken / "x"), good])
    assert model.n_failed == before + 1
    assert labels[1] == 0 and probs[1] == 0.0
    assert probs[0] == probs[2] and 0.0 <= probs[0] <= 1.0
    assert "WARNING" in capsys.readouterr().err


@needs_data
def test_extra_dump_only_when_env_set(smoke_model, records_dir, tmp_path, monkeypatch):
    recs = _record_paths(records_dir)[:2]
    monkeypatch.delenv(JM.EXTRA_OUTPUT_ENV, raising=False)
    m = JM.JournalModel.load(smoke_model, device="cpu")
    m.predict(recs)
    assert m._extra_dir is None and set(m.extra_scores) == set(recs)

    extra = tmp_path / "extra"
    monkeypatch.setenv(JM.EXTRA_OUTPUT_ENV, str(extra))
    m = JM.JournalModel.load(smoke_model, device="cpu")
    m.predict(recs)
    rows = [json.loads(l) for l in (extra / JM.EXTRA_OUTPUT_FILE).read_text().splitlines()]
    assert [r["record"] for r in rows] == recs
    for r in rows:
        assert set(r["logits"]) == {"final", "ablation"}
        for k, v in r["logits"].items():
            assert r["probabilities"][k] == pytest.approx(1 / (1 + math.exp(-v)))


@needs_data
def test_encode_matches_anchor_per_lead_loop(model, records_dir):
    """One batched forward over B*12 sequences equals the anchor's per-lead loop."""
    x = torch.stack([JM.preprocess_record(r) for r in _record_paths(records_dir)[:2]])
    enc = model.encoders["encoder.pt"]
    batched = JM.encode(enc, x, "cls")
    for lead in range(12):
        tokens, _, _ = enc.forward_encoder(x[:, :, lead].unsqueeze(1), 0)
        torch.testing.assert_close(batched[:, lead, :], tokens[:, 0, :], rtol=0, atol=1e-5)
    mean = JM.encode(enc, x, "mean")
    assert mean.shape == batched.shape == (2, 12, enc.encoder.width)


@needs_data
def test_preprocess_shape_and_short_signal_path(records_dir):
    sig = JM.preprocess_record(_record_paths(records_dir)[0])
    assert sig.shape == (2250, 12) and sig.dtype == torch.float32 and torch.isfinite(sig).all()


def test_head_key_remap_accepts_anchor_layout():
    head = JM.EnsembleHead(n_leads=12, emb_dim=32)
    ours = head.state_dict()
    anchor_style = {k.replace("leads.", "classifiers.m", 1): v for k, v in ours.items()}
    assert all(k.startswith("classifiers.m") for k in anchor_style)
    remapped = JM._remap_head_keys(anchor_style, ours.keys())
    assert set(remapped) == set(ours)
    with pytest.raises(JM.ManifestError):
        JM._remap_head_keys({"leads.0.0.weight": ours["leads.0.0.weight"]}, ours.keys())


# --- manifest validation -----------------------------------------------------


def _good_manifest() -> dict:
    return {"format": JM.MANIFEST_FORMAT,
            "slots": [{"name": "final", "encoder": "good_disco", "head": "head_final.pt"}],
            "output_slot": "final",
            "binarization": {"kind": "top_fraction", "fraction": 0.05, "threshold_logit": 1.0}}


def test_manifest_valid_fills_defaults():
    m = JM.validate_manifest(_good_manifest())
    s = m.slots[0]
    assert s.encoder_arch == JM.ANCHOR_ENCODER_ARCH and s.head_kind == "non_linear" and s.feature == "cls"
    assert m.binarization.label(1.5) == 1 and m.binarization.label(0.5) == 0


@pytest.mark.parametrize("mutate,msg", [
    (lambda m: m.update(format="v0"), "format"),
    (lambda m: m.update(slots=[]), "slots"),
    (lambda m: m.update(output_slot="nope"), "output_slot"),
    (lambda m: m.update(binarization={"kind": "top_fraction", "fraction": 0.05}), "threshold_logit"),
    (lambda m: m.update(binarization={"kind": "top_fraction", "fraction": 1.5, "threshold_logit": 0}), "fraction"),
    (lambda m: m.update(binarization={"kind": "logit_threshold"}), "value"),
    (lambda m: m.update(binarization={"kind": "magic"}), "unknown binarization"),
    (lambda m: m["slots"][0].update(head_kind="cubic"), "head_kind"),
    (lambda m: m["slots"][0].update(feature="last"), "feature"),
    (lambda m: m["slots"][0].update(preproc="anchor_v2"), "preproc"),
    (lambda m: m["slots"][0].update(encoder="encoder.pt"), "encoder_arch"),
    (lambda m: m["slots"][0].update(encoder="encoder.pt", encoder_arch={"num_leads": 12, "seq_len": 2250, "embed_dim": 32, "depth": 1, "num_heads": 2}), "num_leads"),
    (lambda m: m["slots"].append(dict(m["slots"][0])), "duplicate"),
])
def test_manifest_errors(mutate, msg):
    m = _good_manifest()
    mutate(m)
    with pytest.raises(JM.ManifestError, match=msg):
        JM.validate_manifest(m)


def test_manifest_checks_files_exist(tmp_path):
    (tmp_path / JM.MANIFEST_NAME).write_text(json.dumps(_good_manifest()))
    with pytest.raises(JM.ManifestError, match="head file"):
        JM.load_manifest(tmp_path)
    (tmp_path / JM.MANIFEST_NAME).write_text("{not json")
    with pytest.raises(JM.ManifestError, match="JSON"):
        JM.load_manifest(tmp_path)
    with pytest.raises(JM.ManifestError, match="no journal_manifest"):
        JM.load_manifest(tmp_path / "missing")


# --- export_model from a run dir --------------------------------------------


def test_export_from_run_dir_computes_top_fraction_threshold(tmp_path):
    import pandas as pd

    run = tmp_path / "run_a"
    run.mkdir()
    arch = dict(EM.TINY_ENCODER_ARCH)
    torch.manual_seed(0)
    torch.save({"arch": arch, "state_dict": JM.build_st_mem(arch).state_dict()}, run / "encoder.pt")
    torch.save(JM.EnsembleHead(12, arch["embed_dim"]).state_dict(), run / "head.pt")
    scores = np.linspace(-3, 3, 1000)
    pd.DataFrame({"record": [f"r{i}" for i in range(1000)], "score": scores}).to_parquet(run / "preds_train_fold.parquet")
    pd.DataFrame({"record": ["z"], "score": [99.0]}).to_parquet(run / "preds_outer_fold_all.parquet")  # must be ignored
    (run / "run.json").write_text(json.dumps({"git_sha": "abc", "seed": 3}))

    run_b = tmp_path / "run_b"  # no encoder.pt -> good_disco slot
    run_b.mkdir()
    torch.save(JM.EnsembleHead(12, 768).state_dict(), run_b / "head.pt")

    out = tmp_path / "model"
    rc = EM.main(["--out", str(out), "--slot", f"final={run}", "--slot", f"mse_align={run_b}",
                  "--output-slot", "final", "--binarization", "top_fraction:0.05"])
    assert rc == 0
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    assert man["smoke"] is False
    assert [s["name"] for s in man["slots"]] == ["final", "mse_align"]
    assert man["slots"][0]["encoder"] == "encoder.pt" and man["slots"][1]["encoder"] == "good_disco"
    assert man["slots"][0]["source"]["run"] == {"git_sha": "abc", "seed": 3}
    b = man["binarization"]
    assert b["kind"] == "top_fraction" and b["fraction"] == 0.05
    assert b["threshold_logit"] == pytest.approx(float(np.quantile(scores, 0.95)))
    assert b["threshold_source"]["files"] == ["preds_train_fold.parquet"]
    assert (out / "head_final.pt").is_file() and (out / "head_mse_align.pt").is_file() and (out / "encoder.pt").is_file()
    assert set(json.loads((out / "export.json").read_text())["files_sha256"]) >= {"head_final.pt", "encoder.pt"}
    # The validated manifest must load (files exist); good_disco itself is not loaded here.
    JM.load_manifest(out)


def test_export_refuses_top_fraction_without_scores(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    torch.save(JM.EnsembleHead(12, 768).state_dict(), run / "head.pt")
    with pytest.raises(SystemExit):
        EM.main(["--out", str(tmp_path / "m"), "--slot", f"final={run}", "--binarization", "top_fraction:0.05"])
    rc = EM.main(["--out", str(tmp_path / "m2"), "--slot", f"final={run}", "--binarization", "top_fraction:0.05",
                  "--threshold-logit", "0.7"])
    assert rc == 0
    assert json.loads((tmp_path / "m2" / JM.MANIFEST_NAME).read_text())["binarization"]["threshold_logit"] == 0.7


# --- failure guards: load-time self-test, arch cross-check, circuit breaker ---


def _tiny_folder(tmp_path: Path, slots: str = "final") -> Path:
    out = tmp_path / "m"
    assert EM.main(["--out", str(out), "--from-anchor", "--tiny-encoder", "--smoke-slots", slots,
                    "--binarization", "logit_threshold:0.0"]) == 0
    return out


def test_load_self_test_passes_and_reports_finite_logits(tmp_path):
    m = JM.JournalModel.load(_tiny_folder(tmp_path), device="cpu")
    out = m.self_test()
    assert set(out) == {"final"} and all(math.isfinite(v) for v in out["final"]) and len(out["final"]) == 2


def test_load_rejects_head_encoder_width_mismatch(tmp_path):
    """A head fitted at 768 on a 32-wide encoder must fail at load, not zero the test set."""
    out = _tiny_folder(tmp_path)
    torch.save({"state_dict": JM.EnsembleHead(12, 768).state_dict(), "kind": "non_linear", "feature": "cls"},
               out / "head_final.pt")
    with pytest.raises(JM.ManifestError, match="does not fit"):
        JM.JournalModel.load(out, device="cpu")


def test_load_rejects_manifest_arch_that_disagrees_with_encoder_file(tmp_path):
    out = _tiny_folder(tmp_path)
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    man["slots"][0]["encoder_arch"]["embed_dim"] = 768
    (out / JM.MANIFEST_NAME).write_text(json.dumps(man))
    with pytest.raises(JM.ManifestError, match="disagrees with the manifest"):
        JM.JournalModel.load(out, device="cpu")


def test_encoder_file_with_num_leads_beside_arch_loads(tmp_path):
    """save_encoder (src/objectives/model.py) keeps num_leads outside 'arch'."""
    arch = dict(EM.TINY_ENCODER_ARCH)
    enc = JM.build_st_mem(arch)
    blob_arch = {k: v for k, v in arch.items() if k != "num_leads"}
    torch.save({"arch": blob_arch, "num_leads": 1, "state_dict": enc.state_dict()}, tmp_path / "e.pt")
    loaded = JM.load_encoder_file(tmp_path / "e.pt", expected_arch=arch)
    assert loaded.encoder.width == arch["embed_dim"] and loaded.num_leads == 1
    with pytest.raises(JM.ManifestError, match="disagrees"):
        JM.load_encoder_file(tmp_path / "e.pt", expected_arch=dict(arch, depth=2))


def test_self_test_raises_on_non_finite_logits(tmp_path):
    out = _tiny_folder(tmp_path)
    m = JM.JournalModel.load(out, device="cpu")
    with torch.no_grad():
        m.heads["final"].leads[0][-1].bias.fill_(float("nan"))
    with pytest.raises(JM.SystematicFailure, match="non-finite"):
        m.self_test()
    torch.save({"state_dict": m.heads["final"].state_dict()}, out / "head_final.pt")
    with pytest.raises(JM.SystematicFailure):  # and load() runs it
        JM.JournalModel.load(out, device="cpu")


def test_circuit_breaker_trips_on_all_failures_and_on_fraction(tmp_path, capsys):
    m = JM.JournalModel.load(_tiny_folder(tmp_path), device="cpu")
    missing = [str(tmp_path / f"nope_{i}") for i in range(m.breaker_first_n)]
    with pytest.raises(JM.SystematicFailure, match="all of the first"):
        m.predict(missing)
    assert m.n_failed == m.breaker_first_n and "circuit breaker" in capsys.readouterr().err

    m2 = JM.JournalModel.load(_tiny_folder(tmp_path / "b"), device="cpu")
    m2.breaker_min_seen, m2.breaker_first_n = 10, 10**9
    m2.n_seen, m2.n_failed = 100, 5  # exactly 5% seen so far: tolerated
    m2._check_breaker()
    with pytest.raises(JM.SystematicFailure, match="records failed"):
        m2.predict([str(tmp_path / "nope")])  # 6/101 > 5%


def test_forward_failure_counted_once_per_record(tmp_path, monkeypatch):
    """A record that fails in the per-record retry is one failure, not two."""
    m = JM.JournalModel.load(_tiny_folder(tmp_path), device="cpu")
    t, l = JM.ANCHOR_PREPROC["standard_len"], JM.N_LEADS
    sigs = {f"r{i}": torch.randn(t, l) for i in range(3)}
    monkeypatch.setattr(JM, "preprocess_record", lambda r: sigs[os.path.basename(r)])
    real = m._score_batch

    def flaky(batch):
        if batch.shape[0] > 1 or torch.equal(batch[0], sigs["r1"]):
            raise RuntimeError("boom")
        return real(batch)

    monkeypatch.setattr(m, "_score_batch", flaky)
    scores = m.predict(list(sigs))
    assert m.n_failed == 1
    assert math.isnan(scores[1]["final"]) and all(math.isfinite(scores[i]["final"]) for i in (0, 2))


@pytest.mark.parametrize("binz", [
    {"kind": "top_fraction", "fraction": 0.05, "threshold_logit": True},
    {"kind": "top_fraction", "fraction": True, "threshold_logit": 0.0},
    {"kind": "logit_threshold", "value": False},
])
def test_manifest_rejects_json_booleans_as_numbers(binz):
    m = _good_manifest()
    m["binarization"] = binz
    with pytest.raises(JM.ManifestError):
        JM.validate_manifest(m)


def test_manifest_file_encoder_requires_arch_dims():
    m = _good_manifest()
    m["slots"][0].update(encoder="encoder.pt", encoder_arch={"seq_len": 2250, "patch_size": 50})
    with pytest.raises(JM.ManifestError, match="embed_dim"):
        JM.validate_manifest(m)
    m["slots"][0]["encoder_arch"].update(embed_dim=32, depth=True, num_heads=2)
    with pytest.raises(JM.ManifestError, match="depth"):
        JM.validate_manifest(m)


# --- check_outputs coverage: container paths vs host paths -------------------


def test_check_outputs_extra_coverage_matches_container_relative_paths(tmp_path):
    """Inside the image rows carry 'test_data/<rec>' while -d is an absolute host dir."""
    data = tmp_path / "abs" / "host" / "dir"
    sub = data / "sub"
    sub.mkdir(parents=True)
    for name in ("a1", "sub/b2"):
        hea = data / f"{name}.hea"
        hea.write_text(f"{os.path.basename(name)} 12 400 10\n" + "\n".join(
            f"{os.path.basename(name)}.dat 16 1000/mV 16 0 0 0 0 L{i}" for i in range(12)) + "\n")
    records = helper.find_records(str(data))
    assert sorted(records) == ["a1", os.path.join("sub", "b2")]
    outputs = tmp_path / "out"
    outputs.mkdir()
    for r in records:
        os.makedirs(os.path.dirname(outputs / f"{r}.txt"), exist_ok=True)
        helper.save_outputs(str(outputs / f"{r}.txt"), r, 0, 0.1)
    extra = tmp_path / "extra"
    extra.mkdir()
    rows = [{"record": f"test_data/{r}", "logits": {"final": 0.0}, "probabilities": {"final": 0.5}} for r in records]
    (extra / JM.EXTRA_OUTPUT_FILE).write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    summary = CO.check(str(data), str(outputs), str(extra))
    assert summary["ok"], summary
    assert summary["extra_rows"] == 2

    rows[1]["record"] = "test_data/sub/other"  # a genuinely uncovered record must still be caught
    (extra / JM.EXTRA_OUTPUT_FILE).write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    summary = CO.check(str(data), str(outputs), str(extra))
    assert not summary["ok"] and any("misses 1" in p for p in summary["problems"])


# --- export_model: fallback warning; no silent good_disco; src/run.py artefacts ---


def test_export_threshold_fallback_is_loud_and_recorded(tmp_path, capsys):
    import pandas as pd

    run = tmp_path / "run"
    run.mkdir()
    torch.save(JM.EnsembleHead(12, 768).state_dict(), run / "head.pt")
    pd.DataFrame({"record": ["a", "b", "c"], "score": [0.0, 1.0, 2.0]}).to_parquet(run / "preds_outer_fold_all.parquet")
    assert EM.main(["--out", str(tmp_path / "m"), "--slot", f"final={run}", "--binarization", "top_fraction:0.05"]) == 0
    assert "REPORTING-fold" in capsys.readouterr().err
    src = json.loads((tmp_path / "m" / JM.MANIFEST_NAME).read_text())["binarization"]["threshold_source"]
    assert src["fallback_to_reporting_fold"] is True and "warning" in src


def test_export_refuses_non_anchor_run_without_encoder(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    torch.save(JM.EnsembleHead(12, 768).state_dict(), run / "head.pt")
    (run / "run.json").write_text(json.dumps({"encoder": {"id": "mse_align_s0", "path": None}}))
    with pytest.raises(SystemExit, match="refusing"):
        EM.main(["--out", str(tmp_path / "m"), "--slot", f"final={run}", "--binarization", "logit_threshold:0"])
    (run / "run.json").write_text(json.dumps({"encoder": {"id": "mse_align_s0", "path": str(tmp_path / "gone.pt")}}))
    with pytest.raises(SystemExit, match="does not exist"):
        EM.main(["--out", str(tmp_path / "m2"), "--slot", f"final={run}", "--binarization", "logit_threshold:0"])


def test_export_resolves_encoder_from_run_json(tmp_path):
    arch = dict(EM.TINY_ENCODER_ARCH)
    enc_dir = tmp_path / "pretrain_run"
    enc_dir.mkdir()
    torch.save({"arch": {k: v for k, v in arch.items() if k != "num_leads"}, "num_leads": 1,
                "state_dict": JM.build_st_mem(arch).state_dict()}, enc_dir / "encoder.pt")
    run = tmp_path / "head_run"
    run.mkdir()
    torch.save(JM.EnsembleHead(12, arch["embed_dim"]).state_dict(), run / "head.pt")
    (run / "run.json").write_text(json.dumps({"encoder": {"id": "pretrain_run", "path": str(enc_dir / "encoder.pt")}}))
    out = tmp_path / "m"
    assert EM.main(["--out", str(out), "--slot", f"final={run}", "--binarization", "logit_threshold:0"]) == 0
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    assert man["slots"][0]["encoder"] == "encoder.pt" and man["slots"][0]["encoder_arch"]["num_leads"] == 1
    m = JM.JournalModel.load(out, device="cpu")  # arch cross-check + self-test on the real file
    assert m.encoders["encoder.pt"].encoder.width == arch["embed_dim"]


def test_src_run_writes_container_artefacts_and_export_consumes_them(tmp_path, capsys):
    """src/run.py -> head.pt + preds_train_pool_*.parquet + run.json['encoder'] -> export_model."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_test_run_world", REPO_ROOT / "tests" / "test_run.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    from src import run as runmod

    tr.make_world(tmp_path)
    cfg = tr.make_config(tmp_path, eval=dict(battery=False, n_bootstrap=10, ci_permutations=4),
                         head=dict(kind="non_linear", epochs=1, base_lr=5e-3, batch_size=50))
    s = runmod.run(cfg, seed=0, outer_fold=1, verbose=False)
    run_dir = Path(s["run_dir"])
    blob = torch.load(run_dir / "head.pt", map_location="cpu", weights_only=True)
    assert blob["kind"] == "non_linear" and blob["feature"] == "cls" and blob["emb_dim"] == 768
    JM.EnsembleHead(12, 768).load_state_dict(blob["state_dict"], strict=True)
    rj = json.loads((run_dir / "run.json").read_text())
    assert rj["encoder"]["id"] == "anchor_good_disco" and rj["encoder"]["path"] is None
    assert (run_dir / rj["train_preds"]).is_file() and "train" in rj["train_preds"]

    out = tmp_path / "model"
    assert EM.main(["--out", str(out), "--slot", f"final={run_dir}", "--binarization", "top_fraction:0.05"]) == 0
    assert "REPORTING-fold" not in capsys.readouterr().err
    man = json.loads((out / JM.MANIFEST_NAME).read_text())
    assert man["slots"][0]["encoder"] == "good_disco" and man["binarization"]["kind"] == "top_fraction"
    assert man["binarization"]["threshold_source"]["files"] == [rj["train_preds"]]
    assert man["binarization"]["threshold_source"]["fallback_to_reporting_fold"] is False
