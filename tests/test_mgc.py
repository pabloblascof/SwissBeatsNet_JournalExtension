"""The S4X ``mgc`` arm (src/generative/mgc.py) on CPU with a tiny ST_MEM.

What is pinned here:

* the leakage guard -- training, selection and training-pool-score rows never
  touch the reporting fold, and the registration refuses rows that would;
* the seeded masking reproduces the encoder's own masking exactly, and the
  decoder features are what the anchor's MSE head reads;
* record length cannot enter -- no patch overlapping the zero padding is
  scored or trained on, and the visible context is drawn from the support;
* the estimator -- common noise draws make the y=1 and y=0 errors share their
  variance, antithetic pairs beat independent draws at equal cost on a toy
  problem with a known denoiser, and the fast scorer equals the reference;
* per-record seeding (a record's score does not depend on its batch);
* registry rows written through the standard battery are valid (tmp registry).

Nothing here reads ``data/`` or writes ``results/``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.generative import mgc as G
from src.objectives.model import TINY_ARCH, build_st_mem, encode_per_lead_tokens, decode_per_lead_tokens

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return build_st_mem(TINY_ARCH, 1).eval()


def _short_long_batch(seed: int = 0) -> torch.Tensor:
    """Record 0 is a zero-padded 7.3 s record (support 208..2040, as the cache stores it); record 1 is 9 s."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 12, 2250, generator=g)
    x[0, :, :208] = 0.0
    x[0, :, 2041:] = 0.0
    return x


def _randomise(head: G.PatchHead, std: float = 0.1, seed: int = 0) -> G.PatchHead:
    """A head whose zero-initialised AdaLN/output layers are non-zero (so the classes differ)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in head.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return head.eval()


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------


def _mini_meta(tmp_path):
    from src.run import load_world, select_labels

    try:  # tests/ is not a package; pytest puts it on sys.path (prepend import mode)
        from test_run import make_world
    except ImportError:  # pragma: no cover
        from tests.test_run import make_world

    make_world(tmp_path)
    meta = load_world({"metadata": str(tmp_path / "cache" / "metadata.parquet"),
                       "splits": str(tmp_path / "splits.json")})
    lab = select_labels(meta, "any_positive")
    meta["label"] = np.nan
    meta.loc[lab.index, "label"] = lab["label"].astype(float)
    return meta


def test_plan_rows_never_reads_the_reporting_fold(tmp_path, monkeypatch):
    meta = _mini_meta(tmp_path)
    import src.run as runmod

    calls = []
    real = runmod.assert_no_leakage
    monkeypatch.setattr(runmod, "assert_no_leakage", lambda o, k, what="training": (calls.append((what, o.copy(), k)),
                                                                                    real(o, k, what)))
    k, seed = 1, 2
    rows = G.plan_rows(meta, k, seed)
    outer, inner = meta["outer_fold"].to_numpy(), meta["inner_fold"].to_numpy()
    assert {w for w, _, _ in calls} == {"training", "selection"}          # the guard ran on the actual rows
    assert all((o != k).all() for _, o, _ in calls)
    assert (outer[rows["train"]] != k).all() and (outer[rows["val"]] != k).all()
    assert (outer[rows["test"]] == k).all() and (outer[rows["pool"]] != k).all()
    assert (inner[rows["val"]] == seed % 4).all() and (inner[rows["train"]] != seed % 4).all()
    assert not set(rows["train"]) & set(rows["val"]) and not set(rows["test"]) & set(rows["pool"])
    assert set(rows["train"]) | set(rows["val"]) == set(rows["pool"])
    assert np.isfinite(meta["label"].to_numpy()[rows["pool"]]).all()   # dropped labels never trained on
    code = G.plan_rows(meta, k, seed, train_sources=["CODE-15%"])
    assert (meta["source"].to_numpy()[code["train"]] == "CODE-15%").all()
    assert set(code["val"]) == set(rows["val"])                          # selection fold unchanged
    with pytest.raises(runmod.LeakageError):
        real(outer[np.r_[rows["train"], rows["test"][:1]]], k, "training")


# ---------------------------------------------------------------------------
# Masking and decoder features
# ---------------------------------------------------------------------------


def test_seeded_masking_is_the_encoders_masking(encoder):
    x = _short_long_batch()
    b = x.shape[0]
    torch.manual_seed(5)
    ref = encode_per_lead_tokens(encoder, x, 0.9)
    torch.manual_seed(5)
    noise = torch.rand(b * 12, 1, 45)   # what ST_MEM.random_masking would draw next
    mine = G.encode_masked(encoder, x, noise.reshape(b, 12, 45))
    assert torch.equal(ref.tokens, mine.tokens) and torch.equal(ref.mask, mine.mask)
    assert torch.equal(ref.ids_restore, mine.ids_restore)
    assert "random_masking" not in encoder.__dict__                      # the method is restored
    z = G.decoder_features(encoder, mine)
    assert z.shape == (b, 12, 45, TINY_ARCH["decoder_embed_dim"])
    assert torch.allclose(encoder.decoder_head(z), decode_per_lead_tokens(encoder, mine), atol=1e-6)


# ---------------------------------------------------------------------------
# Record length: padding is never scored, trained on, or visible
# ---------------------------------------------------------------------------


def test_padding_patches_excluded(encoder):
    x = _short_long_batch()
    ins = G.support_patches(x)
    assert ins[1].all()
    # 208..2040 is the support: patches 0-3 and 41-44 are pure padding, 4 and 40 straddle its edge
    assert ins[0].nonzero().squeeze(1).tolist() == list(range(5, 40))
    u = torch.rand(2, 12, 45, generator=torch.Generator().manual_seed(1))
    enc = G.encode_masked(encoder, x, G.support_rank_noise(u, ins))
    visible = enc.mask[0] == 0
    assert visible.sum() == 12 * 4 and ins[0][None, :].expand(12, -1)[visible].all()  # context from support only
    mb = G.masked_tokens(encoder, x, u)
    assert set(mb.patch[mb.rec == 0].tolist()) <= set(range(5, 40))
    assert not (mb.x0 == 0).any()                                          # no zero sample reaches the head
    assert mb.n_scored_per_record.tolist() == [12 * (35 - 4), 12 * (45 - 4)]
    # the scorer counts exactly those terms, for every mask
    head = _randomise(G.PatchHead("diffusion", z_dim=32, width=32, depth=1))
    out = G.score_batch(encoder, head, x, ["short", "long"], G.ScoreConfig(masks=3, num_workers=0))
    assert (out["n"][0] == 3 * 31).all() and (out["n"][1] == 3 * 41).all()
    # a record that is all padding scores 0 (no evidence), not NaN
    x0 = torch.zeros(1, 12, 2250)
    x0[0, :, 1000:1040] = 1.0
    s = G.record_scores(G.score_batch(encoder, head, x0, ["tiny"], G.ScoreConfig(masks=2, num_workers=0)))
    assert s["score"][0] == 0.0


# ---------------------------------------------------------------------------
# The estimator, on a toy problem with a known denoiser
# ---------------------------------------------------------------------------

D, DELTA, S = 50, 0.3, 1.0
MU = {0: torch.zeros(D), 1: torch.full((D,), DELTA)}


def toy_eps_pred(xt: torch.Tensor, tau: torch.Tensor, y: int) -> torch.Tensor:
    """The Gaussian-optimal denoiser for x0 ~ N(mu_y, S^2 I), plus a mild class-specific nonlinearity."""
    ab = G.alpha_bar(tau)[:, None]
    a, b = ab.sqrt(), (1 - ab).sqrt()
    r = xt - a * MU[y]
    return b * r / (a * a * S * S + b * b) + 0.2 * torch.tanh(r)


def _toy_x0(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x0 = MU[1] + S * torch.randn(D, generator=g)
    return x0.expand(n, D).clone()


def test_common_noise_makes_the_classes_share_variance():
    n = 20000
    g = torch.Generator().manual_seed(3)
    x0 = _toy_x0(n)
    tau = torch.full((n,), 0.5)
    eps, eps2 = torch.randn(n, D, generator=g), torch.randn(n, D, generator=g)
    err = {y: ((eps - toy_eps_pred(G.noisy(x0, tau, eps), tau, y)) ** 2).mean(-1) for y in (0, 1)}
    assert float(torch.corrcoef(torch.stack([err[0], err[1]]))[0, 1]) > 0.9   # shared noise
    crn = G.mc_llr(toy_eps_pred, x0, tau, eps, antithetic=False)
    ind = G.mc_llr(toy_eps_pred, x0, tau, eps, antithetic=False, eps_class0=eps2)
    assert float(crn.var()) < 0.1 * float(ind.var())
    se = float(np.sqrt(float(ind.var()) / n + float(crn.var()) / n))
    assert abs(float(crn.mean() - ind.mean())) < 5 * se                     # same target, less noise
    assert float(crn.mean()) > 0                                            # x0 is from class 1


def test_antithetic_pairs_beat_independent_draws():
    n = 20000
    g = torch.Generator().manual_seed(4)
    x0 = _toy_x0(n, seed=1)
    tau = G.TAU_MIN + (G.TAU_MAX - G.TAU_MIN) * torch.rand(n, generator=g)
    e1, e2 = torch.randn(n, D, generator=g), torch.randn(n, D, generator=g)
    av = G.mc_llr(toy_eps_pred, x0, tau, e1, antithetic=True)              # 2 evaluations per class
    ind = 0.5 * (G.mc_llr(toy_eps_pred, x0, tau, e1, antithetic=False)
                 + G.mc_llr(toy_eps_pred, x0, tau, e2, antithetic=False))   # 2 evaluations per class
    assert float(av.var()) < 0.5 * float(ind.var())
    se = float(np.sqrt(float(ind.var()) / n + float(av.var()) / n))
    assert abs(float(av.mean() - ind.mean())) < 5 * se


def test_fast_scorer_equals_the_reference_estimator():
    torch.manual_seed(0)
    head = _randomise(G.PatchHead("diffusion", z_dim=16, width=24, depth=2), seed=2)
    n = 300
    x0, z, lead = torch.randn(n, 50), torch.randn(n, 16), torch.randint(0, 12, (n,))
    tau, eps = torch.rand(n) * 0.98 + 0.01, torch.randn(n, 50)
    fast = G.diffusion_token_llr(head, x0, z, tau, eps, lead)
    ref = G.mc_llr(lambda xt, t, y: head(xt, t, z, y, lead), x0, tau, eps, antithetic=True)
    assert torch.allclose(fast, ref, atol=1e-5)
    other = G.diffusion_token_llr(head, x0, z, tau, eps, (lead + 1) % 12)
    assert not torch.allclose(fast, other)                                  # the lead embedding is used
    gh = _randomise(G.PatchHead("gauss", z_dim=16, width=24, depth=2), seed=3)
    mu0, mu1 = gh(None, None, z, 0, lead), gh(None, None, z, 1, lead)
    want = 0.5 * (((x0 - mu0) ** 2).mean(-1) - ((x0 - mu1) ** 2).mean(-1))
    assert torch.allclose(G.gauss_token_llr(gh, x0, z, lead), want, atol=1e-6)


def test_heads_train_and_start_neutral():
    torch.manual_seed(0)
    for kind in G.HEAD_KINDS:
        head = G.PatchHead(kind, z_dim=16, width=32, depth=2)
        x0, z, y = torch.randn(256, 50), torch.randn(256, 16), torch.randint(0, 2, (256,))
        lead = torch.randint(0, 12, (256,))
        if kind == "diffusion":   # zero-initialised output: both classes identical at step 0
            assert torch.equal(G.diffusion_token_llr(head, x0, z, torch.rand(256), torch.randn(256, 50), lead),
                               torch.zeros(256))
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(1)
        first = None
        for _ in range(40):
            loss = G.token_loss(head, x0, z, y, gen, draws=2, lead=lead)
            first = float(loss) if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert all(p.grad is not None for p in head.parameters() if p.requires_grad)
        assert float(loss) < first


# ---------------------------------------------------------------------------
# Per-record seeding
# ---------------------------------------------------------------------------


def test_record_scores_do_not_depend_on_the_batch(encoder):
    head = _randomise(G.PatchHead("diffusion", z_dim=32, width=32, depth=1))
    x = torch.randn(3, 12, 2250, generator=torch.Generator().manual_seed(7))
    cfg = G.ScoreConfig(masks=4, num_workers=0)
    together = G.score_batch(encoder, head, x, ["a", "b", "c"], cfg)
    alone = G.score_batch(encoder, head, x[[1]], ["b"], cfg)
    assert np.allclose(together["sum"][1], alone["sum"][0], atol=1e-6)
    other_pass = G.score_batch(encoder, head, x[[1]], ["b"], cfg, pass_seed=1)
    assert not np.allclose(other_pass["sum"][0], alone["sum"][0])        # passes are independent draws
    assert G.record_pass_seed("code_15/1", 0) == G.record_pass_seed("code_15/1", 0) != G.record_pass_seed("code_15/2", 0)


def test_standardiser_and_alpha_rule():
    rng = np.random.default_rng(0)
    llr = rng.normal(size=(500, 12)) * np.linspace(0.5, 3, 12) + np.linspace(-1, 1, 12)
    std = G.Standardiser.fit(llr)
    s = std(llr)
    assert abs(s.mean()) < 1e-9 and abs(s.std(ddof=1) - 1) < 1e-9
    n = 4000
    lab = (rng.random(n) < 0.05).astype(float)
    frame = pd.DataFrame({"label": lab, "source": "CODE-15%", "duration_s": rng.choice([7.3, 10.2], n),
                          "near_normal_six": np.where(lab == 1, rng.integers(0, 2, n), np.nan).astype(float),
                          "normal_ecg": rng.integers(0, 2, n).astype(float), "age_band": "40-60", "sex": "Female"})
    anchor = lab * 1.0 + rng.normal(size=n)
    res = G.choose_alpha(frame, anchor, rng.normal(size=n), [0.5, 1.0], seed=0)   # 0 is added
    assert [r["alpha"] for r in res["table"]] == [0.0, 0.5, 1.0] and 0.0 in res["admissible"]
    good = G.choose_alpha(frame, anchor, lab * 3.0 + rng.normal(size=n) * 0.1, [0.5, 1.0], seed=0)
    assert good["alpha"] > 0.0                                             # a strong generative score is taken


# ---------------------------------------------------------------------------
# End to end on the mini world, into a tmp registry
# ---------------------------------------------------------------------------


def test_train_score_register_into_tmp_registry(tmp_path, encoder):
    from src.eval import registry as R
    from src.objectives.data import synthetic_signals, write_signal_cache
    from src.run import LeakageError, open_features as run_open_features

    meta = _mini_meta(tmp_path)
    n = len(meta)
    sig = synthetic_signals(n, seed=0)
    short = meta["duration_s"].to_numpy() < 8
    sig[short, :208, :] = 0.0
    sig[short, 2041:, :] = 0.0
    sig[(meta["label"] == 1).to_numpy(), :, 0] *= 1.5          # a planted class difference in lead I
    sig_path = write_signal_cache(tmp_path / "cache" / "signals.f32", sig)
    k, seed = 1, 0
    rows = G.plan_rows(meta, k, seed)
    tc = G.TrainConfig(head_kind="diffusion", width=32, depth=1, batch_records=16, samples_per_epoch=64,
                       max_epochs=2, patience=2, val_masks=1, num_workers=0, warmup_steps=2)
    sc = G.ScoreConfig(masks=2, records_per_batch=8, num_workers=0)
    out = tmp_path / "head_run"
    log = G.train_head(encoder, sig_path, n, meta, rows, tc, seed, torch.device("cpu"), out, score_cfg=sc,
                       verbose=False)
    assert (out / "head.pt").is_file() and len(log["epochs"]) >= 1
    assert all(np.isfinite(e["train_loss"]) for e in log["epochs"])
    head = G.load_head(out / "head.pt")
    recs = meta["record"].to_numpy()
    test = G.score_rows(encoder, head, sig_path, n, rows["test"], recs[rows["test"]], sc, device=torch.device("cpu"))
    tr = rows["train"][::3]
    train = G.score_rows(encoder, head, sig_path, n, tr, recs[tr], sc, device=torch.device("cpu"))
    assert np.isfinite(test["score"]).all() and list(test["row"]) == sorted(rows["test"])
    feats = run_open_features(tmp_path / "cache" / "features", "anchor_good_disco", "cls")
    ev = dict(n_bootstrap=10, ci_permutations=4, point_permutations=50, interior_point_permutations=8,
              p3_replicates=2, p3_prevalence=0.4, p4_max_train=300, n_jobs=1, metrics=["tpr_at_5", "auroc"])
    reg = tmp_path / "registry.jsonl"
    kw = dict(meta=meta, k=k, seed=seed, objective="mgc", test_rows=test["row"].to_numpy(),
              test_scores=test["score"].to_numpy(), pool_rows=rows["pool"], features=feats, eval_cfg=ev,
              config_text="task: S4X\n", config_sha="0" * 64, registry_path=reg, verbose=False)
    with pytest.raises(LeakageError):   # training-pool scores from the reporting fold are refused
        bad = np.r_[tr, rows["test"][:1]]
        G.register_variant(run_id="x", run_dir=tmp_path / "x", train_rows=bad, train_scores=np.zeros(len(bad)), **kw)
    rid = G.variant_run_id("llr", k, seed)
    summ = G.register_variant(run_id=rid, run_dir=tmp_path / "runs" / rid, train_rows=train["row"].to_numpy(),
                              train_scores=train["score"].to_numpy(), extra={"masks": 2}, **kw)
    rows_written = list(R.read(reg))                                  # validates every row
    assert rows_written and len(rows_written) == summ["n_registry_rows"]
    assert {r["model"] for r in rows_written} == {"mgc_good_disco"}
    assert {r["objective"] for r in rows_written} == {"mgc"}
    assert {r["split"] for r in rows_written} == {f"outer_fold_{k}_s4x_mgc"}
    assert {r["run_id"] for r in rows_written} == {rid}
    assert all("policy=any_positive" in r["notes"] for r in rows_written)
    assert all("task=S4X" in r["notes"] or "source_task=S4X" in r["notes"] for r in rows_written)
    assert {"outer_fold_all", "P2_near_normal", "P5_worst_group"} <= {r["eval_set"] for r in rows_written}
    rd = tmp_path / "runs" / rid
    assert (rd / "preds_outer_fold_all.parquet").is_file() and (rd / f"preds_train_pool_f{k}.parquet").is_file()
    assert json.loads((rd / "run.json").read_text())["objective"] == "mgc"
    assert len(pd.read_parquet(rd / "preds_outer_fold_all.parquet")) == len(test)
    with pytest.raises(Exception):      # append-only: a second registration of the run is refused
        G.register_variant(run_id=rid, run_dir=rd, train_rows=train["row"].to_numpy(),
                           train_scores=train["score"].to_numpy(), **kw)
    from scripts.experiments.mgc_score import selection_rows, summary_table, verdict_table

    table = summary_table(reg, k=k)                                    # registry values only
    assert "| outer_fold_all / tpr_at_5 |" in table and "(n=1)" in table and "mgc" in table
    assert "## mgc vs anchor_rebaseline -> **INCOMPLETE" in verdict_table(reg, k=k)   # no anchor rows here
    half = selection_rows(meta, rows["val"], 0.5, seed)
    lab = meta["label"].to_numpy()
    assert set(half) <= set(rows["val"]) and len(half) < len(rows["val"])
    assert abs(lab[half].mean() - lab[rows["val"]].mean()) < 0.02      # the fold's prevalence is kept


def test_queue_commands_parse():
    """Every job of scripts/jobs/queues/s4x_mgc.jsonl parses with its CLI and declares the memory it was measured at."""
    from pathlib import Path

    from scripts.experiments import mgc_score, mgc_train
    from scripts.jobs import run_jobs as RJ

    repo = Path(__file__).resolve().parents[1]
    q = repo / "scripts" / "jobs" / "queues" / "s4x_mgc.jsonl"
    if not q.is_file():
        pytest.skip("queue not generated")
    jobs = RJ.load_queue(q, repo)           # unique ids, known dependencies, acyclic
    parsers = {"scripts.experiments.mgc_train": mgc_train.build_parser(),
               "scripts.experiments.mgc_score": mgc_score.build_parser()}
    for j in jobs:
        a = parsers[j.cmd[2]].parse_args(j.cmd[3:])
        assert a.config == "configs/s4x/mgc.yaml" and a.seed in (0, 1, 2)
        if "gpu" in j.tags:
            assert j.gpu_mem_gb <= 12 and a.device == "cuda:0"      # measured peak ~7 GB (limit 12)
        else:
            assert j.gpu_mem_gb == 0 and a.cmd == "register"


def test_training_resumes_after_an_interruption(tmp_path, encoder, monkeypatch):
    from src.objectives.data import synthetic_signals, write_signal_cache

    meta = _mini_meta(tmp_path)
    n = len(meta)
    sig_path = write_signal_cache(tmp_path / "cache" / "signals.f32", synthetic_signals(n, seed=1))
    rows = G.plan_rows(meta, 1, 0)
    rows = {**rows, "val": rows["val"][:60]}
    tc = G.TrainConfig(head_kind="gauss", width=16, depth=1, batch_records=16, samples_per_epoch=32, max_epochs=3,
                       patience=5, val_masks=1, num_workers=0, warmup_steps=1)
    sc = G.ScoreConfig(masks=1, records_per_batch=16, num_workers=0)
    out = tmp_path / "resume"
    real = G.selection_metrics
    calls = {"n": 0}

    def flaky(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated interruption")
        return real(*args, **kw)

    monkeypatch.setattr(G, "selection_metrics", flaky)
    with pytest.raises(RuntimeError, match="simulated"):
        G.train_head(encoder, sig_path, n, meta, rows, tc, 0, torch.device("cpu"), out, score_cfg=sc, verbose=False)
    assert (out / "ckpt.pt").is_file() and not (out / "head.pt").exists()
    monkeypatch.setattr(G, "selection_metrics", real)
    log = G.train_head(encoder, sig_path, n, meta, rows, tc, 0, torch.device("cpu"), out, score_cfg=sc, verbose=False)
    assert log["resumed_at_epoch"] == [1] and [e["epoch"] for e in log["epochs"]] == [0, 1, 2]
    assert (out / "head.pt").is_file() and not (out / "ckpt.pt").exists()
    other = tmp_path / "other"
    other.mkdir()
    torch.save({"train_config": {}, "seed": 0}, other / "ckpt.pt")   # a checkpoint of another run
    with pytest.raises(RuntimeError, match="different configuration"):
        G.train_head(encoder, sig_path, n, meta, rows, tc, 0, torch.device("cpu"), other, score_cfg=sc, verbose=False)
