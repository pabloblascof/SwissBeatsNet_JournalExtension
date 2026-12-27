"""S8.3 supplementary tables: scripts/paper/supp_data.py (registry / configs -> paper/tables)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.paper import generalisation as GEN
from scripts.paper import supp_data as S
from scripts.paper import tables_s9 as T

SHIFT = "task=S9.shift source=scripts/experiments/dataset_shift.py"
FLAWS = "task=S9.flaws source=scripts/experiments/s9_flaws_duplicates.py"
PAPER = "task=S9.paper source=scripts/experiments/s9_paper_stats.py"
FOLDS, SEEDS = range(5), range(3)
E1_MODEL = "own_mc_mse_per_lead_b1_f{k}_s0"


@pytest.fixture(autouse=True)
def _fresh_caches():
    """The generators cache per ``id(rows)``; a freed list's id can be reused by the next test's list."""
    for cache in (T._REG_CACHE, T._FINAL_CACHE, T._SEL_CACHE, S._PERFOLD_CACHE, GEN._DATA):
        cache.clear()
    yield


def _row(model, es, metric, value, *, split="all", seed=0, ci=None, notes=SHIFT, run_id=None, objective="none",
         beta=None, ts="2026-10-21T00:00:00+00:00", n_pos=None):
    r = {"run_id": run_id or f"analysis_{model}", "git_sha": "x", "config_sha": "c1", "seed": seed, "model": model,
         "objective": objective, "beta": beta, "split": split, "eval_set": es, "metric": metric, "value": value,
         "provisional": False, "timestamp": ts, "notes": notes, "n_pos": n_pos}
    if ci is not None:
        r["ci_low"], r["ci_high"] = ci
    return r


def _e1_runs(es, metric, value_of, notes=SHIFT):
    """Fifteen reporting-fold rows of E1 (fold-wise encoder model, three head seeds per fold)."""
    return [_row(E1_MODEL.format(k=k), es, metric, value_of(k, s), split=f"outer_fold_{k}", seed=s,
                 ci=(0.0, 1.0), notes=notes, objective="mse_align", beta=1.0) for k in FOLDS for s in SEEDS]


# --------------------------------------------------------------------------- 1. tab_line120


def test_line120_reads_rows_and_blocks_the_rest(tmp_path):
    rows = [_row("dataset", "S9.shift:line.share120.SaMi-Trop.10.2s", "share", 0.5068, ci=(0.4721, 0.5418)),
            _row("dataset", "S9.shift:line.prevalence.CODE-15%.10.2s.with120", "share", 0.0828, ci=(0.061, 0.108)),
            _row("dataset", "S9.shift:line.pheno.records.CODE-15%.10.2s.neg.with120", "count", 676),
            _row("dataset", "S9.shift:line.pheno.age.CODE-15%.10.2s.neg.with120", "mean", 53.48, ci=(52.11, 54.94))]
    rows += _e1_runs("S9.shift:notch.none.score_auroc.SaMi-Trop.10.2s", "auroc", lambda k, s: 0.90 + 0.01 * k)
    rows += _e1_runs("S9.shift:notch.n120.score_auroc.SaMi-Trop.10.2s", "auroc", lambda k, s: 0.50)
    out = tmp_path / "tab_line120.tex"
    blocked = S.build_line120(rows, out)
    text = out.read_text()
    body = [ln for ln in text.splitlines() if not ln.startswith("%%")]
    assert "\\multicolumn{2}{c}{50.7 \\small{[47.2, 54.2]}}" in text
    assert "8.3 \\small{[6.1, 10.8]} / \\blocked[S9.shift]" in text
    rec = next(ln for ln in body if ln.startswith("Records &"))
    assert rec.split(" & ")[1] == "676"
    age = next(ln for ln in body if ln.startswith("Age, mean"))
    assert age.split(" & ")[1] == "53.5 \\small{[52.1, 54.9]}"
    # SaMi-Trop carries no conduction labels: not applicable, never blocked
    rbbb = next(ln for ln in body if ln.startswith("RBBB")).rstrip(" \\").split(" & ")
    assert rbbb[5:] == ["--", "--"]
    e1 = next(ln for ln in body if ln.startswith("\\quad E1 &") and "0.920" in ln).rstrip(" \\").split(" & ")
    assert e1[5:7] == ["0.920", "0.500"]  # SaMi-Trop: original / notched, mean of the 15 runs
    assert e1[1] == "\\blocked[S9.shift]"
    assert blocked == "\n".join(body).count("\\blocked[") > 0
    assert "%% Source:" in text and "Table generator: scripts/paper/supp_data.py" in text


def test_line120_recipe_level_needs_all_fifteen_runs():
    rows = _e1_runs("S9.shift:notch.none.score_auroc.SaMi-Trop.10.2s", "auroc", lambda k, s: 0.9)
    reg = T.Reg(rows[:-1])
    assert S.recipe_level(reg, "S9.shift:notch.none.score_auroc.SaMi-Trop.10.2s", "auroc", "E1") is None
    reg = T.Reg(rows)
    assert S.recipe_level(reg, "S9.shift:notch.none.score_auroc.SaMi-Trop.10.2s", "auroc", "E1") == pytest.approx(0.9)


# --------------------------------------------------------------------------- 2. tab_duplicates


def _leak_rows(registered, noleak):
    rows = []
    for k in FOLDS:
        for s in SEEDS:
            rows.append(_row(E1_MODEL.format(k=k), "outer_fold_all", "tpr_at_5", registered(k, s),
                             split=f"outer_fold_{k}", seed=s, ci=(0.0, 1.0), notes="task=S4.C",
                             run_id=f"own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{s}", objective="mse_align",
                             beta=1.0))
            rows.append(_row(E1_MODEL.format(k=k), "S9.paper:noleak.outer_fold_all", "tpr_at_5", noleak(k, s),
                             split=f"outer_fold_{k}", seed=s, ci=(0.0, 1.0), notes=PAPER,
                             run_id="analysis_paper_leak_frames", objective="mse_align", beta=1.0))
    return rows


def test_duplicates_census_near_duplicates_and_leak_bound(tmp_path):
    near = "task=S9.flaws source=scripts/experiments/s9_flaws_near_duplicates.py"
    rows = [_row("dataset", "S9.flaws:dup_groups", "count", 3371, notes=FLAWS),
            _row("dataset", "S9.flaws:leak_rows_all_folds_positive", "count", 6, notes=FLAWS),
            _row("dataset", "S9.flaws:near_dup_sami_code_1-3p6s_queries", "count", 1631, notes=near),
            _row("dataset", "S9.flaws:near_dup_sami_code_1-3p6s_records_ge_0.95", "count", 0, notes=near),
            _row("dataset", "S9.flaws:near_dup_sami_code_1-6s_queries", "count", 1584, notes=near),
            _row("dataset", "S9.flaws:near_dup_sami_code_1-6s_records_ge_0.99", "count", 2, notes=near)]
    rows += _leak_rows(lambda k, s: 0.40 + 0.01 * k, lambda k, s: 0.40 + 0.01 * k - (0.002 if k % 2 else 0.004))
    out = tmp_path / "tab_duplicates.tex"
    blocked = S.build_duplicates(rows, out)
    body = [ln for ln in out.read_text().splitlines() if not ln.startswith("%%")]
    assert "Groups of byte-identical recordings & 3{,}371 \\\\" in body
    assert "\\quad of which Chagas-positive & 6 \\\\" in body
    i6, i36 = (body.index(f"SaMi-Trop records compared, {w} window & {n} \\\\")
               for w, n in (("1--6\\,s", "1{,}584"), ("1--3.6\\,s", "1{,}631")))
    assert i6 < i36  # windows read longest first, thresholds in order beneath each
    assert body[i6 + 1] == "\\quad with a CODE-15\\% match, correlation $\\geq$0.99 & 2 \\\\"
    # E1 all records: registered minus no-leak, mean over folds of (0.004, 0.002, 0.004, 0.002, 0.004)
    e1 = next(ln for ln in body if ln.startswith("E1, all records &"))
    assert e1.startswith("E1, all records & +0.003 \\small{[")
    # missing inputs are blocked: three census rows, the CinC encoder's bounds and E1's hard-negative bound
    assert blocked == "\n".join(body).count("\\blocked[") == 3 + 2 + 1


# --------------------------------------------------------------------------- 3. tab_perfold


def _confirmation_rows(drop: tuple[str, int, int] | None = None):
    from scripts.experiments import s4c_final_confirmation as F

    runs = {"E1": "own_outer_own_mc_mse_per_lead_b1_f{k}_s0_f{k}_s{h}",
            "C": "own_outer_own_cpilot_mse_per_lead_b1_f{k}_s0_f{k}_s{h}", "G": "anchor_rebaseline_f{k}_s{h}"}
    base = {"E1": 0.50, "C": 0.40, "G": 0.45}
    rows = []
    for who, tmpl in runs.items():
        for k in FOLDS:
            for h in SEEDS:
                if drop == (who, k, h):
                    continue
                for es, metric, _ in F.FRAMES:
                    rows.append(_row("m", es, metric, base[who] + 0.01 * k + 0.001 * h, split=f"outer_fold_{k}",
                                     seed=h, ci=(0.0, 1.0), notes="task=S4.C", run_id=tmpl.format(k=k, h=h)))
    return rows


def test_perfold_levels_differences_and_means(tmp_path):
    out = tmp_path / "tab_perfold.tex"
    blocked = S.build_perfold(_confirmation_rows(), out)
    text = out.read_text()
    body = [ln for ln in text.splitlines() if not ln.startswith("%%")]
    assert blocked == 0
    e1 = next(ln for ln in body if ln.startswith("\\quad E1 &")).rstrip(" \\").split(" & ")
    assert e1[1:] == ["0.501", "0.511", "0.521", "0.531", "0.541", "0.521"]  # mean over seeds 0-2 per fold
    dc = next(ln for ln in body if ln.startswith("\\quad E1 $-$ arm C")).rstrip(" \\").split(" & ")
    assert dc[1:] == ["+0.100"] * 6
    dg = next(ln for ln in body if ln.startswith("\\quad E1 $-$ CinC encoder")).rstrip(" \\").split(" & ")
    assert dg[1:] == ["+0.050"] * 6
    assert "D-064 pilot" in text and "Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Mean" in text


def test_perfold_blocks_a_fold_with_a_missing_seed(tmp_path):
    out = tmp_path / "tab_perfold.tex"
    blocked = S.build_perfold(_confirmation_rows(drop=("C", 2, 1)), out)
    body = [ln for ln in out.read_text().splitlines() if not ln.startswith("%%")]
    armc = next(ln for ln in body if ln.startswith("\\quad Arm C &")).rstrip(" \\").split(" & ")
    assert armc[3].startswith("\\blocked[") and armc[6].startswith("\\blocked[")  # fold 2 and the mean
    assert armc[1] == "0.401"
    # per frame: arm C's fold 2 and mean, and E1 - arm C on fold 2 and its mean
    assert blocked == 8 * 4


# --------------------------------------------------------------------------- 4. tab_entries_full


def _entries(tmp_path, n_ranked: int) -> Path:
    ents = [{"team": f"Team {i}", "submission_id": 2813 if i == 12 else 100 + i, "rank": i, "ranked": True,
             "registry_model": f"published_T{i}", "method": {"family": "cnn", "pretraining": "none",
                                                             "encoder_regime": "scratch", "demographics_input": False,
                                                             "label_handling": ["none"], "ensemble_size": 1}}
            for i in range(1, n_ranked + 1)]
    ents.append({"team": "Unranked", "submission_id": 999, "rank": None, "ranked": False,
                 "registry_model": "published_U", "method": {}})
    p = tmp_path / "entries.json"
    p.write_text(json.dumps({"entries": ents}))
    return p


def _published_rows(n_ranked: int, n_count: int):
    rows = []
    for i in range(1, n_ranked + 1):
        notes = f"task=external_published source=test team=Team {i} submission={100 + i} rank={i} single value"
        for es, _, _ in T.COHORTS:
            rows.append(_row(f"published_T{i}", es, "tpr_at_5", 0.5 - 0.01 * i, split="external_test", notes=notes,
                             objective="external_published"))
        rows.append(_row(f"published_T{i}", "ranked_test_score", "tpr_at_5", 0.5 - 0.01 * i, split="external_test",
                         notes=notes, objective="external_published"))
    rows.append(_row("dataset", "S9.competitors:cmp_entries_ranked", "count", n_count,
                     notes="task=S9.competitors source=scripts/experiments/s9_competitors.py"))
    return rows


def test_entries_full_lists_every_ranked_entry_with_tab_entries_cells(tmp_path):
    path = _entries(tmp_path, 14)
    rows = _published_rows(14, 14)
    out = tmp_path / "full.tex"
    assert S.build_entries_full(rows, out, path) == 0
    assert T.TOP_ENTRIES == 10  # the cap is restored
    body = [ln for ln in out.read_text().splitlines() if not ln.startswith("%%")]
    entry_rows = [ln for ln in body if re.match(r"^\d+ & ", ln)]
    assert [int(ln.split(" & ")[0]) for ln in entry_rows] == list(range(1, 15))
    assert "Unranked" not in out.read_text() and "Team 12 (original)" in out.read_text()
    T.build_entries(rows, tmp_path / "top.tex", path)
    top = [ln for ln in (tmp_path / "top.tex").read_text().splitlines() if re.match(r"^\d+ & ", ln)]
    # tab_entries' rows (top 10 and 2813, rank 12 here) are the full table's rows, cell for cell
    assert len(top) == 11 and top == [ln for ln in entry_rows if int(ln.split(" & ")[0]) in (*range(1, 11), 12)]
    assert "Count check (D-045): ranked entries: 14 table rows; 14 in cinc2025_entries.json" in out.read_text()


def test_entries_full_flags_a_count_mismatch(tmp_path):
    out = tmp_path / "full.tex"
    assert S.build_entries_full(_published_rows(14, 39), out, _entries(tmp_path, 14)) == 1
    assert "\\blocked[entry count: 14 rows vs registry 39]" in out.read_text()


# --------------------------------------------------------------------------- 5. tab_hyperparams


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_hyperparams_read_from_configs_and_code(tmp_path):
    root = tmp_path
    enc = ("name: own_{n}\nobjective: mse_align\ninit: {init}\ninit_encoder: results/runs/own_m_mse_x/encoder.pt\n"
           "arch: anchor\nbeta: 1.0\nbeta_schedule: constant\nmask_ratio: 0.75\nepochs: 12\nwarmup_epochs: 3\n"
           "batch_size: 512\nbase_lr: 1.0e-4\nweight_decay: 0.05\ngrad_clip: 1.0\namp: true\n"
           "data_source: signal_cache\nval_inner_fold: 3\n")
    _write(root, "configs/own_encoder/cpilot_mse.yaml", enc.format(n="cpilot_mse", init="random"))
    _write(root, "configs/own_encoder/m_mse.yaml", enc.format(n="m_mse", init="random"))
    _write(root, "configs/own_encoder/mc_mse.yaml", enc.format(n="mc_mse", init="file"))
    # final_mc_mse.yaml is missing: its row must be blocked
    _write(root, "src/objectives/pretrain_full.py", "lr = cfg.base_lr * cfg.batch_size / 256.0\n"
                                                    "opt = torch.optim.AdamW(params, lr=lr)\n")
    _write(root, "mm_mae/mm_maes/mm_mae.py", "effective_bs = self.batch_size * self.num_gpus * self.num_nodes\n"
                                             "torch.optim.AdamW(p, lr=self.base_learning_rate * effective_bs / 256,\n")
    _write(root, "src/train/head.py", "optimizer = torch.optim.AdamW(head.parameters())\n")
    _write(root, "src/baselines/train_cnn.py", "opt = torch.optim.Adam(model.parameters())\n")
    _write(root, "data/manifests/good_disco.json", json.dumps(
        {"epoch": 7, "arch": {"patch_size": 50}, "hparams": {"batch_size": 8, "num_gpus": 2, "num_nodes": 2,
                                                             "learning_rate": 1e-4, "mask_ratio": 0.9, "n_epochs": 20,
                                                             "n_epochs_warmup": 2}}))
    _write(root, S.HEAD_CONFIG, "feature_kind: cls\nlabel_policy: any_positive\nhead:\n  kind: non_linear\n"
                                "  base_lr: 0.001\n  batch_size: 100\n  weight_decay: 0.05\n  epochs: 1\n"
                                "  warmup_epochs: 50\n  schedule_epochs: 50\n  balanced: true\n  dropout: 0.3\n")
    _write(root, "configs/baselines/random.yaml", "run_name: baseline_random\nbaseline:\n  name: random\n  n_draws: 7\n")
    _write(root, "configs/baselines/resnet1d.yaml", "run_name: baseline_resnet1d\ncnn:\n  epochs: 4\n  batch_size: 16\n"
                                                    "  lr: 2.0e-3\n  weight_decay: 0.0\n  patience: 2\n")
    out = tmp_path / "tab_hyperparams.tex"
    blocked = S.build_hyperparams([], out, root=root)
    body = [ln for ln in out.read_text().splitlines() if not ln.startswith("%%")]
    armc = next(ln for ln in body if ln.startswith("Arm C")).split(" & ")
    # peak LR = base_lr x batch / 256 (rule read from the code); mask ratio from the YAML, patch from ANCHOR_ARCH
    assert armc[1:6] == ["AdamW", "$2\\times10^{-4}$", "512", "12 (3)", "0.75 / 50"]
    assert "init.\\ from M" in next(ln for ln in body if ln.startswith("E1 stage 2"))
    cinc = next(ln for ln in body if ln.startswith("CinC encoder")).split(" & ")
    assert cinc[1:6] == ["AdamW", "$1.25\\times10^{-5}$", "32", "20 (2)", "0.9 / 50"]
    head = next(ln for ln in body if ln.startswith("Per-lead heads")).split(" & ")
    assert head[1:5] == ["AdamW", "$3.91\\times10^{-4}$ (run at $1.95\\times10^{-4}$)", "100", "1 (50)"]
    assert next(ln for ln in body if ln.startswith("Random ranking")).endswith("7 random score draws \\\\")
    cnn = next(ln for ln in body if ln.startswith("Supervised 1D ResNet")).split(" & ")
    assert cnn[1:5] == ["Adam", "$2\\times10^{-3}$", "16", "4"]
    final = next(ln for ln in body if ln.startswith("E1, registered model"))
    assert final.count("\\blocked[config configs/own_encoder/final_mc_mse.yaml]") == 6
    assert blocked == 6


@pytest.mark.parametrize("x,expect", [(4e-4, "$4\\times10^{-4}$"), (3.90625e-4, "$3.91\\times10^{-4}$"),
                                      (0.05, "0.05"), (1024, "1{,}024"), (True, "yes"), (None, "--"),
                                      ([64, 128], "64, 128"), ("p2_near_normal", "p2\\_near\\_normal")])
def test_config_value_formats(x, expect):
    assert S.fv(x) == expect


# --------------------------------------------------------------------------- macros


def test_macros_letter_named_new_and_from_rows():
    rows = [_row("dataset", "S9.shift:line.pheno.RBBB.CODE-15%.10.2s.neg.with120", "share", 0.0325, ci=(0.019, 0.047)),
            _row("dataset", "S9.flaws:dup_rows", "count", 7134, notes=FLAWS)]
    got = {name: (value, kind) for name, value, kind, _ in S.macro_values(rows)}
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in got)
    assert got["lineRbbbCodeNegWith"] == (0.0325, "pct") and got["dupRows"] == (7134.0, "int")
    assert got["lineRbbbCodeNegWithout"][0] is None and got["nearDupSamiCode"][0] is None
    # wired into scripts/paper/macros.py: every name is part of the full macro set, and compute() rejects duplicates
    from scripts.paper import macros as MC
    names = [m.name for m in MC.compute([])]
    assert set(got) <= set(names) and len(names) == len(set(names))
