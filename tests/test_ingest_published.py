"""Published-leaderboard ingestion and the named rule-5 exemption (D-043, D-044)."""

from __future__ import annotations

from scripts.paper import ingest_published as IP
from src.eval import registry as R

HEADER = ["Rank", "Challenge score (test set)", "Challenge Submission ID", "Team Name"]
for label, _, _ in IP.COHORTS:
    for col in ("Challenge score", "AUROC", "AUPRC", "Accuracy", "F-measure"):
        HEADER.append(f"{col} ({label})")


def _tsv(tmp_path, rows):
    p = tmp_path / "r.tsv"
    p.write_text("\n".join("\t".join(map(str, r)) for r in [HEADER] + rows) + "\n", encoding="utf-8")
    return p


def test_rows_skip_accuracy_and_blank_cells(tmp_path):
    vals = [0.4, 0.8, 0.3, 0.99, 0.1] * 4
    vals[15 + 1] = ""  # ELSA AUROC blank
    p = _tsv(tmp_path, [[12, 0.226, 2813, "Swiss Beats-Net"] + vals])
    rows = IP.rows_from_tsv(p, git_sha="abc", timestamp=R.utc_now())
    metrics = {r["metric"] for r in rows}
    assert metrics == {"tpr_at_5", "auroc", "auprc"}  # no accuracy / F-measure (D-036)
    assert len(rows) == 1 + 4 * 3 - 1
    assert all(r["model"] == "published_Swiss_Beats_Net" and r["ci_low"] is None if "ci_low" in r else True for r in rows)
    for r in rows:
        R.validate(r)
        assert R.is_external(r)


def test_external_rows_only_enter_paper_ready_when_asked(tmp_path):
    p = _tsv(tmp_path, [[1, 0.323, 2372, "A"] + [0.4, 0.8, 0.3, 0.9, 0.1] * 4])
    ext = IP.rows_from_tsv(p, git_sha="abc", timestamp=R.utc_now())
    internal = [dict(run_id=f"x_s{s}", git_sha="a", config_sha="c", seed=s, model="m", objective="none",
                     split="outer_fold_0", eval_set="P2_near_normal", metric="tpr_at_5", value=0.3,
                     ci_low=0.2, ci_high=0.4, provisional=False, timestamp=R.utc_now()) for s in range(3)]
    assert all(k[1] != IP.OBJECTIVE for k in R.paper_ready(ext + internal))
    ready = R.paper_ready(ext + internal, include_external=True)
    assert any(k[1] == IP.OBJECTIVE for k in ready)
    assert ("m", "none", None, "outer_fold_0", "P2_near_normal", "tpr_at_5") in ready


def test_ingest_is_idempotent(tmp_path):
    p = _tsv(tmp_path, [[1, 0.323, 2372, "A"] + [0.4, 0.8, 0.3, 0.9, 0.1] * 4])
    reg = tmp_path / "reg.jsonl"
    assert IP.main(["--tsv", str(p), "--registry", str(reg)]) == 0
    n = len(list(R.read(reg)))
    assert IP.main(["--tsv", str(p), "--registry", str(reg)]) == 0
    assert len(list(R.read(reg))) == n == 13
