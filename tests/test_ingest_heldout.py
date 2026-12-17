"""scripts/paper/ingest_heldout.py: parse the organisers' focus-issue email (S7.5, D-103)."""
import pytest

from scripts.paper import ingest_heldout as H
from src.eval import registry as R

EMAIL = """Dear Challenger,

[submission ID]: F99
[timestamp]:     11/4/2026 14:38:43 ET
[commit]:        abc123

Challenge score    AUROC    AUPRC    Accuracy    F-measure
test-reds-ii    0.279    0.730    0.112    0.974    0.125
validation    0.345    0.745    0.251    0.981    0.128
test-samitrop-iii    0.304    0.741    0.142    0.976    0.198
test-elsa-brasil    0.054    0.496    0.025    0.954    0.034
This entry was your 1st of 2 entries for the focus issue phase.
"""


def test_rows(tmp_path):
    p = tmp_path / "e.txt"
    p.write_text(EMAIL)
    rows = H.rows_from_email(p, model="m", objective="o", git_sha="g", timestamp="2026-11-12T00:00:00+00:00")
    assert len(rows) == 12  # 4 cohorts x 3 metrics; accuracy and F-measure not ingested
    got = {(r["split"], r["eval_set"], r["metric"]): r["value"] for r in rows}
    assert got[("external_test", "ELSA-Brasil", "auroc")] == 0.496
    assert got[("external_test", "SaMi-Trop_3", "tpr_at_5")] == 0.304
    assert got[("external_validation", "REDS-II", "auprc")] == 0.251
    for r in rows:
        assert r["run_id"] == "heldout_F99"
        assert R.is_external(r)
        R.validate(r)


def test_rejects_missing_row(tmp_path):
    p = tmp_path / "e.txt"
    p.write_text("\n".join(l for l in EMAIL.splitlines() if not l.startswith("test-elsa")))
    with pytest.raises(H.EmailFormatError):
        H.rows_from_email(p, model="m", objective="o", git_sha="g", timestamp="t")


def test_rejects_short_row(tmp_path):
    p = tmp_path / "e.txt"
    p.write_text(EMAIL.replace("0.054    0.496    0.025    0.954    0.034", "0.054    0.496"))
    with pytest.raises(H.EmailFormatError):
        H.rows_from_email(p, model="m", objective="o", git_sha="g", timestamp="t")
