"""The registry is the contract between runs and the manuscript, so its
guarantees are tested rather than assumed."""

from __future__ import annotations

import json

import pytest

from src.eval.registry import (
    REQUIRED_FIELDS,
    RegistryError,
    Row,
    append,
    paper_ready,
    read,
    utc_now,
)


def make_row(**over):
    base = dict(
        run_id="anchor-2813",
        git_sha="abc1234",
        config_sha="def5678",
        seed=0,
        model="vit_base_p50",
        objective="mse_align",
        split="outer_fold_2",
        eval_set="P2_near_normal",
        metric="tpr_at_5",
        value=0.213,
        provisional=False,
        timestamp=utc_now(),
        ci_low=0.181,
        ci_high=0.247,
    )
    base.update(over)
    return base


def test_roundtrip(tmp_path):
    path = tmp_path / "registry.jsonl"
    written = append(make_row(), path=path)
    (back,) = list(read(path))
    assert back == written
    assert back["metric"] == "tpr_at_5"


def test_append_only(tmp_path):
    """A second append must not disturb the first row."""
    path = tmp_path / "registry.jsonl"
    append(make_row(seed=0), path=path)
    append(make_row(seed=1, value=0.22), path=path)
    rows = list(read(path))
    assert [r["seed"] for r in rows] == [0, 1]
    assert rows[0]["value"] == 0.213


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_required_field_rejected(tmp_path, field):
    row = make_row()
    row.pop(field)
    # timestamp and git_sha are defaulted by append(), so test validate() path
    if field in {"timestamp", "git_sha"}:
        pytest.skip(f"{field} is auto-filled by append()")
    with pytest.raises(RegistryError, match="missing required"):
        append(row, path=tmp_path / "r.jsonl")


def test_unknown_field_rejected(tmp_path):
    with pytest.raises(RegistryError, match="unknown field"):
        append(make_row(auroc_but_typoed=0.5), path=tmp_path / "r.jsonl")


def test_value_outside_ci_rejected(tmp_path):
    with pytest.raises(RegistryError, match="outside its CI"):
        append(make_row(value=0.9), path=tmp_path / "r.jsonl")


def test_half_a_ci_rejected(tmp_path):
    row = make_row()
    row.pop("ci_high")
    with pytest.raises(RegistryError, match="together"):
        append(row, path=tmp_path / "r.jsonl")


def test_bool_is_not_a_seed(tmp_path):
    with pytest.raises(RegistryError, match="seed must be an int"):
        append(make_row(seed=True), path=tmp_path / "r.jsonl")


def test_corrupt_line_rejected(tmp_path):
    path = tmp_path / "registry.jsonl"
    path.write_text(json.dumps(make_row()) + "\n{ not json\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="not valid JSON"):
        list(read(path))


# --- rule 5: >=3 seeds and bootstrap CIs before anything reaches the paper ---


def test_paper_ready_needs_three_seeds(tmp_path):
    path = tmp_path / "r.jsonl"
    for seed in (0, 1):
        append(make_row(seed=seed), path=path)
    assert paper_ready(read(path)) == {}

    append(make_row(seed=2), path=path)
    assert len(paper_ready(read(path))) == 1


def test_provisional_row_poisons_its_group(tmp_path):
    path = tmp_path / "r.jsonl"
    for seed in (0, 1, 2):
        append(make_row(seed=seed, provisional=(seed == 2)), path=path)
    assert paper_ready(read(path)) == {}


def test_group_without_ci_is_not_paper_ready(tmp_path):
    path = tmp_path / "r.jsonl"
    for seed in (0, 1, 2):
        row = make_row(seed=seed)
        row.pop("ci_low")
        row.pop("ci_high")
        append(row, path=path)
    assert paper_ready(read(path)) == {}


def test_groups_are_separated_by_beta(tmp_path):
    """beta distinguishes configurations; rows must not pool across it."""
    path = tmp_path / "r.jsonl"
    for beta in (0.0, 0.25):
        for seed in (0, 1, 2):
            append(make_row(seed=seed, beta=beta), path=path)
    assert len(paper_ready(read(path))) == 2


def test_dataclass_row_accepted(tmp_path):
    path = tmp_path / "r.jsonl"
    append(Row(**make_row()), path=path)
    assert len(list(read(path))) == 1
