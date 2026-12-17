"""Rank-agreement metrics (``spearman``, ``kendall``; S9.warrant, D-023) and their registration path.

The tie-heavy cases are checked against independent textbook implementations written here: Spearman as the
Pearson correlation of average ranks, Kendall's tau-b by explicit pair counting.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from scripts.experiments import register_analysis as RA
from src.eval import metrics as M
from src.eval import registry as R


def _average_ranks(v):
    v = list(v)
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _spearman_textbook(x, y):
    rx, ry = np.array(_average_ranks(x)), np.array(_average_ranks(y))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def _kendall_b_textbook(x, y):
    nc = nd = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if dx == 0 and dy == 0:
            tx += 1
            ty += 1
        elif dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif dx == dy:
            nc += 1
        else:
            nd += 1
    n0 = len(x) * (len(x) - 1) // 2
    return (nc - nd) / math.sqrt((n0 - tx) * (n0 - ty))


TIED = [
    ([1, 2, 2, 3, 4, 4, 4, 5], [2, 1, 3, 3, 5, 4, 4, 6]),
    ([0.41, 0.40, 0.41, 0.38, 0.43, 0.43, 0.39, 0.42, 0.42, 0.43, 0.39, 0.43, 0.43],
     [0.27, 0.26, 0.28, 0.26, 0.29, 0.28, 0.26, 0.29, 0.30, 0.30, 0.26, 0.30, 0.30]),
    ([3, 1, 4, 1, 5, 9, 2, 6], [2, 7, 1, 8, 2, 8, 1, 8]),
]


@pytest.mark.parametrize("x, y", TIED)
def test_tie_handling_matches_textbook_definitions(x, y):
    assert M.spearman(x, y) == pytest.approx(_spearman_textbook(x, y), abs=1e-12)
    assert M.kendall(x, y) == pytest.approx(_kendall_b_textbook(x, y), abs=1e-12)


def test_monotone_agreement_and_reversal():
    x = np.array([0.1, 0.5, 0.2, 0.9, 0.3])
    assert M.spearman(x, np.exp(x)) == pytest.approx(1.0)
    assert M.kendall(x, x ** 3) == pytest.approx(1.0)
    assert M.spearman(x, -x) == pytest.approx(-1.0)
    assert M.kendall(x, 1 - x) == pytest.approx(-1.0)


def test_symmetric_in_its_arguments():
    x, y = TIED[2]
    assert M.spearman(x, y) == pytest.approx(M.spearman(y, x))
    assert M.kendall(x, y) == pytest.approx(M.kendall(y, x))


def test_no_ordering_gives_nan_not_zero():
    assert math.isnan(M.spearman([1, 1, 1], [1, 2, 3]))
    assert math.isnan(M.kendall([1, 2, 3], [4, 4, 4]))
    assert math.isnan(M.spearman([1], [2]))
    assert math.isnan(M.kendall([], []))


def test_unpaired_or_missing_inputs_are_rejected():
    with pytest.raises(ValueError):
        M.spearman([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        M.kendall([1, 2, np.nan], [1, 2, 3])


def test_floating_point_noise_is_not_a_tie_so_callers_round():
    # 0.1 + 0.2 and 0.3 are the same quantity; ranked as given they are distinct
    x = [0.1 + 0.2, 0.3, 0.5, 0.7]
    y = [2.0, 1.0, 3.0, 4.0]
    assert M.kendall(x, y) == pytest.approx(1.0)
    assert M.kendall(np.round(x, 12), y) == pytest.approx(_kendall_b_textbook([0.3, 0.3, 0.5, 0.7], y))
    assert M.kendall(np.round(x, 12), y) < 1.0


def test_rank_metrics_are_named_and_exported():
    assert M.RANK_CORRELATIONS == {"spearman": M.spearman, "kendall": M.kendall}
    for name in ("spearman", "kendall", "RANK_CORRELATIONS"):
        assert name in M.__all__
    assert not M.is_descriptive_metric("spearman")


def test_register_analysis_accepts_and_writes_rank_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "git_sha", lambda short=False: "test")   # registry.append stamps every row
    assert RA.known_metric("spearman") and RA.known_metric("kendall")
    assert {"spearman", "kendall"} <= RA.SCALAR_METRICS
    assert not RA.known_metric("pearson")
    reg = tmp_path / "registry.jsonl"
    an = RA.Analysis("warrant", "unit", script=__file__, params={"t": 1}, model="family_unit", split="outer_fold_0",
                     registry_path=reg, git_sha="x" * 40)
    x, y = TIED[1]
    rec = an.scalar("rank.P2_near_normal", "spearman", M.spearman(x, y), ci=(0.5, 0.99), n_total=len(x),
                    notes="unit test")
    assert rec["status"] == "written"
    with pytest.raises(ValueError):
        an.scalar("rank.P2_near_normal", "pearson", 0.5, ci=(0.4, 0.6))
    rows = list(R.read(reg))
    assert len(rows) == 1
    row = rows[0]
    assert row["metric"] == "spearman" and row["eval_set"] == "S9.warrant:rank.P2_near_normal"
    assert row["model"] == "family_unit" and row["value"] == pytest.approx(M.spearman(x, y))
    assert R.is_analysis(row) and "task=S9.warrant" in row["notes"]
