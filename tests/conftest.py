"""Tests that check material not included in this public release.

The manuscript sources (paper/), the experiment outputs (results/experiments/) and the project virtual
environment (.venv/) are not distributed, and the results registry ships compressed
(results/registry.jsonl.gz). The tests below need one of those inputs; each is skipped, with the reason shown,
when its input is absent, and runs unchanged otherwise.
"""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: test node id prefix -> input it needs (relative to the repository root)
NEEDS = {
    "tests/test_refs_candidates.py": "paper/refs_candidates.bib",
    "tests/test_lint_numbers.py::test_manuscript_has_no_metric_literal": "paper/main.tex",
    "tests/test_lint_numbers.py::test_default_files_cover_the_supplement": "paper/supplement.tex",
    "tests/test_single_shot_registration.py::test_each_registered_prediction_appears_word_for_word":
        "paper/supplement.tex",
    "tests/test_single_shot_registration.py::test_closing_rule_is_restated": "paper/supplement.tex",
    "tests/test_fig_diagrams.py::test_every_key_in_the_sources_is_known": "results/experiments",
    "tests/test_fig_diagrams.py::test_s4c_outcomes_match_the_recorded_decisions": "results/experiments",
    "tests/test_fig_diagrams.py::test_prefixed_keys_reach_the_caption_sources": "results/experiments",
    "tests/test_wave3.py::test_anchor_config_hash_and_sampler_are_unchanged": "results/registry.jsonl",
    "tests/test_s9_competitors.py": "results/registry.jsonl",
    "tests/test_wave3.py::test_relay_launches_the_stage2_driver_once_and_returns_its_exit": ".venv/bin/python",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        rel = Path(str(item.fspath)).resolve().relative_to(REPO).as_posix()
        node = rel + "::" + item.name.split("[")[0]
        for prefix, need in NEEDS.items():
            if (node == prefix or rel == prefix) and not (REPO / need).exists():
                item.add_marker(pytest.mark.skip(reason=f"needs {need}, not included in the public release"))
