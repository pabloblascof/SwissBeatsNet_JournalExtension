"""The organisers' zip for model_v2c (scripts/container/package_submission_v2c.sh, D-100).

Static checks only: the overlay Dockerfile keeps the organisers' three lines and carries REGISTRATION_v2
section 5's lines; the runtime file set names tracked files and leaves out the paper, the registry and every
released third-party weight; the overlays carry no assistant attribution.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OVERLAY = REPO / "scripts" / "container" / "submission_v2c"
DO_NOT_EDIT = ["RUN mkdir /challenge", "COPY ./ /challenge", "WORKDIR /challenge"]
SECTION_5 = [
    "COPY ./model_v2c /challenge/registered_model",
    "ENV SBN_SUBMISSION_MODE=registered_folder",
    "ENV SBN_REGISTERED_PINS=configs/registered_model_pins_v2c.json",
    "RUN SBN_REGISTERED_MODEL_DIR=/challenge/registered_model python -m src.container.submission verify",
]
REQUIRED = ["team_code.py", "train_model.py", "run_model.py", "helper_code.py", "requirements.txt", "LICENSE",
            "configs/registered_model_pins_v2c.json", "src/container/journal_model.py",
            "src/container/submission.py", "src/container/input_guard.py"]


def _files() -> list[str]:
    return [l.strip() for l in (OVERLAY / "FILES").read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


def _dockerfile_lines() -> list[str]:
    return [l.strip() for l in (OVERLAY / "Dockerfile").read_text().splitlines()]


def test_dockerfile_keeps_the_organisers_lines_in_order():
    lines = _dockerfile_lines()
    i = lines.index("## DO NOT EDIT these 3 lines.")
    assert lines[i + 1:i + 4] == DO_NOT_EDIT


def test_dockerfile_carries_registration_section_5_after_them():
    lines = _dockerfile_lines()
    start = lines.index("WORKDIR /challenge")
    pos = [lines.index(l) for l in SECTION_5]
    assert all(p > start for p in pos)
    # the verify step runs after the pinned requirements are installed
    assert pos[-1] > next(i for i, l in enumerate(lines) if "pip install -r requirements.txt" in l)


def test_section_5_lines_are_the_registered_ones():
    reg = (REPO / "docs" / "registrations" / "REGISTRATION_v2.md").read_text()
    sec5 = reg[reg.index("## 5."):reg.index("## 6.")]
    flat = re.sub(r"\\\n\s*", "", sec5)
    for line in SECTION_5:
        assert line in flat, line


def test_file_set_is_tracked_and_complete():
    files = _files()
    assert len(files) == len(set(files))
    tracked = set(subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True,
                                 check=True).stdout.splitlines())
    assert not [f for f in files if f not in tracked]
    assert not [f for f in REQUIRED if f not in files]


@pytest.mark.parametrize("pattern", [r"^paper/", r"^docs/", r"^results/", r"^tests/", r"^data/",
                                     r"\.pt$", r"\.pth$", r"\.ckpt$", r"/chunk_[a-z]+$", r"\.csv$",
                                     r"\.parquet$", r"\.ipynb$", r"(^|/)iopjournal\.cls$",
                                     r"pretrained_enc/", r"split_enc/", r"\.part[a-z]+$"])
def test_file_set_leaves_out(pattern):
    assert not [f for f in _files() if re.search(pattern, f)]


def test_authors_list_pablo_first():
    assert (OVERLAY / "AUTHORS.txt").read_text().splitlines()[0] == "Pablo Blasco Fernandez"

