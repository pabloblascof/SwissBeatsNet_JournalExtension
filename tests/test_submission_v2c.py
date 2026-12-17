"""model_v2c, the registered single model (D-092): E1 alone, one slot, no output combination.

* The registration draft's pins table equals ``configs/registered_model_pins_v2c.json``, which pins the
  folder ``model_v2c`` without good_disco.
* Its encoder chunks and head are byte-identical to the superseded ``model_v2b``'s E1 slot (same E1-final
  encoder, same fit_final head), so nothing was refitted when stacking was dropped.
* The local ``model_v2c/`` (when built) matches the pins byte for byte, holds one slot ``final`` with no
  ``output`` key, and binarises at the top 5% of its head's in-sample scores.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.container import journal_model as JM  # noqa: E402
from src.container import submission as S  # noqa: E402

PINS = REPO_ROOT / "configs" / "registered_model_pins_v2c.json"
PINS_V2B = REPO_ROOT / "configs" / "registered_model_pins_v2b.json"
DRAFT = REPO_ROOT / "docs" / "registrations" / "REGISTRATION_v2.md"


@pytest.fixture(scope="module")
def pins():
    if not PINS.is_file():
        pytest.skip("model_v2c pins not present")
    return S.load_pins(PINS)


def test_registration_table_matches_the_v2c_pins(pins):
    assert pins["good_disco_sha256"] is None and pins["folder"] == "model_v2c"
    assert pins["encoder"]["run_id"] == "own_final_mc_mse_per_lead_b1_all_s0"
    assert pins["head_fit"]["dir"] == "results/final/own_final_mc_allfolds_s0"
    if not DRAFT.is_file():
        pytest.skip("registration draft not present")
    text = DRAFT.read_text()
    assert "registers `model_v2c/`" in text
    table = dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", text, flags=re.M))
    assert table == pins["files"]


def test_v2c_is_v2b_e1_slot_byte_for_byte(pins):
    if not PINS_V2B.is_file():
        pytest.skip("model_v2b pins not present")
    v2b = S.load_pins(PINS_V2B)["files"]
    files = pins["files"]
    chunks = {k: v for k, v in files.items() if k.startswith("encoder_chunks/")}
    assert chunks and chunks == {k: v for k, v in v2b.items() if k.startswith("encoder_chunks/")}
    assert files["head_final.pt"] == v2b["head_e1.pt"]
    assert set(files) == set(chunks) | {"head_final.pt", "export.json", JM.MANIFEST_NAME}


def test_the_local_v2c_folder_matches_the_pins(pins):
    folder = REPO_ROOT / "model_v2c"
    if not (folder / JM.MANIFEST_NAME).is_file():
        pytest.skip("model_v2c not built here")
    info = S.verify_registered_folder(folder, pins)
    assert info["ignored"] == []
    man = json.loads((folder / JM.MANIFEST_NAME).read_text())
    assert [s["name"] for s in man["slots"]] == ["final"] and "output" not in man
    assert man["output_slot"] == "final"
    assert man["binarization"]["kind"] == "top_fraction" and man["binarization"]["fraction"] == 0.05
    assert abs(man["binarization"]["threshold_logit"] - 1.3079528331756591) < 1e-9
