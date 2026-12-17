"""scripts/paper/make_figures.py: discovery and running of fig_<name>.py generators,
and the tectonic wrapper scripts/paper/tex.sh (skipped where the engine is absent)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.paper import make_figures as MF  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TECTONIC = Path(os.environ.get("TECTONIC", "/tmp/sbn_tectonic/tectonic"))

DUMMY = '''
from pathlib import Path
from scripts.paper import figstyle as fs

def build(out_dir: Path) -> list[Path]:
    fig, ax = fs.new_figure("single", 4.0)
    ax.plot([0, 1], [0, 1], **fs.model_style("e1").line_kw())
    fs.panel_label(ax, "a")
    paths = fs.savefig(fig, "dummy", out_dir)
    paths.append(fs.write_caption("dummy", "A test figure.", sources=["synthetic"], out_dir=out_dir))
    return paths
'''

NO_CAPTION = '''
from scripts.paper import figstyle as fs

def build(out_dir):
    fig, ax = fs.new_figure("single", 4.0)
    return fs.savefig(fig, "nocaption", out_dir)
'''

BROKEN = '''
def build(out_dir):
    raise RuntimeError("deliberately broken")
'''

LIAR = '''
def build(out_dir):
    return [out_dir / "never_written.pdf"]
'''


@pytest.fixture()
def figs(tmp_path):
    d = tmp_path / "figs"
    d.mkdir()
    (d / "fig_dummy.py").write_text(DUMMY)
    (d / "fig_nocaption.py").write_text(NO_CAPTION)
    (d / "fig_broken.py").write_text(BROKEN)
    (d / "fig_liar.py").write_text(LIAR)
    (d / "_helper.py").write_text("X = 1\n")
    (d / "fig__private.py").write_text(BROKEN)
    (d / "notes.py").write_text(BROKEN)
    return d


def test_discover_finds_only_generators(figs):
    found = MF.discover(figs)
    assert list(found) == ["broken", "dummy", "liar", "nocaption"]
    assert found["dummy"].name == "fig_dummy.py"
    assert MF.discover(figs / "absent") == {}


def test_real_package_is_discoverable():
    assert (MF.FIGS_DIR / "__init__.py").exists()
    found = MF.discover()
    assert all(p.parent == MF.FIGS_DIR and p.name.startswith("fig_") for p in found.values())


@pytest.mark.parametrize("given", ["dummy", "fig_dummy", "fig_dummy.py", "scripts/paper/figs/fig_dummy.py"])
def test_names_normalise(figs, given):
    assert list(MF.select(MF.discover(figs), [given])) == ["dummy"]


def test_unknown_name_raises(figs):
    with pytest.raises(ValueError, match="unknown figure"):
        MF.select(MF.discover(figs), ["nope"])


def test_run_builds_reports_and_isolates_failures(figs, tmp_path):
    out = tmp_path / "out"
    outcomes = {o.name: o for o in MF.run(None, out, figs_dir=figs, verbose=False)}
    assert outcomes["dummy"].ok
    assert {p.name for p in outcomes["dummy"].outputs} == {"dummy.pdf", "dummy.png", "dummy.caption.md"}
    assert outcomes["dummy"].missing_captions == []
    assert outcomes["nocaption"].ok and outcomes["nocaption"].missing_captions == ["nocaption"]
    assert not outcomes["broken"].ok and "deliberately broken" in outcomes["broken"].error
    assert not outcomes["liar"].ok and "do not exist" in outcomes["liar"].error
    assert (out / "dummy.pdf").read_bytes().startswith(b"%PDF")


def test_only_and_strict_and_fail_fast(figs, tmp_path):
    (oc,) = MF.run(["dummy"], tmp_path / "a", figs_dir=figs, verbose=False)
    assert oc.ok
    (oc,) = MF.run(["nocaption"], tmp_path / "b", figs_dir=figs, strict=True, verbose=False)
    assert not oc.ok and "caption" in oc.error
    ocs = MF.run(["broken", "dummy"], tmp_path / "c", figs_dir=figs, fail_fast=True, verbose=False)
    assert [o.name for o in ocs] == ["broken"]


def test_cli_exit_codes(figs, tmp_path, capsys):
    assert MF.main(["--figs-dir", str(figs), "--list"]) == 0
    assert "dummy" in capsys.readouterr().out
    assert MF.main(["--figs-dir", str(figs), "--out-dir", str(tmp_path / "o"), "--only", "dummy"]) == 0
    assert MF.main(["--figs-dir", str(figs), "--out-dir", str(tmp_path / "o"), "--only", "broken"]) == 1
    assert MF.main(["--figs-dir", str(figs), "--only", "nope"]) == 2


def test_generators_do_not_leak_rcparams(figs, tmp_path):
    (figs / "fig_aaa_leaky.py").write_text(
        "import matplotlib.pyplot as plt\n"
        "def build(out_dir):\n"
        "    plt.rcParams['font.size'] = 30\n"
        "    p = out_dir / 'leaky.txt'; p.write_text('x'); return [p]\n")
    (figs / "fig_zzz_check.py").write_text(
        "import matplotlib.pyplot as plt\n"
        "def build(out_dir):\n"
        "    assert plt.rcParams['font.size'] == 8.5, plt.rcParams['font.size']\n"
        "    p = out_dir / 'check.txt'; p.write_text('x'); return [p]\n")
    outcomes = {o.name: o for o in MF.run(["aaa_leaky", "zzz_check"], tmp_path / "o", figs_dir=figs, verbose=False)}
    assert outcomes["zzz_check"].ok, outcomes["zzz_check"].error


needs_tectonic = pytest.mark.skipif(not TECTONIC.exists(), reason="tectonic engine not installed at /tmp/sbn_tectonic")


@needs_tectonic
def test_compile_tex_diagram(tmp_path):
    src = tmp_path / "diag.tex"
    src.write_text("\\documentclass[border=2pt]{standalone}\n\\begin{document}\nECG $\\rightarrow$ ViT\n"
                   "\\end{document}\n")
    out = MF.compile_tex(src, tmp_path / "out", png=True)
    assert [p.name for p in out] == ["diag.pdf", "diag.png"]
    assert all(p.exists() for p in out)
    bad = tmp_path / "bad.tex"
    bad.write_text("\\documentclass{article}\n\\begin{document}\n\\nosuchmacro\n\\end{document}\n")
    with pytest.raises(RuntimeError, match="tex.sh failed"):
        MF.compile_tex(bad, tmp_path / "out")


@needs_tectonic
def test_tex_sh_body_check_never_writes_iopjournal_cls(tmp_path):
    before = set((REPO / "paper").iterdir())
    proc = subprocess.run(["bash", str(MF.TEX_SH), "--quiet", "--outdir", str(tmp_path), str(REPO / "paper" / "main.tex")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "main.pdf").exists()
    assert not (REPO / "paper" / "iopjournal.cls").exists()
    assert set((REPO / "paper").iterdir()) == before
