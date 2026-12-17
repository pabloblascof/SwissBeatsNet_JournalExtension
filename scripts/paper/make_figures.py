"""Build the paper's figures from their generators, ``scripts/paper/figs/fig_<name>.py``.

Each generator exposes ``build(out_dir: Path) -> list[Path]`` (see
``scripts/paper/figs/__init__.py`` for the contract) and draws with
:mod:`scripts.paper.figstyle`. This driver discovers the generators, runs all
of them or a selection, checks what each returned, and reports. A generator
that raises is reported and the others still run (``--fail-fast`` stops at
the first); the exit status is 1 if any failed.

::

    python -m scripts.paper.make_figures                       # every fig_*.py into paper/figures/
    python -m scripts.paper.make_figures --list                # what would run
    python -m scripts.paper.make_figures --only age_shift --only fig_leaderboard
    python -m scripts.paper.make_figures --out-dir /tmp/figs   # a scratch build
    python -m scripts.paper.make_figures --strict              # a missing caption is a failure

The tables and the two older figures (``p1_curves``, ``reliability``) are
still built by ``python -m scripts.paper.build``; run both to regenerate
everything.

:func:`compile_tex` is the Python entry to ``scripts/paper/tex.sh`` for
generators whose figure is a TikZ diagram.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib
import importlib.util
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/sbn_mpl_{getpass.getuser()}")

FIGS_DIR = Path(__file__).resolve().parent / "figs"
FIG_DIR = REPO_ROOT / "paper" / "figures"
TEX_SH = Path(__file__).resolve().parent / "tex.sh"
PREFIX = "fig_"

#: The journal paper's figures (IOP widths: 15 cm double, 8.5 cm single column; main figures <= 12 cm tall):
#: output name -> generator name (``scripts/paper/figs/fig_<generator>.py``), in the order the plan numbers them
#: (``docs/paper_handoff/11_PAPER_STRATEGY.md`` section 3). Generators are still discovered by file name; this
#: map only documents which output belongs where, and ``tests/test_paper_main_figures.py`` checks it.
MAIN_FIGURES = {
    "fig_design": "design",            # Fig. 1 study design (design constants only)
    "fig_field": "field",              # Fig. 2 field collapse on the hidden cohorts
    "fig_phenotype": "phenotype",      # Fig. 3 phenotype gradient
    "fig_acquisition": "acquisition",  # Fig. 4 acquisition shortcuts
    "fig_lodo": "lodo",                # Fig. 5 leave one corpus out
    "fig_registered": "registered",    # Fig. 6 registered model and held-out runs
}
#: Supplementary versions holding the panels moved out of the main figures.
SUPPLEMENT_FIGURES = {
    "leaderboard_supp": "leaderboard",
    "subgroups_supp": "subgroups",
    "shift_supp": "shift",
    "generalisation_supp": "generalisation",
}


@dataclass
class Outcome:
    """What one generator did."""

    name: str
    path: Path
    outputs: list[Path] = field(default_factory=list)
    error: Optional[str] = None
    seconds: float = 0.0
    missing_captions: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None


def discover(figs_dir: Path | str = FIGS_DIR) -> dict[str, Path]:
    """``{name: path}`` for every ``fig_<name>.py`` in ``figs_dir`` (sorted by name).

    Files starting with an underscore, and anything not named ``fig_*.py``,
    are not generators.
    """
    figs_dir = Path(figs_dir)
    if not figs_dir.is_dir():
        return {}
    found = {}
    for p in sorted(figs_dir.glob(f"{PREFIX}*.py")):
        name = p.stem[len(PREFIX):]
        if name and not name.startswith("_"):
            found[name] = p
    return found


def normalise_name(name: str) -> str:
    """``age_shift``, ``fig_age_shift`` and ``fig_age_shift.py`` all name ``age_shift``."""
    n = Path(str(name)).name
    if n.endswith(".py"):
        n = n[:-3]
    if n.startswith(PREFIX):
        n = n[len(PREFIX):]
    return n


def select(available: dict[str, Path], only: Optional[Iterable[str]] = None) -> dict[str, Path]:
    """The generators named in ``only`` (all when ``None``); unknown names raise ``ValueError``."""
    if not only:
        return dict(available)
    wanted = [normalise_name(n) for n in only]
    unknown = [n for n in wanted if n not in available]
    if unknown:
        raise ValueError(f"unknown figure(s) {unknown}; available: {sorted(available)}")
    return {n: available[n] for n in dict.fromkeys(wanted)}


def load(path: Path):
    """Import a generator module.

    A module in the package directory is imported as
    ``scripts.paper.figs.fig_<name>`` (so it may import package helpers); a
    module elsewhere (tests) under a private name derived from its path.
    """
    path = Path(path).resolve()
    if path.parent == FIGS_DIR:
        mod_name = f"scripts.paper.figs.{path.stem}"
        if mod_name in sys.modules:
            return importlib.reload(sys.modules[mod_name])
        return importlib.import_module(mod_name)
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    mod_name = f"_sbn_fig_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _check_outputs(name: str, result) -> list[Path]:
    if result is None:
        raise TypeError(f"fig_{name}.build() returned None; it must return the list of files it wrote")
    if isinstance(result, (str, Path)):
        result = [result]
    outputs = [Path(p) for p in result]
    if not outputs:
        raise ValueError(f"fig_{name}.build() wrote nothing")
    missing = [str(p) for p in outputs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"fig_{name}.build() returned paths that do not exist: {missing}")
    return outputs


def _missing_captions(outputs: Sequence[Path]) -> list[str]:
    """Figure PDFs among ``outputs`` with no sibling ``<name>.caption.md``."""
    return [p.stem for p in outputs if p.suffix == ".pdf" and not p.with_name(f"{p.stem}.caption.md").exists()]


def run(
    only: Optional[Iterable[str]] = None,
    out_dir: Path | str | None = None,
    *,
    figs_dir: Path | str = FIGS_DIR,
    fail_fast: bool = False,
    strict: bool = False,
    verbose: bool = True,
) -> list[Outcome]:
    """Run the selected generators into ``out_dir`` (default ``paper/figures/``); return their outcomes.

    rcParams are reset to matplotlib's defaults and the house style
    re-applied before each generator, and every figure is closed after it,
    so generators cannot leak state into one another. ``strict`` turns a
    missing caption file into a failure.
    """
    import matplotlib.pyplot as plt

    from scripts.paper import figstyle as fs

    out = Path(out_dir) if out_dir is not None else FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    chosen = select(discover(figs_dir), only)
    outcomes: list[Outcome] = []
    for name, path in chosen.items():
        oc = Outcome(name=name, path=path)
        t0 = time.perf_counter()
        try:
            plt.rcdefaults()
            fs.use()
            module = load(path)
            if not callable(getattr(module, "build", None)):
                raise AttributeError(f"{path.name} has no build(out_dir) function")
            oc.outputs = _check_outputs(name, module.build(out))
            oc.missing_captions = _missing_captions(oc.outputs)
            if strict and oc.missing_captions:
                raise FileNotFoundError(f"no caption file for {oc.missing_captions} (figstyle.write_caption)")
        except Exception as exc:  # report and continue: one broken figure must not hide the others
            oc.error = f"{type(exc).__name__}: {exc}"
            if verbose:
                traceback.print_exc()
        finally:
            plt.close("all")
            oc.seconds = time.perf_counter() - t0
        outcomes.append(oc)
        if verbose:
            _print_outcome(oc)
        if fail_fast and not oc.ok:
            break
    return outcomes


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _print_outcome(oc: Outcome) -> None:
    if oc.ok:
        files = ", ".join(_rel(p) for p in oc.outputs)
        print(f"[ok]   fig_{oc.name} ({oc.seconds:.1f} s): {files}")
        if oc.missing_captions:
            print(f"       warning: no caption file for {', '.join(oc.missing_captions)}")
    else:
        print(f"[FAIL] fig_{oc.name} ({oc.seconds:.1f} s): {oc.error}")


def compile_tex(tex: Path | str, out_dir: Path | str, *, png: bool = True, quiet: bool = True) -> list[Path]:
    """Compile a TikZ/LaTeX source with ``scripts/paper/tex.sh`` into ``out_dir``.

    Returns ``[<name>.pdf]`` plus ``<name>.png`` (300-dpi preview) when
    ``png``. Raises ``RuntimeError`` with the engine's output on failure.
    """
    cmd = ["bash", str(TEX_SH), "--outdir", str(out_dir)]
    if png:
        cmd.append("--png")
    if quiet:
        cmd.append("--quiet")
    cmd.append(str(tex))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tex.sh failed on {tex} (status {proc.returncode}):\n{proc.stderr}{proc.stdout}")
    return [Path(line) for line in proc.stdout.splitlines() if line.strip().endswith((".pdf", ".png"))]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", help="build one figure (name, fig_<name> or file; repeatable)")
    ap.add_argument("--out-dir", type=Path, default=None, help="output directory (default paper/figures/)")
    ap.add_argument("--figs-dir", type=Path, default=FIGS_DIR, help=argparse.SUPPRESS)
    ap.add_argument("--list", action="store_true", help="list the generators and exit")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failing generator")
    ap.add_argument("--strict", action="store_true", help="a figure without a caption file is a failure")
    args = ap.parse_args(argv)

    available = discover(args.figs_dir)
    if args.list:
        for name, path in available.items():
            print(f"{name}\t{_rel(path)}")
        print(f"{len(available)} generator(s)", file=sys.stderr)
        return 0
    try:
        chosen = select(available, args.only)
    except ValueError as exc:
        print(f"make_figures: {exc}", file=sys.stderr)
        return 2
    if not chosen:
        print(f"make_figures: no fig_*.py generators in {_rel(args.figs_dir)}")
        return 0
    outcomes = run(list(chosen), args.out_dir, figs_dir=args.figs_dir, fail_fast=args.fail_fast,
                   strict=args.strict)
    failed = [o for o in outcomes if not o.ok]
    n_files = sum(len(o.outputs) for o in outcomes)
    print(f"\n{len(outcomes) - len(failed)}/{len(outcomes)} figure generator(s) succeeded, {n_files} file(s) written"
          + (f"; FAILED: {', '.join('fig_' + o.name for o in failed)}" if failed else ""))
    return 1 if failed else 0


__all__ = ["FIGS_DIR", "FIG_DIR", "MAIN_FIGURES", "Outcome", "SUPPLEMENT_FIGURES", "compile_tex", "discover", "load", "main", "normalise_name", "run",
           "select"]


if __name__ == "__main__":
    raise SystemExit(main())
