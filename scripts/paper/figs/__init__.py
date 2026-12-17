"""Figure generators of the journal paper: one module ``fig_<name>.py`` per figure.

Contract (``scripts/paper/make_figures.py`` discovers and runs them):

* The module exposes ``build(out_dir: Path) -> list[Path]`` and returns every
  file it wrote (``<name>.pdf``, ``<name>.png``, ``<name>.caption.md``).
* It draws with :mod:`scripts.paper.figstyle` (``new_figure``, fixed model and
  cohort styles, ``panel_label``, ``savefig``) and writes its caption with
  ``figstyle.write_caption``, naming the source of every number: registry
  ``eval_set``/``metric`` rows, DECISIONS ids, committed results files, the
  analysis script and its output file, or cited papers.
* Numbers that will be read off the figure come from the registry
  (``scripts.experiments.register_analysis.lookup`` / ``read_rows``, or
  ``src.eval.registry.read``), never typed into the module (project rule 1).
  A statistic that is not registered is not drawn.
* Heavy inputs (the 250 Hz signal cache, features) are read, never written;
  large intermediate outputs go to
  ``data/derived/swissbeatsnet_250hz/analysis/``.
* A diagram drawn in TikZ keeps its source under ``scripts/paper/diagrams/`` and
  is compiled by ``make_figures.compile_tex`` (``scripts/paper/tex.sh``).
* Building a figure is deterministic and side-effect free apart from its outputs.

Helper modules in this package start with an underscore and are not run.
"""
