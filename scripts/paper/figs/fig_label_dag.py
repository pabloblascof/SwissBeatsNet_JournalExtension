"""Figure ``label_dag``: the paths by which the recorded Chagas label depends on the ECG other than through
infection, in the three training corpora (a causal-diagram summary of the S9.biases findings).

The diagram is TikZ (``scripts/paper/diagrams/label_dag.tex``) on the shared diagram style
(``sbn_diagram_style.tex``: 15 cm wide, 8-10 pt TeX Gyre Heros, figstyle's palette). :func:`build` compiles a
temporary copy beside the generated colour file with
:func:`scripts.paper.figs.fig_diagrams.compile_diagram`, which also refuses a PDF that breaks an IOP figure rule.
It carries no numbers; the caption names, for every open path, the registry rows that evidence it.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from scripts.paper import figstyle as fs
from scripts.paper.figs import fig_diagrams as FD

NAME = "label_dag"
TEX = Path(__file__).resolve().parents[1] / "diagrams" / f"{NAME}.tex"


def build(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sbn_label_dag_") as tmp:
        build_dir = Path(tmp)
        shutil.copy2(FD.SRC_DIR / FD.STYLE, build_dir / FD.STYLE)
        shutil.copy2(TEX, build_dir / TEX.name)
        FD.write_generated(build_dir)  # palette; no numbers
        paths = FD.compile_diagram(build_dir / TEX.name, out_dir)
    caption = (
        "Paths by which the recorded Chagas label of the training corpora depends on the ECG other than "
        "through infection. Black solid: the mechanism of interest (infection causes cardiac involvement, which the "
        "ECG records) and the two ways the label measures infection (self-report through diagnosis awareness "
        "in CODE-15%, serology in SaMi-Trop; PTB-XL is negative by assumption). Grey: other causes. Red dashed: open shortcut "
        "paths, numbered as follows. (i) Corpus: SaMi-Trop is all positive and PTB-XL all negative, and the corpus fixes sampling "
        "rate and record format, so acquisition reveals the label (02_DATA section 10.1). (ii) Unobserved "
        "causes of the record format (site, period, device or software): inside CODE-15% the short record "
        "format is several times as often positive at every age, and within the same patients a short-format "
        "exam carries the positive self-report far more often than a long-format one; the mechanism is not "
        "observable in the released data. (iii) Ascertainment: an abnormal ECG makes testing and diagnosis, "
        "hence a positive self-report, more likely, and SaMi-Trop enrolled patients on an abnormal ECG; both "
        "make the label depend on cardiac involvement beyond infection (spectrum bias). (iv) Follow-up "
        "intensity: sicker patients are recorded more often, and under any-positive every exam of a patient "
        "with one positive report is positive. Age is a common cause of infection (birth cohort) and of the "
        "ECG; corpora also differ in age and sex (not drawn). A model trained on these labels is rewarded "
        "for every red path; none of them exists in the same form in a serology-tested screening cohort.")
    paths.append(fs.write_caption(NAME, caption, sources=[
        "scripts/paper/diagrams/label_dag.tex (no numbers in the figure)",
        "(i) S9.biases:prev_source_<source> / share, prev_fs_<rate>hz / share; acquisition parameters are label-informative (02_DATA section 10.1)",
        "(ii) S9.biases:prev_code15_dur_short|long / share, prev_code15_decade_<d>_dur_<d> / share, "
        "scorer_short_format_code15_all / auroc, selfreport_rate_everpos_both_formats_dur_short|long / share; D-035",
        "(iii) S9.biases:comp_RBBB_code15_pos|neg / share, prev_code15_rbbb_all / share, "
        "pheno_<feature>_<category> / share; Cardoso et al. 2016/2018 SaMi-Trop protocol (enrolment on an "
        "abnormal ECG; R7 section 3.6, 08 L-B4)",
        "(iv) S9.biases:prev_patients_code15_exams_<class> / share, selfreport_rate_code15_exams_<class> / share",
        "age: S9.biases:age_mean_code15_pos|neg / mean, scorer_age_code15_all / auroc",
    ], out_dir=out_dir))
    return paths
