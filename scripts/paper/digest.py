"""Render the registry as a digest a language model can draft prose from.

``docs/journal/RESULTS_DIGEST.md`` is the only view of ``results/registry.jsonl``
the manuscript writer sees. The writer never sees the code, so the file has to
carry three things on its own: every number (mean over seeds, CI envelope,
seed count, positives), the rule that decides whether a number may be cited,
and a plain-language statement of what each comparison means. It is
regenerated, never edited (ARCHITECTURE.md, "Digest for the manuscript").

Why the digest exists at all: project rule 1 says no number enters
``paper/`` unless it is in the registry, and rule 5 says nothing reaches the
paper without >=3 seeds and bootstrap CIs. Tables enforce that mechanically
through :func:`src.eval.registry.paper_ready`. Prose cannot be enforced
mechanically, so the digest applies the *same* function and labels every
group ``CITABLE`` or ``NOT CITABLE`` with the reason. Every figure in this
file is copied from a registry row; nothing here is estimated or derived
beyond a mean and a min/max over rows.

Filing (ARCHITECTURE.md, "Notes convention"). The registry schema has no
``task`` field; every producer writes ``task=<Sx.y> policy=<label policy>``
into ``notes`` and the digest files a group **by its task tag first**. Only a
group whose rows carry no tag at all falls back to the name heuristics
(``eval_set`` prefix, ``model`` / ``objective`` names). A tagged group is
therefore listed once, under the task that produced it: the anchor run's
``P2_*`` rows sit under "Anchor re-baseline", not under "Phenotype", and each
proxy family says where its rows went. The one exception is Sensitivity,
which is a relation between groups: a group joins it when its notes carry a
sweep-axis token, or when the registry holds the same (model, objective,
beta, eval_set, metric) under two or more distinct *recorded* policies. It is
never inferred from a policy differing from some assumed default -- the
digest has no default policy; a row without the token prints
``policy=unknown``.

A digest group is one registry key (model, objective, beta, split,
eval_set, metric) under one task tag and one recorded policy. The registry's
own :func:`paper_ready` keys without task or policy, so two runs that share
the key -- ``src/run.py`` writes ``split=outer_fold_<k>`` for the S6.2
policy-sensitivity configs exactly as for the S0.1 anchor -- are one group to
the tables' gate and two groups here; such a group says so in its status.

Names this module understands, as the producers write them:

* ``src/run.py`` -- ``model``/``objective``/``beta`` from the YAML; the S4.1
  head fits use ``model=<pretrain run_id>`` (``<name>_<mode>_b<beta>_f<k>_s<s>``)
  with ``objective`` one of :data:`STUDY_OBJECTIVES` or ``none_joint``.
* ``src/baselines/run_baseline.py`` -- ``model=baseline_<name>``
  (:data:`BASELINE_MODELS`), objective ``supervised`` or ``none``, beta null.
* ``src/compass/representation.py`` -- ``eval_set=S23_<probe>_<variant>``
  with metrics :data:`REPRESENTATION_METRICS`.
* ``src/compass/replication.py`` -- ``eval_set=REP_r<r>[_prev<p>pct]`` and
  ``REP_r<r>_P2_{gap,near_normal,abnormal}``, task S0.6.
* ``src/compass/p1_runner.py`` / ``battery.run_p1`` -- ``P1_<corruption>_s<tier>``
  (``tpr_at_5``, ``auroc``, ``delta_tpr_at_5``) and ``P1_worst`` (``tpr_at_5``).

Usage::

    python -m scripts.paper.digest
    python -m scripts.paper.digest --registry results/registry.jsonl \\
        --out docs/journal/RESULTS_DIGEST.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval.registry import REGISTRY_PATH, git_sha, paper_ready, read  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DIGEST_PATH = REPO_ROOT / "docs" / "journal" / "RESULTS_DIGEST.md"

#: The registry key, in the order :func:`paper_ready` uses it.
GROUP_KEY = ("model", "objective", "beta", "split", "eval_set", "metric")
#: A digest group: the registry key under one task tag and one recorded policy.
DIGEST_KEY = GROUP_KEY + ("task", "policy")

#: What a row prints when its ``notes`` name no ``policy=`` token. The digest
#: cannot know the policy of a row that did not record it, and the S0.2
#: decision is still open, so it says so instead of asserting a default.
UNRECORDED_POLICY = "unknown"
#: What a row prints when its ``notes`` carry no task tag.
UNTAGGED = "untagged"

#: The anchor as ``configs/anchor_rebaseline.yaml`` registers it:
#: (model, objective, beta). ``ANCHOR_RUN_ID`` is its run_id pattern
#: (``anchor_rebaseline_f<k>_s<seed>``); the S6.2 sensitivity runs are
#: ``anchor_rebaseline_policy_<policy>_f<k>_s<seed>`` and do not match.
ANCHOR_CONFIG: tuple[str, str, float] = ("anchor_good_disco", "mse_align", 1.0)
ANCHOR_TASK = "S0.1"
ANCHOR_RUN_ID = re.compile(r"^anchor_rebaseline_f\d+_s\d+$")

#: Stage 3 baselines by registry ``model`` (``baseline_<name>`` in
#: ``configs/baselines/<name>.yaml``), in table order, with the label the
#: baselines table prints and the task that produces the row.
BASELINE_MODELS: dict[str, str] = {
    "baseline_random": "Random ranking",
    "baseline_demographics": "Age + sex logistic regression",
    "baseline_demographics_plus_labels": "+ conduction labels",
    "baseline_classical_gbm": "Classical features + GBM",
    "baseline_resnet1d": "Supervised 1D ResNet",
    # D-041: reported as run (their schedule, < 100k records per run).
    "baseline_jidling_ref": "Jidling et al. reference code, as run",
}
BASELINE_TASKS: dict[str, str] = {
    "baseline_random": "S3.1",
    "baseline_demographics": "S3.2",
    "baseline_demographics_plus_labels": "S3.2",
    "baseline_classical_gbm": "S3.3",
    "baseline_resnet1d": "S3.4",
    "baseline_jidling_ref": "S3.10",
}
#: S3.5 off-the-shelf foundation-model comparators. Their configs sit in
#: ``configs/baselines/`` but they run the anchor head recipe through
#: ``src.run``, so their registry ``model`` is the config stem, not
#: ``baseline_<name>``. The keys are the build-time model names (after
#: :func:`disambiguate`); the labels are shared by ``build.py`` (with a
#: ``[S3.5]`` suffix) and ``handoff_tables.py`` (with an ``S3.5`` prefix).
FOUNDATION_MODELS: dict[str, str] = {
    "stmem_offshelf": "ST-MEM off-the-shelf, native preprocessing",
    "stmem_offshelf_anchorband": "ST-MEM off-the-shelf, our input band",
    "stmem_offshelf_sep": "ST-MEM off-the-shelf, SEP token (fold 0, exploratory)",
}
FOUNDATION_TASK = "S3.5"
#: Foundation comparators run on every reporting fold (the baselines table
#: lists these; the SEP variant is fold 0 only and appears in the battery).
FOUNDATION_TABLE_MODELS = ("stmem_offshelf", "stmem_offshelf_anchorband")
BASELINE_PREFIX = "baseline_"

#: Human labels for run families of the downstream and wave-0 programmes
#: (from configs/improve/*.yaml, configs/finetune/*.yaml, configs/s4x/*.yaml,
#: S4X_DESIGN.md wave 0), keyed by run family (run_id minus ``_f<k>_s<s>``).
#: Shared by ``handoff_tables.py`` (family labels) and ``build.py`` (the
#: battery row of a configuration whose registry ``model`` is the family name,
#: e.g. the fine-tuned encoder ``ft_k4_lr1e-5``).
FAMILY_LABELS = {
    "improve_head_nl_both_pw": "S5.1 head: non-linear, CLS+mean features, weighted BCE, 15 ep",
    "improve_head_l1w_cls_pw": "S5.1 head: learned L1 lead weights, CLS, weighted BCE, 15 ep",
    "improve_head_contrast_both_nnpu": "S5.1 head: lead-contrast inputs, CLS+mean, nnPU, 5 ep",
    "improve_head_cb_demo_sam0p05": "S5.2 head: contrast_both_nnpu + demographics + SAM rho 0.05",
    "improve_head_cb_demo_sam0p1": "S5.2 head: contrast_both_nnpu + demographics + SAM rho 0.1",
    "ft_k4_lr1e-5": "S5.1 fine-tune top 4 encoder blocks, lr 1e-5",
    "tta_anchor_rebaseline": "S5.5 test-time cropping (head, tail, centre) on the anchor",
    "tta_improve_head_contrast_both_nnpu": "S5.5 test-time cropping on contrast_both_nnpu",
    "anchor_demo": "Wave 0 anchor + demographics (reference for the demographic arms)",
    "anchor_len7": "Wave 0 L7: length-normalised inputs (7.34 s windows)",
    "anchor_len7_demo": "Wave 0 L7 + demographics",
    "anchor_n60": "Wave 0 N60: 60 Hz notch",
    "anchor_n60_demo": "Wave 0 N60 + demographics",
    "cci": "Wave 0 CCI: class-conditional nuisance invariance head",
    "cci_demo": "Wave 0 CCI + demographics",
    "cci_len7": "Wave 0 CCI on L7 inputs (length-normalised 7.34 s windows)",
    "cci_len7_demo": "Wave 0 CCI on L7 inputs + demographics",
    "s4x_mgc_llr": "S4X MGC alone (likelihood ratio)",
    "s4x_mgc_gauss": "S4X MGC Gaussian score",
    "s4x_mgc_gausscode": "S4X MGC Gaussian on codes",
    "s4x_mgc_fused": "S4X MGC fused with the anchor",
    "s4x_mgc_gaussfused": "S4X MGC Gaussian fused with the anchor",
}

#: Run families whose producer registered them under ANOTHER family's
#: registry key, as (run_id pattern, build-time model name). ``src.run``
#: writes the YAML's ``model`` field, and ``configs/baselines/stmem_offshelf_sep.yaml``
#: says ``model: stmem_offshelf`` -- the native variant's key -- so on fold 0
#: the SEP-token runs and the native runs are one registry group (same
#: model, objective, beta, split, eval_set, metric and seeds 0-2). The
#: registry is append-only and is never edited; instead :func:`disambiguate`
#: gives the rows of such a family their own model name in memory, before
#: any grouping, so the SEP variant can never pool into the native cell.
#: ``handoff_tables.py`` selects by run_id pattern and needs no rewrite.
RUN_ID_MODELS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^stmem_offshelf_sep_f\d+_s\d+$"), "stmem_offshelf_sep"),
)

#: The seven S4.1 objectives (ARCHITECTURE.md; ``src.objectives.losses.OBJECTIVES``).
STUDY_OBJECTIVES = frozenset(
    {
        "none",
        "mse_align",
        "cosine_align",
        "contrastive_align",
        "barlow_leads",
        "projector_align",
        "cross_lead_predictive",
    }
)
#: The joint-encoder, no-alignment control arm for ``cross_lead_predictive``
#: (``configs/objectives/none_joint.yaml``). Its head-fit config, as
#: ``scripts/jobs/make_jobs.py`` derives it, registers ``objective=none_joint``;
#: a hand-run head fit using the pretraining YAML's own field would register
#: ``objective=none`` with a ``*_joint_*`` pretrain run_id as model. Both spell
#: the same arm and :func:`study_objective` maps both to this name.
NONE_JOINT = "none_joint"
STUDY_TASK = "S4.1"
#: Row order of the objective table.
OBJECTIVE_ORDER = ("none", NONE_JOINT, "mse_align", "cosine_align", "contrastive_align", "barlow_leads",
                   "projector_align", "cross_lead_predictive")

#: Objectives of the S4.2 alignment-against-synthesised-variation study
#: (``src.objectives.adversary.ADV_OBJECTIVES``).
SYNTH_OBJECTIVES = frozenset({"adv_synth", "adv_cohort", "adv_acquisition"})
SYNTH_TASK = "S4.2"

SENSITIVITY_TASK = "S6.2"

#: The own-encoder programme (D-048, D-050; ``docs/journal/S4_OWN_ENCODER.md``):
#: ViT-B encoders pretrained from RANDOM initialisation on a documented corpus
#: (arm C: a fold's training pool; arm M: MIMIC-IV-ECG). Their head fits and
#: S1.8 / S2.3 rows register ``model=<pretrain run_id>`` with the pretraining
#: YAML's objective (``none`` or ``mse_align``) -- the same objective names as
#: the S4.1 continued-pretraining arms, which start from ``good_disco``. Only
#: the head-fit rows carry ``task=S4.OWN``; the S1.8 back-fill and S2.3 rows
#: carry their own producers' tags, so the provenance is read from the
#: encoder's run_id (``own_<arm>_<objective>_<mode>_b<beta>_<f<k>|ext>_s<seed>``,
#: e.g. ``own_cpilot_mse_per_lead_b1_f0_s0``, ``own_m_none_per_lead_b0_ext_s0``;
#: ``configs/own_encoder/*.yaml``), never from a row's task tag.
OWN_ENCODER_TASK = "S4.OWN"
OWN_ENCODER_MODEL = re.compile(r"^own_(?P<arm>[a-z0-9]+)_")
#: Row labels of the own-encoder arms (``name: own_<arm>_<objective>``).
#: An arm not listed here is labelled by its run_id token.
OWN_ENCODER_ARMS = {
    "cpilot": "in-domain-only pilot (fold-0 training pool)",
    "m": "arm M (MIMIC-IV-ECG)",
    "mc": "M to C pilot (arm M continued on fold 0's training pool)",
}
#: S4C variants (D-084, D-087) whose run_id shares an own-encoder arm token with another recipe: keyed by the
#: model stem (the model minus ``own_`` and its ``_f<k>[_s<seed>]`` / ``_ext_s<seed>`` suffix,
#: :func:`own_variant`), so each recipe is its own row and never pools into a namesake (``own_cmens_f<k>`` is
#: X1, ``own_cmens_e1_f<k>`` the wave-A combination). Score-level rows fit nothing, so the label says so.
OWN_VARIANT_LABELS = {
    "cm_joint_per_lead_b1": "E2: joint MIMIC-IV-ECG + training-pool pretraining",
    "mc_replay25_per_lead_b1": "E1r: E1 continuation with 25% MIMIC-IV-ECG replay",
    "cmens": "X1: arm C + arm M logit mean (score level)",
    "cmens_e1": "E1 + arm M logit mean (score level)",
    "e3_cmens_e1": "E1 + two-seed arm M logit mean (score level)",
    "ens_all": "X2: z-mean of four encoders (score level)",
}
_OWN_SUFFIX = re.compile(r"_(?:f\d+(?:to\d+)?|ext)(?:_s\d+)?$")


def own_variant(model: str) -> str | None:
    """The S4C variant stem of an own-encoder model when it is one of :data:`OWN_VARIANT_LABELS`, else ``None``."""
    m = str(model)
    if not m.startswith("own_"):
        return None
    stem = _OWN_SUFFIX.sub("", m[len("own_"):])
    return stem if stem in OWN_VARIANT_LABELS else None

#: D-067: the journal's main model is the provenance-clean **arm C** recipe
#: (D-048 / D-064 / D-066): one ViT-B per-lead MM-MAE per reporting fold,
#: random initialisation, MSE alignment (beta = 1), 300 epochs, pretrained on
#: that fold's training pool only (fold 0 keeps the D-050 pilot encoder).
#: Each encoder registers ``model=own_cpilot_mse_per_lead_b1_f<k>_s<seed>``
#: and reports only on its own fold, so the configuration pools these keys
#: over the five reporting folds. ``good_disco`` (the CinC entry 2813) stays
#: beside it as the reference (:data:`ANCHOR_CONFIG`).
JOURNAL_MODEL = re.compile(r"^own_cpilot_mse_per_lead_b1_f\d+_s\d+$")
JOURNAL_OBJECTIVE: tuple[str, float] = ("mse_align", 1.0)
#: Plain-text names (figure legends, markdown); the TeX labels live in build.py.
#: ``JOURNAL_NAME`` is the D-067 wording kept for the handoff generator; the paper's
#: tables (D-092) label arm C as the in-domain comparison (:data:`ARM_C_NAME`).
JOURNAL_NAME = "Arm C (provenance-clean, journal model)"
ARM_C_NAME = "SwissBeatsNet (in-domain only)"  # names of the 2026-12-26 revision

#: D-092: the registered single model ``model_v2c`` is **E1 alone** -- the MIMIC-IV-ECG-only MSE encoder
#: continued on each fold's training pool (fold 0: the D-064 pilot encoder), read by the anchor's per-lead
#: heads. Each fold encoder registers ``model=own_mc_mse_per_lead_b1_f<k>_s0`` (head runs
#: ``own_outer_own_mc_mse_per_lead_b1_f<k>_s0_f<k>_s<h>``; ``handoff_tables.E1_FINAL``). The epoch-30
#: (``own_mc_mse_e30_*``) and replay (``own_mc_replay25_*``) variants never match.
REGISTERED_MODEL = re.compile(r"^own_mc_mse_per_lead_b1_f\d+_s0$")
REGISTERED_OBJECTIVE: tuple[str, float] = ("mse_align", 1.0)
REGISTERED_NAME = "SwissBeatsNet"
ANCHOR_NAME = "SwissBeatsNet (original)"

#: S2.3 scalar rows: ``eval_set = S23_<probe>_<variant>`` with these metrics
#: (``src/compass/representation.py``; ``auroc`` is the RBBB-decodability and
#: content probes' metric, so a metric name alone never identifies an S2.3
#: row). ``share`` and ``ratio`` are the D-034 lead-specific share and
#: anisotropy.
REPRESENTATION_PREFIX = "S23_"
REPRESENTATION_METRICS = frozenset({"cosine", "accuracy", "auroc", "rank", "share", "ratio"})
#: S0.6 replication-control rows (``src/compass/replication.py``).
REPLICATION_PREFIX = "REP_r"

_TASK_TAG = re.compile(r"(?:\[|task=)(S\d+\.\d+[a-z]?)\]?")
#: ``key=value`` with the value stopped at whitespace, separators and
#: brackets, so ``mask_ratio=0.9)`` yields ``0.9`` and not ``0.9)``.
_KV_TOKEN = re.compile(r"(\w+)=([^\s,;()\[\]]+)")
#: Trailing punctuation a value may still pick up at the end of a sentence.
_KV_TRAIL = ".:!?"

#: ``notes`` keys that mark an S6.2 sweep axis.
SWEEP_AXES = ("mask_ratio", "aug", "loss_w")

#: Group key minus the split: the identity a policy sweep varies over.
SWEEP_IDENTITY = ("model", "objective", "beta", "eval_set", "metric")


# --------------------------------------------------------------------------
# Notes and names
# --------------------------------------------------------------------------


def parse_notes(notes: str | None) -> dict[str, str]:
    """``key=value`` tokens in ``notes``, plus ``task`` from a ``[Sx.y]`` tag.

    Values stop at whitespace, separators and brackets and lose trailing
    sentence punctuation, so a note written as prose still parses.
    """
    out: dict[str, str] = {}
    if not notes:
        return out
    for k, v in _KV_TOKEN.findall(notes):
        v = v.rstrip(_KV_TRAIL)
        if v:
            out.setdefault(k, v)
    tag = _TASK_TAG.search(notes)
    if tag:
        out["task"] = tag.group(1)
    return out


def row_task(row: dict) -> str | None:
    """The task tag of one row, or ``None`` when its notes carry none."""
    return parse_notes(row.get("notes")).get("task")


def row_policy(row: dict) -> str | None:
    """The recorded label policy of one row, or ``None`` when absent."""
    return parse_notes(row.get("notes")).get("policy")


def tag_matches(tag: str, task: str) -> bool:
    """``S4.1`` matches ``S4.1`` and its lettered sub-tasks ``S4.1b``, never ``S4.10``."""
    return tag == task or (tag.startswith(task) and tag[len(task):].isalpha())


def study_objective(model: str, objective: str) -> str | None:
    """The S4.1 arm a (model, objective) pair belongs to, or ``None``.

    ``none_joint`` is recognised by either spelling (see :data:`NONE_JOINT`);
    the other arms by objective name alone.
    """
    if objective == NONE_JOINT:
        return NONE_JOINT
    if objective == "none" and "joint" in str(model).split("_"):
        return NONE_JOINT
    return objective if objective in STUDY_OBJECTIVES else None


def own_encoder_arm(model: str) -> str | None:
    """The own-encoder arm (``cpilot``, ``m``, ...) of an encoder pretrained
    from random initialisation (D-048 / D-050), read from its run_id; ``None``
    for every other model, including the S4.1 ``good_disco`` continuations."""
    m = OWN_ENCODER_MODEL.match(str(model))
    return m["arm"] if m else None


def is_baseline_model(model: str) -> bool:
    return model in BASELINE_MODELS or str(model).startswith(BASELINE_PREFIX)


def disambiguate(rows: Iterable[dict]) -> list[dict]:
    """Rows with :data:`RUN_ID_MODELS` families moved to their own model name.

    Returns new dicts for the rewritten rows (the originals, and the
    registry file, are untouched); a rewritten row keeps its registered
    model under ``registry_model`` so every output can say so.
    """
    out = []
    for r in rows:
        for rx, model in RUN_ID_MODELS:
            if r["model"] != model and rx.match(str(r["run_id"])):
                r = {**r, "model": model, "registry_model": r["model"]}
                break
        out.append(r)
    return out


def is_anchor_config(model: str, objective: str, beta: float | None) -> bool:
    return (model, objective, beta) == ANCHOR_CONFIG


def is_registered_config(model: str, objective: str, beta: float | None) -> bool:
    """One fold's encoder of the registered model (E1 alone, ``model_v2c``, D-092), by its registry key."""
    return REGISTERED_MODEL.match(str(model)) is not None and (objective, beta) == REGISTERED_OBJECTIVE


def is_journal_config(model: str, objective: str, beta: float | None) -> bool:
    """One fold's encoder of the journal model (arm C, D-067), by its registry key."""
    return JOURNAL_MODEL.match(str(model)) is not None and (objective, beta) == JOURNAL_OBJECTIVE


# --------------------------------------------------------------------------
# Family definitions
# --------------------------------------------------------------------------


#: A heuristic sees one summarised group record (:func:`summarise`) and is
#: consulted only when the group carries no task tag.
Heuristic = Callable[[dict], bool]


class Family:
    """One section of the digest.

    ``tasks`` are the PLAN.md task IDs whose tag files a group here;
    ``heuristic`` is the name-based fallback for untagged groups; ``hints``
    is the prose block that tells the writer what the numbers compare. The
    hints must never contain a number.
    """

    def __init__(self, key: str, title: str, tasks: tuple[str, ...], heuristic: Heuristic | None,
                 hints: str) -> None:
        self.key = key
        self.title = title
        self.tasks = tasks
        self.heuristic = heuristic
        self.hints = " ".join(textwrap.dedent(hints).split())

    def by_tag(self, tag: str) -> bool:
        return any(tag_matches(tag, task) for task in self.tasks)

    def by_name(self, rec: dict) -> bool:
        return self.heuristic is not None and self.heuristic(rec)


def _eval_prefix(*prefixes: str) -> Heuristic:
    return lambda rec: str(rec["eval_set"]).startswith(prefixes)


def _anchor(rec: dict) -> bool:
    if is_anchor_config(rec["model"], rec["objective"], rec["beta"]):
        return True
    return any(ANCHOR_RUN_ID.match(rid) for rid in rec["run_ids"])


def _baseline(rec: dict) -> bool:
    return is_baseline_model(rec["model"])


def _objective_study(rec: dict) -> bool:
    """A configured S4.1 arm from any encoder: the downstream ``model`` is the
    pretraining run_id, so it is not a fixed name. The anchor's own
    (mse_align, beta 1) checkpoint is not a sweep arm."""
    if _baseline(rec) or rec["objective"] in SYNTH_OBJECTIVES or _anchor(rec):
        return False
    return study_objective(rec["model"], rec["objective"]) is not None and rec["beta"] is not None


def _synth(rec: dict) -> bool:
    return rec["objective"] in SYNTH_OBJECTIVES


FAMILIES: list[Family] = [
    Family(
        "anchor",
        "Anchor re-baseline",
        (ANCHOR_TASK,),
        _anchor,
        """
        The anchor is the CinC submission (ViT-Base, patch 50, MSE alignment,
        frozen encoder, 12 per-lead MLP heads) retrained under the journal
        protocol: patient-disjoint nested CV, 2% prevalence, the official
        metric module. Every row of an `anchor_rebaseline_f<k>_s<s>` run is
        filed here by its `task=S0.1` tag, including its battery rows
        (`P2_*`, `P2n_*`, `P3_*`, `P4_*`, `P5_*`, `cohort_*`); the proxy
        families below describe what those eval sets mean. Its
        `outer_fold_all` rows are the reference every other family is
        compared against. HANDOFF.md section 2 and DECISIONS.md D-009
        explain why the conference-paper validation number is not a target:
        no entry point ever measured it on a patient-disjoint split. Compare
        the anchor's per-cohort `cohort_*` rows to the published leaderboard
        scores only qualitatively; the evaluation cohorts were never
        released.
        """,
    ),
    Family(
        "replication",
        "Replication control (negatives replicated)",
        ("S0.6",),
        _eval_prefix(REPLICATION_PREFIX),
        """
        The anchor's own reporting fold rescored under the Challenge
        replication recipe: `REP_r<r>` copies every negative of the fold `r`
        times with positives untouched (`REP_r1` is the fold itself);
        `REP_r<r>_prev2pct` is the Challenge construction at 2% prevalence.
        AUROC is invariant to replication; TPR@5% is not, because the top-5%
        capacity set grows with the negatives. `REP_r<r>_P2_gap`
        (`delta_tpr_at_5`, abnormal minus near-normal with positives
        equalised per arm), `REP_r<r>_P2_near_normal` and
        `REP_r<r>_P2_abnormal` repeat the six-label P2 partition under
        replication: if the gap holds as `r` grows, ELSA-Brasil's difficulty
        is not an artefact of replication alone. No REDS-II or ELSA data are
        held; a published score enters this family only when passed
        explicitly on the command line, never as a default.
        """,
    ),
    Family(
        "phenotype",
        "Phenotype-stratified detection (P2)",
        ("S2.1", "S1.3"),
        _eval_prefix("P2_", "P2n_"),
        """
        Positives are split by whether the CODE-15% auxiliary labels flag any
        of the six conduction abnormalities. `P2_near_normal` is detection
        among positives with none (the asymptomatic-like stratum),
        `P2_abnormal` among positives with at least one (the
        cardiomyopathy-like stratum). `P2_gap` is abnormal minus near-normal,
        bootstrapped as a paired difference under metric `delta_tpr_at_5`.
        `P2_gap > 0` with a CI that excludes 0 means abnormal positives are
        detected more readily than near-normal ones -- the paper's central
        claim that the model detects established cardiac damage rather than
        infection. `P2n_*` repeats the stratification with the `normal_ecg`
        flag instead of the six labels; if the two definitions disagree in
        sign, say so rather than choosing one. Both stratifications rest on
        automatically derived phenotype labels layered on self-reported
        Chagas status (PLAN.md S1.3); state that provenance whenever the gap
        is cited. A run's P2 rows are filed under the run's own task tag;
        see the cross-reference line above this table.
        """,
    ),
    Family(
        "shortcut",
        "Shortcut probes (P4)",
        ("S2.2", "S1.5"),
        _eval_prefix("P4_"),
        """
        Linear probes on frozen features predicting `source` (cohort),
        sampling rate and duration; the metric is balanced accuracy and it is
        the one number in the battery that should go DOWN. Chance for a
        balanced probe is 1/k for k classes; a probe far above chance means
        the representation encodes acquisition provenance, which in this data
        is confounded with the label (project constraint 3). Read the
        source probe after rate harmonisation, not before (PLAN.md S1.5). A
        lower probe accuracy is only a gain if P3 detection holds
        (S4.2, two-sided validation); on its own it can mean the features
        were degraded.
        """,
    ),
    Family(
        "representation",
        "Representation structure (S23 probes)",
        ("S2.3",),
        _eval_prefix(REPRESENTATION_PREFIX),
        """
        Scalar probes of the per-lead embedding geometry, registered as
        `S23_<probe>_<variant>` where the variant names the feature kind
        (`_mean` / `_cls`) and, for RBBB, the lead view (`v1_` / `leadmean_`).
        `S23_interlead_cosine_mean` / `_cls` (metric `cosine`) is the
        UNCENTRED inter-lead cosine (D-034): every embedding carries a large
        shared offset, so this row measures the offset, not the lead
        geometry. Do not read a high value as collapsed lead structure and do
        not cite it as evidence that alignment pulled leads together. The
        lead-geometry rows are the centred ones, all centred on the
        training-pool mean: `S23_interlead_cosine_centred_*` (metric
        `cosine`; higher means the leads of a record point the same way
        relative to the population), `S23_lead_specific_share_*` (metric
        `share`; the share of centred variance lying between the leads of one
        record; lower means a more lead-invariant code) and
        `S23_anisotropy_*` (metric `ratio`; squared norm of the shared offset
        over the centred variance; says how misleading the uncentred cosine
        is). `S23_effective_rank_*` (metric `rank`) has always been centred.
        `S23_content_probe_*` (metric `auroc`; `_near_normal_` / `_abnormal_`
        strata use the P2 six-label partition, positives of the stratum
        against all negatives) is a standardised per-lead linear probe of the
        Chagas label: it measures what the representation linearly contains,
        independent of its geometry, so an arm that moves the head-based P2
        rows while leaving the content probe flat changed geometry, not
        information. `S23_lead_identity_probe_*` (metric `accuracy`,
        balanced; lower means leads are less distinguishable) and
        `S23_rbbb_decodability_*` (metric `auroc`; whether the
        V1-versus-lateral contrast survives) are unchanged. These are the
        "before" for the objective study; S4.1 reads the same probes per
        objective x beta. The S4.1 / S4.2 encoders were probed once each
        (one probe seed per pretrained encoder), so every per-encoder group
        below is NOT CITABLE on its own; `paper/tables/representation.tex`
        pools each arm over its pretrained encoders and applies the seed
        rule at the arm level (distinct encoder x probe-seed replicates),
        centred rows only. The anchor shares one encoder across all 12 leads
        with cross-lead attention inert (HANDOFF.md section 2), so any lead
        structure measured here lives in the per-lead outputs, not inside the
        encoder.
        """,
    ),
    Family(
        "fragility",
        "Acquisition fragility (P1)",
        ("S2.4", "S1.2"),
        _eval_prefix("P1_"),
        """
        `P1_<corruption>_s<tier>` rows hold TPR@5% (and AUROC) on corrupted
        copies of the held-out records, and a separate `delta_tpr_at_5` row
        per cell = TPR(clean) - TPR(corrupted), paired bootstrap; a positive
        delta is a loss under corruption. Tiers increase in severity.
        `P1_worst` is NOT a delta: it is the lowest corrupted TPR@5% over all
        (corruption, tier) cells, registered under metric `tpr_at_5` with
        that cell's own CI (the cell is named in the row's notes), and it is
        the selection criterion (project rule 6). Describe the battery's
        P1 column as an absolute TPR@5% under the worst corruption, not as a
        loss; the loss lives in the per-cell `delta_tpr_at_5` rows. A large
        delta on resampling or powerline corruptions quantifies how much of
        the clean-data performance leans on acquisition artefacts. Rows
        whose notes carry `n_variants=<m>/21` were registered before every
        cell of the cache existed and are not a full worst-case. Invariance
        to these synthesised corruptions is not invariance to real
        inter-cohort shift; the limitations section must say so (PLAN.md
        S4.2 caveat).
        """,
    ),
    Family(
        "hard_negatives",
        "Hard negatives (P3)",
        ("S1.4",),
        _eval_prefix("P3_"),
        """
        `P3_hard_negatives` scores positives against CODE-15% negatives at
        2% prevalence (same acquisition as the positives), `P3_easy_negatives`
        against PTB-XL negatives (different rate, duration and country).
        `P3_gap` is easy minus hard under metric `delta_tpr_at_5`. A large
        positive gap means the ranking is easier when acquisition differs
        between the classes, i.e. the model is partly reading provenance. P3
        is the detection side of the S4.2 two-sided check: provenance-probe
        accuracy must fall while P3 holds.
        """,
    ),
    Family(
        "worst_group",
        "Worst group (P5)",
        ("S1.6",),
        _eval_prefix("P5_"),
        """
        Groups are defined by age band, sex and abnormality status (source is
        not part of the key: SaMi-Trop strata would be single-class).
        `P5_worst_group` is the minimum TPR@5% over groups, `P5_mean_group`
        the unweighted mean, `P5_gap` mean minus worst under `delta_tpr_at_5`.
        Selection is on the worst group, not the mean (project rule 6). A
        worst group far below the mean identifies the subpopulation the
        screening claim fails on; name which group it is from the run's
        report, not from this digest.
        """,
    ),
    Family(
        "baselines",
        "Baselines",
        tuple(f"S3.{i}" for i in range(1, 11)),
        _baseline,
        """
        Prior art under the same splits, the same 2% evaluation and the same
        metric module (PLAN.md Stage 3 fairness principle). Rows are keyed by
        `model=baseline_<name>`: `baseline_random` (S3.1, objective `none`,
        the Monte-Carlo floor), `baseline_demographics` (S3.2, age + sex
        logistic regression), `baseline_demographics_plus_labels` (S3.2, plus
        the six conduction labels and a per-source missingness indicator that
        IS SaMi-Trop membership -- read its config before citing) and
        `baseline_classical_gbm` (S3.3, hand-crafted features whose interval
        columns are biased proxies, not clinical durations). Compare each
        baseline to the anchor on `outer_fold_all` and on `P2_near_normal`.
        If the age + sex logistic regression rivals the network on the
        near-normal stratum, that is a headline finding, not a footnote.
        State the hyperparameter budget parity whenever a baseline is cited.
        """,
    ),
    Family(
        "objective",
        "Objective study",
        (STUDY_TASK,),
        _objective_study,
        """
        Backbone, patch size, data and head fixed at the anchor's; only the
        inter-lead objective and its weight beta vary, by continued
        pretraining from the shipped checkpoint. Each row's `model` is the
        pretraining run_id (`<objective>_<mode>_b<beta>_f<fold>_s<seed>`), so
        one (objective, beta) arm spans several rows here, one per
        pretraining seed; `paper/tables/objective.tex` pools them. `none` is
        the beta = 0 per-lead control; `none_joint` is the joint-encoder
        control for `cross_lead_predictive` (same cross-lead attention, no
        whole-lead masking). Read three things per objective: downstream
        detection over the battery as beta grows (does alignment cost
        near-normal detection?), the centred S23 representation probes (does
        the lead structure collapse?), and whether the two move together. A
        monotone fall in `P2_near_normal` with beta alongside a rise in the
        centred inter-lead cosine (`S23_interlead_cosine_centred_*`) and a
        fall in `S23_lead_specific_share_*` supports the paper's mechanism;
        the uncentred `S23_interlead_cosine_*` rows cannot (D-034). If
        `S23_content_probe_*` stays flat across arms, the downstream
        differences are geometry meeting the head, not lost information. A
        flat curve is a negative result and is reported as one. Cross-lead
        predictive masking and projector-head alignment are the two
        objectives that keep lead identity distinct; their contrast localises
        the mechanism (S4.1c).
        """,
    ),
    Family(
        "synth_alignment",
        "Synthesised alignment",
        (SYNTH_TASK,),
        _synth,
        """
        Four arms: no adversary; adversary on cohort identity
        (`adv_cohort`, expected to remove the label with the shortcut);
        adversary on observed acquisition parameters (`adv_acquisition`,
        expected to fail because rate and duration split Brazil from Europe
        and PTB-XL is the entire negative class); adversary on which
        synthesised P1 transformation was applied (`adv_synth`, the
        contribution, because the synthetic factor is independent of cohort
        and class by construction). Success is two-sided: `P4_probe_source`
        falls AND `P3_hard_negatives` holds or improves. The two expected
        negative results are reported as findings. Invariance to a confound
        we introduced is not invariance to the real one; say so.
        """,
    ),
    Family(
        "subgroups",
        "Subgroups and fairness (S6.4)",
        ("S6.4",),
        _eval_prefix("S64_"),
        """
        How to read: every `S64_*` set uses the S1.8 duration-aware
        construction (records of at least 8 s only, so the record-length
        shortcut of D-035 is inert; rebuilt at exactly 2% prevalence; mean
        over 5 replicate frames; the interval bootstraps the whole
        construction), with metrics `tpr_at_5` and `auroc`. Age band and sex
        are coded as P5 codes them (`lt40`, `40to60`, `gt60`, `F`, `M`).
        `S64_pos_<axis>_<stratum>` asks which positives are found: the
        stratum's positives against every negative of at least 8 s (CODE-15%
        and PTB-XL at their native mix). The negatives are the same for
        every stratum, so strata compare how readily their positives are
        ranked. `S64_pos_source_code15` vs `S64_pos_source_samitrop` sets
        CODE-15% positives (self-reported, mostly without cardiomyopathy)
        against SaMi-Trop positives (a cardiomyopathy-enriched cohort).
        `S64_within_<axis>_<stratum>` is within-group screening: positives
        and negatives of that age band or sex only. It is the number a
        screening programme restricted to the group would see. A gap
        between strata under `S64_pos_*` that shrinks under `S64_within_*`
        means the negatives, not the positives, differ. Compare every
        stratum with the run's `L2_all` row (all positives, S1.8). A stratum
        below five positives is not reported; the skips are in
        `results/experiments/s6_utility_subgroups.json`. `n_pos` is small in
        the youngest band, so read its interval before its mean.
        """,
    ),
    Family(
        "utility",
        "Clinical utility and calibration (S6.6)",
        ("S6.6",),
        _eval_prefix("S66_"),
        """
        How to read: `S66_<frame>` are the S1.8 `L2_<frame>` frames rebuilt
        identically (same masks, seeds and bootstrap draws): `all` (every
        positive of at least 8 s against CODE-15% and PTB-XL negatives),
        `P2_near_normal` / `P2_abnormal` (six-label) and `P2n_near_normal` /
        `P2n_abnormal` (`normal_ecg`; `P2n_near_normal` is the ELSA-like
        case), all at 2% prevalence. `prevalence_top5` is the positive
        fraction of the flagged 5% (the organisers' flagged set, ties broken
        as their scorer breaks them), and `nnt` is confirmatory tests per
        case found, the reciprocal per frame. At 2% prevalence
        `prevalence_top5` is about 0.4 times the same frame's `tpr_at_5`
        (the `L2_<frame>` row), and `nnt` about 2.5 divided by it. A random
        ranking flags positives at the base rate (NNT 50). `S66_<frame>_raw`
        scores calibration (`ece`, 10 equal-width bins, and `brier`) of
        `sigmoid(logit)`. `S66_<frame>_prior` scores the prior-shift
        corrected probability `sigmoid(logit + log(pi/(1-pi)) -
        log(pi_train/(1-pi_train)))` with the frame's prevalence `pi` and the
        run's effective training prevalence `pi_train` (a balanced sampler or
        balanced class weights give one half; plain BCE gives the training
        positive rate). Both are named in each row's notes. The heads emit
        logits (D-010), so the raw probability of a balanced-trained model
        is calibrated to a 50% prior, not to screening. Lower is better for
        both calibration metrics. If the correction does not bring ECE down,
        the scores are not a fixed shift from calibrated log-odds; the
        record-length shortcut (D-035) is one reason: a model trained on
        both formats already scores long records lower. The figure
        `paper/figures/reliability.pdf` shows the anchor's bins.
        """,
    ),
    Family(
        "sensitivity",
        "Sensitivity",
        (SENSITIVITY_TASK,),
        None,
        """
        Sweeps over beta, masking ratio, augmentation strength, loss weights
        and the S0.2 label policy (`policy=` in the configuration column;
        runs `anchor_rebaseline_policy_<policy>_f<k>_s<s>`, tagged S6.2).
        The policy sweep answers whether the conflicting-label decision moves
        any conclusion; if the sign of `P2_gap` or the ordering of objectives
        changes across policies, the conclusion is not robust to the
        decision and the paper must say which policy it rests on. A group
        from another family is listed here too when the registry holds its
        identity under two or more recorded policies. The paper tables never
        pool S6.2 rows into a reference cell.
        """,
    ),
]
FAMILY_BY_KEY: dict[str, Family] = {f.key: f for f in FAMILIES}


# --------------------------------------------------------------------------
# Grouping and summarising
# --------------------------------------------------------------------------


def group_rows(rows: Iterable[dict]) -> dict[tuple, list[dict]]:
    """Group every row (ready or not) by :data:`DIGEST_KEY`."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = tuple(r.get(k) for k in GROUP_KEY) + (row_task(r) or UNTAGGED, row_policy(r) or UNRECORDED_POLICY)
        groups.setdefault(key, []).append(r)
    return groups


def citability(rows: list[dict], *, min_seeds: int = 3) -> str:
    """Why a group may or may not be cited. Mirrors :func:`paper_ready`."""
    reasons = []
    if any(r["provisional"] for r in rows):
        reasons.append("provisional")
    if any(r.get("ci_low") is None for r in rows):
        reasons.append("no CI")
    n = len({r["seed"] for r in rows})
    if n < min_seeds:
        reasons.append(f"{n} seed(s) < {min_seeds}")
    return "CITABLE" if not reasons else "NOT CITABLE (" + "; ".join(reasons) + ")"


def summarise(key: tuple, rows: list[dict]) -> dict[str, Any]:
    """One digest record per group. Every number is a copy, a mean or a min/max.

    ``paper_ready`` applies the registry's own gate to this group's rows
    alone (they share one registry key, so the gate sees one group).
    """
    values = [r["value"] for r in rows]
    los = [r["ci_low"] for r in rows if r.get("ci_low") is not None]
    his = [r["ci_high"] for r in rows if r.get("ci_high") is not None]
    n_pos = sorted({r["n_pos"] for r in rows if r.get("n_pos") is not None})
    rec = dict(zip(DIGEST_KEY, key))
    rec.update(
        n_seeds=len({r["seed"] for r in rows}),
        seeds=sorted({r["seed"] for r in rows}),
        n_rows=len(rows),
        mean=sum(values) / len(values),
        ci_low=min(los) if los else None,
        ci_high=max(his) if his else None,
        n_pos=n_pos,
        provisional=any(r["provisional"] for r in rows),
        paper_ready=bool(paper_ready(rows)),
        citability=citability(rows),
        sweep_axes=sorted({k for r in rows for k in parse_notes(r.get("notes")) if k in SWEEP_AXES}),
        run_ids=sorted({r["run_id"] for r in rows}),
        shares_key_with=[],
        registry_models=sorted({r["registry_model"] for r in rows if "registry_model" in r}),
    )
    return rec


def policy_sweeps(records: dict[tuple, dict]) -> set[tuple]:
    """Identities (model, objective, beta, eval_set, metric) recorded under
    two or more distinct policies; ``unknown`` never counts as a policy."""
    seen: dict[tuple, set[str]] = {}
    for rec in records.values():
        ident = tuple(rec[k] for k in SWEEP_IDENTITY)
        if rec["policy"] != UNRECORDED_POLICY:
            seen.setdefault(ident, set()).add(rec["policy"])
    return {ident for ident, pols in seen.items() if len(pols) >= 2}


def is_sensitivity(rec: dict, sweeps: set[tuple]) -> bool:
    """Sweep-axis tokens in notes, or membership of a multi-policy identity.
    Never 'policy differs from a default' -- the digest has no default."""
    return bool(rec["sweep_axes"]) or tuple(rec[k] for k in SWEEP_IDENTITY) in sweeps


def assign_families(records: dict[tuple, dict]) -> dict[str, list[tuple]]:
    """Family key -> the group keys it contains.

    Tag first: a tagged group goes to the families whose ``tasks`` cover its
    tag and nowhere else; an untagged group goes wherever a name heuristic
    fires. Sensitivity is added on top by :func:`is_sensitivity`.
    """
    sweeps = policy_sweeps(records)
    out: dict[str, list[tuple]] = {f.key: [] for f in FAMILIES}
    for key, rec in records.items():
        if rec["task"] != UNTAGGED:
            hit = [f for f in FAMILIES if f.by_tag(rec["task"])]
        else:
            hit = [f for f in FAMILIES if f.by_name(rec)]
        if is_sensitivity(rec, sweeps) and FAMILY_BY_KEY["sensitivity"] not in hit:
            hit.append(FAMILY_BY_KEY["sensitivity"])
        for f in hit:
            out[f.key].append(key)
    return out


def related_elsewhere(fam: Family, records: dict[tuple, dict], members: dict[str, list[tuple]]) -> dict[str, int]:
    """For a proxy family: how many groups its name heuristic would claim
    that are filed elsewhere by their tag, per family title."""
    if fam.heuristic is None:
        return {}
    mine = set(members[fam.key])
    counts: dict[str, int] = {}
    for other in FAMILIES:
        if other.key == fam.key:
            continue
        n = sum(1 for k in members[other.key] if k not in mine and fam.by_name(records[k]))
        if n:
            counts[other.title] = n
    return counts


def related_paper_ready(fam: Family, records: dict[tuple, dict], members: dict[str, list[tuple]]) -> int:
    """Paper-ready groups this proxy family's heuristic would claim but that are
    filed under their producing task. A proxy family with such groups is not
    blocked: its numbers exist, they are just listed in another section."""
    if fam.heuristic is None:
        return 0
    mine = set(members[fam.key])
    return sum(1 for other in FAMILIES if other.key != fam.key
               for k in members[other.key]
               if k not in mine and fam.by_name(records[k]) and records[k]["paper_ready"])


def build_digest(rows: list[dict], *, generated: str | None = None, sha: str | None = None) -> dict[str, Any]:
    """The machine-readable digest; :func:`render_markdown` prints it.

    Rows are passed through :func:`disambiguate` first, exactly as the paper
    build does, so a run family registered under another family's key
    (:data:`RUN_ID_MODELS`) is its own group here too.
    """
    rows = disambiguate(rows)
    groups = group_rows(rows)
    records = {key: summarise(key, g) for key, g in groups.items()}
    by_registry_key: dict[tuple, list[tuple]] = {}
    for key in records:
        by_registry_key.setdefault(key[: len(GROUP_KEY)], []).append(key)
    for key, rec in records.items():
        others = [k for k in by_registry_key[key[: len(GROUP_KEY)]] if k != key]
        rec["shares_key_with"] = [f"task={k[-2]} policy={k[-1]}" for k in sorted(others, key=str)]
    members = assign_families(records)

    families = []
    for fam in FAMILIES:
        # eval_set, then metric, then configuration: a table reads top-down per proxy.
        keys = sorted(members[fam.key], key=lambda k: (k[4], k[5], k[0], k[1], str(k[2]), k[3], k[6], k[7]))
        recs = [records[k] for k in keys]
        families.append(
            dict(
                key=fam.key,
                title=fam.title,
                tasks=list(fam.tasks),
                hints=fam.hints,
                n_groups=len(recs),
                n_paper_ready=sum(r["paper_ready"] for r in recs),
                related_elsewhere=related_elsewhere(fam, records, members),
                related_paper_ready=related_paper_ready(fam, records, members),
                groups=recs,
            )
        )

    assigned = {k for keys in members.values() for k in keys}
    unassigned = [records[k] for k in sorted(groups, key=str) if k not in assigned]

    return dict(
        generated=generated or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        git_sha=sha or git_sha(),
        n_rows=len(rows),
        n_groups=len(groups),
        n_paper_ready=sum(r["paper_ready"] for r in records.values()),
        n_registry_groups_paper_ready=len(paper_ready(rows)),
        min_seeds=3,
        families=families,
        unassigned=unassigned,
        blocked_families=[f["key"] for f in families if f["n_paper_ready"] == 0 and not f["related_paper_ready"]],
    )


# --------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------


def _num(x: float | None) -> str:
    return "--" if x is None else f"{x:.3f}"


def _config(rec: dict) -> str:
    beta = "--" if rec["beta"] is None else str(rec["beta"])
    return (f"{rec['model']} / {rec['objective']} / beta={beta} / {rec['split']} / "
            f"task={rec['task']} / policy={rec['policy']}")


def _n_pos(rec: dict) -> str:
    n = rec["n_pos"]
    if not n:
        return "--"
    return str(n[0]) if len(n) == 1 else f"{n[0]}-{n[-1]}"


def _status(rec: dict) -> str:
    s = rec["citability"]
    if rec["shares_key_with"]:
        s += " -- registry key shared with " + "; ".join(rec["shares_key_with"])
    if rec.get("registry_models"):
        s += (" -- registered as model=" + ", ".join(rec["registry_models"])
              + "; kept apart by run_id (digest.RUN_ID_MODELS)")
    return s


TABLE_HEADER = (
    "| eval_set | configuration | n seeds | mean | min CI | max CI | n_pos | status | run_ids |\n"
    "|---|---|---|---|---|---|---|---|---|"
)


def _table(recs: list[dict]) -> str:
    lines = [TABLE_HEADER]
    for r in recs:
        lines.append(
            f"| `{r['eval_set']}` | {_config(r)} | {r['n_seeds']} | {_num(r['mean'])} | "
            f"{_num(r['ci_low'])} | {_num(r['ci_high'])} | {_n_pos(r)} | "
            f"{_status(r)} | {', '.join(r['run_ids'])} |"
        )
    return "\n".join(lines)


def _tables_by_metric(out: list[str], recs: list[dict]) -> None:
    by_metric: dict[str, list[dict]] = {}
    for r in recs:
        by_metric.setdefault(r["metric"], []).append(r)
    for metric in sorted(by_metric):
        out.append(f"### metric `{metric}`")
        out.append("")
        out.append(_table(by_metric[metric]))
        out.append("")


def render_markdown(digest: dict[str, Any]) -> str:
    """Markdown for the writer. Numbers appear only inside group tables."""
    out: list[str] = []
    out.append("# Results digest")
    out.append("")
    out.append("GENERATED by `scripts/paper/digest.py` from `results/registry.jsonl`. Do not edit; regenerate.")
    out.append("")
    out.append(f"- generated: {digest['generated']}")
    out.append(f"- git sha: `{digest['git_sha']}`")
    out.append(f"- registry rows: {digest['n_rows']}")
    out.append(
        f"- groups (model, objective, beta, split, eval_set, metric, task, policy): {digest['n_groups']}, "
        f"of which paper-ready: {digest['n_paper_ready']}"
    )
    out.append("")
    out.append("## How to read this file")
    out.append("")
    out.append(
        "- Each table row is one group: one configuration evaluated on one `eval_set` with one metric, "
        "under one task tag and one recorded label policy, over all seeds recorded for it. `mean` is "
        "the arithmetic mean of the per-seed values. `min CI` / `max CI` are the envelope of the "
        "per-seed 1000x bootstrap intervals (the lowest `ci_low` and the highest `ci_high` over "
        "seeds); the envelope is conservative and is what the paper tables print. Report a number as "
        "`mean [min CI, max CI]`."
    )
    out.append(
        f"- **Only rows whose status is `CITABLE` may be used in the manuscript.** A group is citable "
        f"when it has at least {digest['min_seeds']} distinct seeds, a bootstrap CI on every row and no row "
        f"marked provisional (project rules 2 and 5; the same test `src/eval/registry.py::paper_ready` "
        f"applies to the tables). A `NOT CITABLE` row is listed so the writer knows a run exists and "
        f"what it is waiting on; its numbers must not appear in prose, not even hedged."
    )
    out.append(
        "- Nothing in this file is estimated, interpolated or carried over from the conference paper. "
        "If a number is not in a table below, it does not exist yet; write `\\blocked{}` and move on."
    )
    out.append(
        "- Metrics: `tpr_at_5` is the Challenge metric (true-positive rate among the top 5% of scores, "
        "computed by the organisers' scorer via `src/eval/metrics.py`); `delta_tpr_at_5` is a paired "
        "TPR@5% difference (its sign convention is stated per family); `balanced_accuracy` is a probe "
        "metric that should be low; `auroc`/`auprc` are threshold-free; `ece` is calibration error; "
        "`nnt` is tests per case found in the top 5%; `prevalence_top5` is the positive fraction in the "
        "top 5%; `cosine`, `accuracy`, `rank`, `share`, `ratio` (and `auroc` under `S23_*`) are S2.3 "
        "representation probes -- `S23_interlead_cosine_*` is the UNCENTRED cosine (D-034); the lead "
        "geometry is in the `_centred`, `lead_specific_share` and `anisotropy` rows."
    )
    out.append(
        "- Families are keyed on the `task=` tag every producer writes into `notes`: a tagged group is "
        "listed once, under the task that produced it (the anchor run's `P2_*` rows are under 'Anchor "
        "re-baseline', not 'Phenotype'), and each proxy family says where its eval sets went. Only a "
        "group with no tag is filed by its `eval_set` / `model` / `objective` names. Sensitivity is the "
        "exception: a group is also listed there when the registry holds its identity under two or "
        "more recorded policies. A group that matched no family is listed at the end under 'Unassigned'."
    )
    out.append(
        f"- `policy=` in the configuration column is the S0.2 label policy the run recorded in its "
        f"`notes`. `policy={UNRECORDED_POLICY}` means the run did not record one; do not assume a "
        f"policy for such a row, and do not describe it as a policy sweep. `task={UNTAGGED}` means the "
        f"run wrote no task tag."
    )
    out.append(
        "- 'registry key shared with ...' in the status column means another task or policy registered "
        "rows under the same (model, objective, beta, split, eval_set, metric). The tables' gate "
        "(`paper_ready`) cannot tell them apart; `scripts/paper/build.py` sets S6.2 rows aside and "
        "blocks any cell that would pool two recorded policies. Cite the group whose task and policy "
        "you mean, and say which. A run family its producer registered under another family's model "
        "(`stmem_offshelf_sep` under `stmem_offshelf`) is given its own model name by run_id before "
        "grouping, here and in the paper build; its status says 'registered as model=...'."
    )
    out.append("")

    for fam in digest["families"]:
        tasks = ", ".join(fam["tasks"])
        out.append(f"## {fam['title']} [{tasks}]")
        out.append("")
        out.append(
            f"Groups: {fam['n_groups']}, paper-ready: {fam['n_paper_ready']}."
            + ("" if fam["n_groups"] else " No group is filed here yet.")
        )
        if fam["related_elsewhere"]:
            where = ", ".join(f"{title} ({n})" for title, n in fam["related_elsewhere"].items())
            out.append(
                f"Rows with this family's eval sets that are filed under their producing task instead: {where}."
                + (f" Of those, {fam['related_paper_ready']} group(s) are paper-ready (CITABLE) -- read them there."
                   if fam.get("related_paper_ready") else "")
            )
        out.append("")
        _tables_by_metric(out, fam["groups"])
        out.append("**Interpretation hints** (what the numbers compare; no values are stated here):")
        out.append("")
        out.append(fam["hints"])
        out.append("")

    if digest["unassigned"]:
        out.append("## Unassigned")
        out.append("")
        unknown_tags = sorted({r["task"] for r in digest["unassigned"] if r["task"] != UNTAGGED})
        msg = (
            "Groups that matched no family: their notes carry no task tag and no name heuristic applies"
        )
        if unknown_tags:
            msg += ", or they carry a tag no family lists (" + ", ".join(f"`{t}`" for t in unknown_tags) + ")"
        out.append(msg + ". Tag their `notes` with the producing task (`task=S2.1`) so they are filed next time.")
        out.append("")
        _tables_by_metric(out, digest["unassigned"])

    out.append("## What is still blocked")
    out.append("")
    blocked = [f for f in digest["families"]
               if f["n_paper_ready"] == 0 and not f.get("related_paper_ready", 0)]
    if not blocked:
        out.append("Every family has at least one paper-ready group.")
    else:
        out.append("Families with no paper-ready group (the corresponding manuscript sections keep their `\\blocked{}` markers):")
        out.append("")
        for f in blocked:
            waiting = f" ({f['n_groups']} group(s) recorded, none citable)" if f["n_groups"] else " (no rows)"
            out.append(f"- {f['title']} [{', '.join(f['tasks'])}]{waiting}")
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def write_digest(registry: Path, out: Path, json_out: Path | None = None) -> dict[str, Any]:
    """Read the registry, write the .md and .json digests, return the digest.

    The generation timestamp goes into the .md header only; the .json is a
    pure function of the registry and the git sha, so machine consumers see
    an unchanged file when nothing changed.
    """
    rows = list(read(registry)) if registry.exists() else []
    digest = build_digest(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(digest), encoding="utf-8")
    json_path = json_out or out.with_suffix(".json")
    stable = {k: v for k, v in digest.items() if k != "generated"}
    json_path.write_text(json.dumps(stable, indent=1, sort_keys=True), encoding="utf-8")
    return digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render results/registry.jsonl as a digest for the writer.")
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    ap.add_argument("--out", type=Path, default=DIGEST_PATH)
    ap.add_argument("--json", type=Path, default=None, help="default: --out with .json suffix")
    args = ap.parse_args(argv)

    digest = write_digest(args.registry, args.out, args.json)
    print(
        f"digest: {digest['n_rows']} row(s), {digest['n_groups']} group(s), "
        f"{digest['n_paper_ready']} paper-ready -> {args.out}"
    )
    if digest["blocked_families"]:
        print("blocked families: " + ", ".join(digest["blocked_families"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
