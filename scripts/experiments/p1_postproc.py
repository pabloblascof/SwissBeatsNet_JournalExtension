"""P1 for a post-processed input (S4X wave 0, N60): corrupt raw, preprocess, *then* post-process.

::

    python -m scripts.experiments.p1_postproc build --kind n60 --outer-fold 0 --device cuda:0 [--jobs 32]
    python -m scripts.experiments.p1_postproc score --kind n60 --run-id anchor_n60_f0_s0 --device cuda:0

What
----
``src.compass.p1_runner`` corrupts each record of the fold subsample at its
native rate and preprocesses the corrupted copy with the anchor pipeline
(``src.data.signals.preprocess_array``). A head fitted on post-processed
features (``src.data.postproc``; N60 = a 60 Hz notch over each lead's valid
span) has to be scored on corrupted inputs that went through the *same*
post-processing, applied after ``preprocess_array``. That is the point of
N60, whose purpose is P1's powerline_60 fragility: a notch applied before
the corruption would test nothing.

``build`` reuses ``p1_runner.build_p1_features`` unchanged, including its
resumable, double-buffered producer. The one change goes in before the pool
forks: ``p1_runner.preprocess_variants`` is replaced *in this process* by a
version that calls the original and then applies
``src.data.postproc.postprocess`` to every variant, with the record length
the anchor used (every P1 corruption preserves length). The forked workers
inherit the replacement; ``src/compass/p1_runner.py`` itself is not edited.
The cache goes to ``data/cache/features/anchor_good_disco_<kind>/p1/f<k>/``,
keyed by the head runs' ``model``, which is what ``score_p1`` insists on.
The fold subsample is copied from the anchor's P1 cache
(``anchor_good_disco/p1/f<k>/indices.npy``) so the two P1 tables cover
identical records. A ``postproc.json`` in the directory records the
transform, and a build into a directory marked with another kind is
refused. The encoder is the verified anchor (``good_disco``).

``score`` runs ``p1_runner.score_p1`` with ``register=False`` to produce the
frames: every one of the 21 corrupted cells is required. It then reduces
them through ``src.compass.battery.run_p1`` and registers them through
``src.run.register_results``, as ``score_p1`` does, with two differences. The
split carries the run's ``split_suffix``, so the P1 rows sit in the same
(model, objective, beta, split) family as the run's own rows. And the notes
read ``task=S2.4 postproc=<kind> policy=<policy>``. A run that already has
``P1_*`` rows is refused unless ``--force``. Heads with demographics cannot
be scored: ``p1_runner.load_head`` loads the anchor's ``EnsembleHead`` only.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compass import p1_runner as P1R  # noqa: E402
from src.data import postproc as PP  # noqa: E402
from src.data import signals as S  # noqa: E402

TASK = "S2.4"
ANCHOR_ENCODER_ID = P1R.ANCHOR_ENCODER_ID
MARKER = "postproc.json"


def encoder_id_for(kind: str) -> str:
    """The head runs' ``model`` for a post-processed feature cache: ``anchor_good_disco_<kind>``."""
    if kind not in PP.KINDS:
        raise ValueError(f"unknown postproc kind {kind!r}; one of {PP.KINDS}")
    return f"{ANCHOR_ENCODER_ID}_{kind}"


def make_preprocess_variants(kind: str, original=None):
    """``p1_runner.preprocess_variants`` followed by ``postprocess(kind)`` on every variant.

    ``original`` defaults to the function currently in ``p1_runner``. The
    record length is the anchor's resampled length of the (corrupted) input,
    which equals the clean one: every corruption in the suite preserves the
    sample count.
    """
    base = P1R.preprocess_variants if original is None else original

    def preprocess_variants_postproc(x: np.ndarray, fs: int, record: str, variants: Sequence[str]):
        length = PP.resampled_length(np.asarray(x).shape[0], fs)
        out = base(x, fs, record, variants)
        return {v: PP.postprocess(arr, kind, length) for v, arr in out.items()}

    preprocess_variants_postproc.postproc_kind = kind  # type: ignore[attr-defined]
    preprocess_variants_postproc.wrapped = base  # type: ignore[attr-defined]
    return preprocess_variants_postproc


class patched_preprocess:
    """Context manager: ``p1_runner.preprocess_variants`` post-processed by ``kind`` inside the block."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._orig = None

    def __enter__(self):
        self._orig = P1R.preprocess_variants
        if getattr(self._orig, "postproc_kind", None) is not None:
            raise RuntimeError("p1_runner.preprocess_variants is already patched")
        P1R.preprocess_variants = make_preprocess_variants(self.kind, self._orig)
        return P1R.preprocess_variants

    def __exit__(self, *exc) -> None:
        P1R.preprocess_variants = self._orig


def marker_payload(kind: str) -> dict[str, Any]:
    return {**PP.describe(kind), "applied_after": "src.data.signals.preprocess_array",
            "wrapper": "scripts/experiments/p1_postproc.py", "encoder": ANCHOR_ENCODER_ID}


def prepare_dir(kind: str, k: int, out_root: Path | str = P1R.FEATURES_ROOT) -> Path:
    """Create ``<out_root>/anchor_good_disco_<kind>/p1/f<k>``: the kind marker and the anchor's subsample."""
    d = P1R.p1_dir(out_root, encoder_id_for(kind), k)
    d.mkdir(parents=True, exist_ok=True)
    mp = d / MARKER
    if mp.is_file():
        have = json.loads(mp.read_text(encoding="utf-8"))
        if have.get("kind") != kind:
            raise RuntimeError(f"{d} was built with postproc kind {have.get('kind')!r}, not {kind!r}")
    else:
        if any(d.glob("*.meta.json")):
            raise RuntimeError(f"{d} holds P1 variants without a {MARKER}: not a post-processed build")
        mp.write_text(json.dumps(marker_payload(kind), indent=2) + "\n", encoding="utf-8")
    src = P1R.p1_dir(out_root, ANCHOR_ENCODER_ID, k)
    for name in ("indices.npy", "subsample.json"):
        if not (src / name).is_file():
            raise FileNotFoundError(f"{src / name} missing: build the anchor's P1 cache for fold {k} first")
        if (d / name).is_file():
            same = ((np.array_equal(np.load(d / name), np.load(src / name))) if name.endswith(".npy")
                    else json.loads((d / name).read_text()) == json.loads((src / name).read_text()))
            if not same:
                raise RuntimeError(f"{d / name} differs from the anchor's {src / name}")
        else:
            shutil.copy2(src / name, d / name)
    return d


def build(kind: str, k: int, device: str = "cuda:0", *, jobs: int = 32, batch_size: int = 256,
          out_root: Path | str = P1R.FEATURES_ROOT, label_policy: str = "any_positive",
          metadata: Path | str = S.DEFAULT_METADATA,
          splits: Path | str = REPO_ROOT / "configs" / "splits" / "frozen_splits.json",
          wfdb_root: Path | str = S.DEFAULT_WFDB_ROOT, retry_failed: bool = False) -> dict[str, Any]:
    from src.models import anchor as A

    d = prepare_dir(kind, k, out_root)
    meta = P1R._load_meta_for_build(metadata, splits, label_policy)
    # The encoder stays on the CPU until build_p1_features has forked its pool.
    encoder = A.load_anchor_encoder(device="cpu", verify=True)
    sha = getattr(encoder, "anchor_sha256", None)
    with patched_preprocess(kind):
        summary = P1R.build_p1_features(
            encoder_id_for(kind), meta, k, wfdb_root, out_root, device, encoder, None, P1R.P.TIERS,
            jobs, batch_size, encoder_sha256=sha, label_policy=label_policy, retry_failed=retry_failed)
    summary["postproc"] = marker_payload(kind)
    P1R._write_summary(d, summary)
    return summary


def wait_for_build(kind: str, k: int, hours: float, out_root: Path | str = P1R.FEATURES_ROOT,
                   poll_s: float = 60.0) -> None:
    """Block until every P1 variant of the ``kind`` build for fold ``k`` is complete (or ``hours`` pass)."""
    d = P1R.p1_dir(out_root, encoder_id_for(kind), k)
    deadline = time.time() + hours * 3600.0
    while True:
        missing = [v for v in P1R.variant_names() if not P1R.variant_complete(d, v)]
        if not missing:
            return
        if time.time() > deadline:
            raise TimeoutError(f"{d}: still incomplete after {hours} h: {missing}")
        print(f"[p1_postproc] waiting for {len(missing)} variant(s) of {d}", flush=True)
        time.sleep(poll_s)


def existing_p1_rows(run_id: str, registry_path: Optional[Path]) -> list[dict[str, Any]]:
    return P1R.existing_p1_rows(run_id, registry_path)


def score(kind: str, run_id: str, device: str = "cuda:0", *, results_root: Path | str = P1R.RESULTS_ROOT,
          out_root: Path | str = P1R.FEATURES_ROOT, registry_path: Optional[Path] = None,
          force: bool = False) -> dict[str, Any]:
    """Score ``run_id``'s head on the post-processed P1 cache and register the rows (see module doc)."""
    from src import run as RUN
    from src.compass.battery import run_p1
    from src.eval import registry as R
    from src.eval import report

    t0 = time.time()
    run_dir = Path(results_root) / run_id
    cfg, _text, config_sha, rj = P1R.read_run(run_dir)
    if str(cfg["model"]) != encoder_id_for(kind):
        raise ValueError(f"{run_id} was fitted on {cfg['model']!r}, not on {encoder_id_for(kind)!r}")
    if (cfg.get("head") or {}).get("demographics"):
        raise ValueError(f"{run_id} uses demographics; p1_runner.load_head scores the anchor's EnsembleHead only")
    k = int(rj.get("outer_fold", cfg.get("outer_fold", 0)))
    seed = int(rj.get("seed", 0))
    d = P1R.p1_dir(out_root, encoder_id_for(kind), k)
    marker = json.loads((d / MARKER).read_text(encoding="utf-8")) if (d / MARKER).is_file() else {}
    if marker.get("kind") != kind:
        raise RuntimeError(f"{d} is not a {kind} P1 build ({MARKER} says {marker.get('kind')!r})")
    missing = [v for v in P1R.variant_names() if not P1R.variant_complete(d, v)]
    if missing:
        raise RuntimeError(f"{d}: incomplete variants {missing}; finish `build` first")
    if registry_path is None and cfg.get("registry_path"):
        registry_path = RUN._resolve(cfg["registry_path"])
    prior = existing_p1_rows(run_id, registry_path)
    supersede = None
    if prior:
        if not force:
            raise RUN.ExistingRunError(f"{run_id} already has {len(prior)} P1_* rows; pass --force to supersede")
        supersede = f"supersedes P1 rows of {run_id} registered {min(r['timestamp'] for r in prior)}"

    frames = P1R.score_p1(run_dir, None, k, device, out_root=out_root, registry_path=registry_path,
                          register=False, verbose=True)
    ev = cfg.get("eval", {})
    n_bootstrap = int(ev.get("n_bootstrap", 1000))
    ci_perm = int(ev.get("ci_permutations", 16))
    results = run_p1(frames, n_bootstrap=n_bootstrap, seed=seed, ci_permutations=ci_perm)
    split = f"outer_fold_{k}" + (f"_{cfg['split_suffix']}" if cfg.get("split_suffix") else "")
    common = dict(model=str(cfg["model"]), objective=str(cfg["objective"]), beta=cfg.get("beta"), split=split,
                  seed=seed, config_sha=config_sha, provisional=bool(cfg.get("provisional", False)))
    notes = " ".join(x for x in (supersede, f"task={TASK}", f"postproc={kind}",
                                 f"policy={cfg['label_policy']}") if x)
    written = RUN.register_results(
        run_id, run_dir, results, common, metrics=tuple(ev.get("metrics", report.DEFAULT_METRICS)),
        n_bootstrap=n_bootstrap, ci_permutations=ci_perm,
        point_permutations=int(ev.get("point_permutations", 10**4)),
        interior_point_permutations=int(ev.get("interior_point_permutations", 10**3)),
        n_jobs=int(ev.get("n_jobs", 1)), registry_path=registry_path, git_sha=R.git_sha(), notes=notes)
    summary = {"run_id": run_id, "postproc": kind, "p1_dir": str(d), "outer_fold": k, "seed": seed,
               "split": split, "notes": notes, "n_registry_rows": len(written),
               "eval_sets": sorted({r["eval_set"] for r in written}), "registered": True,
               "timestamp": R.utc_now(), "seconds_total": time.time() - t0}
    (run_dir / "p1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[p1_postproc] {run_id}: {len(written)} registry rows ({notes})", flush=True)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("What\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--kind", required=True, choices=PP.KINDS)
    b.add_argument("--outer-fold", type=int, required=True)
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--jobs", type=int, default=32)
    b.add_argument("--batch-size", type=int, default=256)
    b.add_argument("--retry-failed", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--kind", required=True, choices=PP.KINDS)
    s.add_argument("--run-id", required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--force", action="store_true")
    s.add_argument("--wait", type=float, default=0.0,
                   help="hours to wait for the post-processed P1 build to complete before scoring")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        summary = build(a.kind, a.outer_fold, a.device, jobs=a.jobs, batch_size=a.batch_size,
                        retry_failed=a.retry_failed)
        return 0 if summary.get("complete") else 1
    if a.wait > 0:
        wait_for_build(a.kind, int(P1R.read_run(P1R.RESULTS_ROOT / a.run_id)[3].get("outer_fold", 0)), a.wait)
    score(a.kind, a.run_id, a.device, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
