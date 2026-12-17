"""Build a journal model folder that the organisers' ``run_model.py`` can run.

Usage::

    python -m scripts.container.export_model --out model/ \\
        --slot final=results/runs/<run_id> [--slot mse_align=results/runs/<run_id>] \\
        --output-slot final --binarization top_fraction:0.05

    python -m scripts.container.export_model --out /tmp/smoke_model --from-anchor [--tiny-encoder]

    # S5.5 test-time augmentation: mean logit over the head/tail/center crops.
    # Export from the TTA run dir (results/runs/tta_<run_id>, scripts/experiments/tta.py)
    # so the top_fraction threshold comes from TTA training-pool scores.
    python -m scripts.container.export_model --out model/ --slot final=results/runs/tta_<run_id> --tta

What a run dir must contain (docs/journal/ARCHITECTURE.md): ``head.pt`` (an
``EnsembleHead`` state_dict, optionally wrapped as ``{"state_dict": ..., "kind":
..., "feature": ..., "spec": ...}``; a ``spec`` -- written by ``src/run.py`` for
every head -- lets the container rebuild the D-026 head kinds, feature
``both`` and demographics heads, and its ``demographics`` flag is copied into
the slot so the container reads age/sex from the header), optionally ``encoder.pt`` (``{"arch": ..., "state_dict":
...}``; absent means the slot uses the shipped ``good_disco`` anchor encoder),
optionally ``config.yaml`` (resolved run config; ``head.kind`` / ``head.feature``
or top-level ``head_kind`` / ``feature`` are honoured), and optionally
``preds_*.parquet`` with a ``score`` column, from which the ``top_fraction``
threshold is computed as the ``1 - fraction`` quantile.

Why the threshold is computed here and frozen into the manifest: the harness
hands records to the model one at a time, so "the top 5%" cannot be applied at
run time; it has to be a fixed logit. The files it was computed from, and the
quantile, are recorded in the manifest so the choice is auditable.

``--from-anchor`` builds a *smoke* folder -- the anchor encoder (or a tiny random
one with ``--tiny-encoder``) and randomly initialised heads -- for plumbing
tests of the container path only. The manifest carries ``"smoke": true`` and
``JournalModel.load`` prints a warning whenever it sees one.

This script never builds, tags, pushes or submits anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.container.journal_model import (  # noqa: E402
    ANCHOR_ENCODER_ARCH,
    MANIFEST_FORMAT,
    TTA_CROPS,
    MANIFEST_NAME,
    N_LEADS,
    EnsembleHead,
    build_st_mem,
    validate_manifest,
)

#: Small enough to run on CPU in a test, same seq_len/patch geometry as the anchor.
TINY_ENCODER_ARCH = {
    "seq_len": 2250, "patch_size": 50, "num_leads": 1, "embed_dim": 32, "depth": 1, "num_heads": 2,
    "decoder_embed_dim": 32, "decoder_depth": 1, "decoder_num_heads": 2, "mlp_ratio": 2,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def parse_slot_arg(arg: str) -> tuple[str, Path]:
    name, sep, path = arg.partition("=")
    if not sep or not name or not path:
        raise SystemExit(f"--slot expects name=run_dir, got {arg!r}")
    return name, Path(path)


def parse_binarization(arg: str) -> dict[str, Any]:
    kind, sep, val = arg.partition(":")
    if kind == "top_fraction":
        frac = float(val) if sep else 0.05
        if not 0 < frac < 1:
            raise SystemExit("top_fraction needs 0 < fraction < 1")
        return {"kind": "top_fraction", "fraction": frac}
    if kind == "logit_threshold":
        return {"kind": "logit_threshold", "value": float(val) if sep else 0.0}
    raise SystemExit(f"unknown binarization {arg!r}; use top_fraction:<f> or logit_threshold:<v>")


def read_run_config(run_dir: Path) -> dict[str, Any]:
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        return {}
    import yaml  # local import: only needed here

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}
    return cfg if isinstance(cfg, dict) else {}


def head_meta_from_run(run_dir: Path, blob: Any) -> tuple[str, str]:
    """``(head_kind, feature)`` from head.pt wrapper, then config.yaml, then defaults."""
    kind, feature = None, None
    if isinstance(blob, dict) and "state_dict" in blob:
        kind = blob.get("kind")
        feature = blob.get("feature")
    cfg = read_run_config(run_dir)
    head_cfg = cfg.get("head") if isinstance(cfg.get("head"), dict) else {}
    kind = kind or head_cfg.get("kind") or cfg.get("head_kind") or "non_linear"
    feature = feature or head_cfg.get("feature") or cfg.get("feature") or "cls"
    return str(kind), str(feature)


def threshold_from_preds(run_dir: Path, fraction: float, score_space: str) -> tuple[float, dict[str, Any]] | None:
    """The ``1 - fraction`` quantile of ``score`` over the run's prediction files.

    Prefers files whose name contains ``train`` (the run's own training-fold
    predictions); otherwise uses every ``preds_*.parquet``. Returns
    ``(threshold_logit, provenance)`` or ``None`` when no usable file exists.
    """
    import pandas as pd

    files = sorted(run_dir.glob("preds_*.parquet"))
    train_files = [f for f in files if "train" in f.stem]
    use = train_files or files
    fallback = not train_files and bool(files)
    if fallback:
        print(f"WARNING: {run_dir} has no preds_train*.parquet; the top_fraction threshold falls back to the "
              f"REPORTING-fold scores {[f.name for f in files]}. Only the score quantile is used (no label "
              f"leakage), but this is an operating-point choice a human must confirm (DECISIONS.md) -- "
              f"or pass --threshold-logit.", file=sys.stderr)
    scores = []
    used = []
    for f in use:
        df = pd.read_parquet(f)
        if "score" not in df.columns:
            continue
        s = pd.to_numeric(df["score"], errors="coerce").dropna().to_numpy(dtype=float)
        if s.size:
            scores.append(s)
            used.append(str(f.relative_to(run_dir)))
    if not scores:
        return None
    s = np.concatenate(scores)
    if score_space == "prob":
        s = np.clip(s, 1e-12, 1 - 1e-12)
        s = np.log(s / (1 - s))
    thr = float(np.quantile(s, 1.0 - fraction))
    prov = {"files": used, "n_scores": int(s.size), "quantile": 1.0 - fraction, "score_space": score_space,
            "fallback_to_reporting_fold": fallback,
            "note": "records above threshold_logit are labelled positive; equals top `fraction` of the source "
                    "scores. The source is the training pool at its own prevalence (SaMi-Trop is all-positive), "
                    "not a 2%-prevalence screening population; this affects only the binary column."}
    if fallback:
        prov["warning"] = "no training-fold predictions; quantile taken over reporting-fold scores (human to confirm)"
    return thr, prov


def slot_train_preds(run_dir: Path):
    """A slot's training-pool predictions (``preds_train*.parquet``), indexed by record."""
    import pandas as pd

    files = sorted(run_dir.glob("preds_train*.parquet"))
    if not files:
        raise SystemExit(f"{run_dir} has no preds_train*.parquet: an output combination needs every slot's "
                         "training-pool scores (z-map constants and the top_fraction threshold)")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if df["record"].duplicated().any():
        raise SystemExit(f"{run_dir}: duplicate records across {[f.name for f in files]}")
    return df.set_index("record").sort_index()


def resolve_output(spec: dict[str, Any], slot_dirs: dict[str, Path]) -> tuple[dict[str, Any], np.ndarray, dict]:
    """The manifest's ``output`` object (S4C B4), the combined training-pool scores and their provenance.

    ``spec`` kinds: ``mean_logit`` (``zmap`` omitted, explicit, or ``"auto"`` = each slot's mean / SD over its
    training-pool CODE-15% negatives, exactly ``ensemble_runs.zscore_constants``); ``x1_e3`` (slots ``[other,
    m0, m1]``: arm M's two seeds z-mapped, averaged and put back on seed 0's scale, then a raw mean with the
    other member -- written as an ``affine`` output); ``affine`` (explicit). Every slot's training pool must
    hold the same records."""
    from scripts.experiments.ensemble_runs import zscore_constants
    from src.container.journal_model import parse_output

    kind = spec.get("kind")
    names = list(spec.get("slots") or [t["slot"] for t in spec.get("terms", [])])
    missing = [n for n in names if n not in slot_dirs]
    if missing:
        raise SystemExit(f"--output-spec names slots {missing} that no --slot defines")
    train = {n: slot_train_preds(slot_dirs[n]) for n in names}
    ref = train[names[0]]
    for n in names[1:]:
        if not train[n].index.equals(ref.index):
            raise SystemExit(f"slot {n!r} was scored on other training records than {names[0]!r}")

    def zc(n: str) -> dict[str, float]:
        c = zscore_constants(train[n].reset_index())
        return {"mean": c["mean"], "sd": c["sd"]}

    if kind == "mean_logit":
        zmap = spec.get("zmap") or {}
        if zmap == "auto":
            zmap = {n: zc(n) for n in names}
        out: dict[str, Any] = {"kind": "mean_logit", "slots": names, **({"zmap": zmap} if zmap else {})}
    elif kind == "x1_e3":
        if len(names) != 3:
            raise SystemExit("x1_e3 takes slots [other, arm M seed 0, arm M seed 1]")
        other, m0, m1 = names
        k0, k1 = zc(m0), zc(m1)
        out = {"kind": "affine", "form": "x1_e3", "offset": 0.5 * k0["mean"],
               "terms": [{"slot": other, "weight": 0.5},
                         {"slot": m0, "weight": 0.25, "shift": k0["mean"]},
                         {"slot": m1, "weight": 0.25 * k0["sd"], "shift": k1["mean"], "scale": k1["sd"]}]}
    elif kind == "affine":
        out = dict(spec)
    else:
        raise SystemExit(f"unknown --output-spec kind {kind!r}; use mean_logit, x1_e3 or affine")
    combo = parse_output(out, set(slot_dirs))
    combined = np.array([combo.combine({n: float(train[n]["score"].iloc[i]) for n in names})
                         for i in range(len(ref))], dtype=np.float64)
    prov = {"files": {n: sorted(f.name for f in slot_dirs[n].glob("preds_train*.parquet")) for n in names},
            "n_scores": int(len(combined)), "note": "combined output on the slots' common training records"}
    return out, combined, prov


ANCHOR_ENCODER_ID = "anchor_good_disco"  # src/models/anchor.py::ANCHOR_ENCODER_ID; the shipped good_disco


def resolve_encoder_file(run_dir: Path) -> Path | None:
    """The encoder checkpoint behind a head run, or ``None`` for the anchor encoder.

    Order: ``<run_dir>/encoder.pt``; then ``run.json["encoder"]["path"]``
    (``src/run.py`` records where the cached features' encoder lives, since a
    head run holds features, not an encoder). A run whose config names a
    non-anchor encoder but resolves to no file is refused: exporting it as
    ``good_disco`` would silently ship the wrong encoder under that head.
    """
    local = run_dir / "encoder.pt"
    if local.is_file():
        return local
    run_json = run_dir / "run.json"
    info: dict[str, Any] = {}
    if run_json.is_file():
        try:
            info = json.loads(run_json.read_text())
        except json.JSONDecodeError:
            info = {}
    enc = info.get("encoder") if isinstance(info.get("encoder"), dict) else {}
    ref = enc.get("path")
    if ref:
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = REPO_ROOT / ref_path
        if not ref_path.is_file():
            raise SystemExit(f"{run_dir}: run.json names encoder file {ref} which does not exist")
        return ref_path
    encoder_id = enc.get("id") or read_run_config(run_dir).get("model")
    if encoder_id and str(encoder_id) != ANCHOR_ENCODER_ID:
        raise SystemExit(f"{run_dir}: encoder {encoder_id!r} is not the anchor and no encoder.pt could be resolved "
                         f"(neither {local} nor run.json['encoder']['path']); refusing to export it as good_disco")
    return None


def write_chunks(src: Path, dst_dir: Path, chunk_bytes: int) -> list[Path]:
    """Split ``src`` into ``dst_dir/<name>.part000, .part001, ...`` (sorted order = byte order)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    with open(src, "rb") as f:
        i = 0
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            p = dst_dir / f"{src.name}.part{i:03d}"
            p.write_bytes(block)
            parts.append(p)
            i += 1
    if len(parts) > 1000:
        raise SystemExit("more than 1000 chunks; increase --encoder-chunk-mb")
    return parts


def export_slot(name: str, run_dir: Path, out: Path, notes: dict[str, Any]) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise SystemExit(f"slot {name}: run dir {run_dir} does not exist")
    head_src = run_dir / "head.pt"
    if not head_src.is_file():
        raise SystemExit(f"slot {name}: {head_src} not found (src/run.py writes it; see ARCHITECTURE.md)")
    blob = torch.load(head_src, map_location="cpu", weights_only=True)
    kind, feature = head_meta_from_run(run_dir, blob)
    head_name = f"head_{name}.pt"
    shutil.copyfile(head_src, out / head_name)

    enc_src = resolve_encoder_file(run_dir)
    if enc_src is not None:
        enc_blob = torch.load(enc_src, map_location="cpu", weights_only=True)
        arch = dict(enc_blob["arch"])
        if "num_leads" not in arch and "num_leads" in enc_blob:  # save_encoder keeps it beside 'arch'
            arch["num_leads"] = int(enc_blob["num_leads"])
        enc_sha = sha256(enc_src)
        # One encoder file per distinct checkpoint; slots sharing a checkpoint share the file.
        enc_name = notes.setdefault("_enc_files", {}).get(enc_sha)
        if enc_name is None:
            enc_name = "encoder.pt" if not notes["_enc_files"] else f"encoder_{name}.pt"
            chunk_mb = float(notes.get("_encoder_chunk_mb") or 0)
            if chunk_mb > 0:  # a directory of byte chunks (git hosts refuse files over 100 MB)
                enc_name = enc_name[: -len(".pt")] + "_chunks"
                write_chunks(enc_src, out / enc_name, max(1, int(chunk_mb * (1 << 20))))
            else:
                shutil.copyfile(enc_src, out / enc_name)
            notes["_enc_files"][enc_sha] = enc_name
        encoder = enc_name
    else:
        encoder, arch = "good_disco", dict(ANCHOR_ENCODER_ARCH)

    spec = blob.get("spec") if isinstance(blob, dict) else None
    demographics = bool(spec.get("demographics", False)) if isinstance(spec, dict) else False
    rhythm = bool(spec.get("rhythm", False)) if isinstance(spec, dict) else False
    erase = str(spec.get("erase", "none")) if isinstance(spec, dict) else "none"
    slot = {"name": name, "encoder": encoder, "encoder_arch": arch, "head": head_name,
            "head_kind": kind, "feature": feature, "preproc": "anchor_v1", "demographics": demographics,
            **({"rhythm": True} if rhythm else {}),
            **({"erase": erase} if erase != "none" else {}),  # S4C H3; absent = no eraser (every earlier folder)
            "source": {"run_dir": str(run_dir), "head_sha256": sha256(head_src),
                       "encoder_file": str(enc_src) if enc_src is not None else None,
                       "encoder_sha256": sha256(enc_src) if enc_src is not None else None}}
    run_json = run_dir / "run.json"
    if run_json.is_file():
        with open(run_json) as f:
            try:
                slot["source"]["run"] = json.load(f)
            except json.JSONDecodeError:
                pass
    return slot


def build_smoke_folder(out: Path, tiny: bool, seed: int, binarization: dict[str, Any],
                       slot_names: list[str]) -> dict[str, Any]:
    torch.manual_seed(seed)
    if tiny:
        arch = dict(TINY_ENCODER_ARCH)
        enc = build_st_mem(arch)
        torch.save({"arch": arch, "state_dict": enc.state_dict()}, out / "encoder.pt")
        encoder = "encoder.pt"
    else:
        arch, encoder = dict(ANCHOR_ENCODER_ARCH), "good_disco"
    slots = []
    for name in slot_names:
        head = EnsembleHead(n_leads=N_LEADS, emb_dim=int(arch["embed_dim"]), kind="non_linear")
        torch.save({"state_dict": head.state_dict(), "kind": "non_linear", "feature": "cls"}, out / f"head_{name}.pt")
        slots.append({"name": name, "encoder": encoder, "encoder_arch": arch, "head": f"head_{name}.pt",
                      "head_kind": "non_linear", "feature": "cls", "preproc": "anchor_v1",
                      "source": {"smoke": True, "seed": seed, "note": "random head; plumbing test only"}})
    if binarization["kind"] == "top_fraction" and "threshold_logit" not in binarization:
        binarization = dict(binarization, threshold_logit=0.0,
                            threshold_source={"note": "smoke folder: no training predictions, threshold 0.0"})
    return {"format": MANIFEST_FORMAT, "smoke": True, "slots": slots, "output_slot": slot_names[0],
            "binarization": binarization}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="model folder to write (created; must be empty or --force)")
    ap.add_argument("--slot", action="append", default=[], metavar="NAME=RUN_DIR")
    ap.add_argument("--output-slot", default=None, help="slot whose probability reaches the harness (default: first)")
    ap.add_argument("--binarization", default="top_fraction:0.05",
                    help="top_fraction:<f> (threshold from the run's preds_*.parquet) or logit_threshold:<v>")
    ap.add_argument("--threshold-logit", type=float, default=None,
                    help="override the computed top_fraction threshold (logit space)")
    ap.add_argument("--score-space", choices=["logit", "prob"], default="logit",
                    help="what the 'score' column in preds_*.parquet holds (default logit)")
    ap.add_argument("--from-anchor", action="store_true", help="smoke folder: anchor encoder + random heads")
    ap.add_argument("--tiny-encoder", action="store_true", help="with --from-anchor: random tiny ST_MEM (tests)")
    ap.add_argument("--smoke-slots", default="final", help="with --from-anchor: comma-separated slot names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder-chunk-mb", type=float, default=0.0,
                    help="write a file encoder as a directory of chunks of this many MB (0 = one file); "
                         "a git host refuses single files over 100 MB (D-067)")
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty --out")
    ap.add_argument("--output-spec", default=None, metavar="JSON|@FILE",
                    help="S4C B4 k-slot output combination: {'kind': 'mean_logit', 'slots': [...], 'zmap': 'auto'} | "
                         "{'kind': 'x1_e3', 'slots': [other, m0, m1]} | {'kind': 'affine', 'terms': [...]}; the "
                         "top_fraction threshold is then taken over the combined training-pool scores")
    ap.add_argument("--tta", nargs="?", const=",".join(TTA_CROPS), default=None, metavar="CROPS",
                    help="test-time augmentation (S5.5): average each slot's logit over these crops "
                         f"(comma-separated; bare --tta = {','.join(TTA_CROPS)}). Absent = no 'tta' key.")
    args = ap.parse_args(argv)
    tta = [c.strip() for c in args.tta.split(",") if c.strip()] if args.tta is not None else None

    out: Path = args.out
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"{out} is not empty; pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    binz = parse_binarization(args.binarization)
    if args.threshold_logit is not None and binz["kind"] == "top_fraction":
        binz["threshold_logit"] = float(args.threshold_logit)
        binz["threshold_source"] = {"note": "--threshold-logit override"}

    if args.from_anchor:
        if args.slot:
            raise SystemExit("--from-anchor and --slot are mutually exclusive")
        names = [n.strip() for n in args.smoke_slots.split(",") if n.strip()]
        manifest = build_smoke_folder(out, args.tiny_encoder, args.seed, binz, names)
        if args.output_slot:
            manifest["output_slot"] = args.output_slot
    else:
        if not args.slot:
            raise SystemExit("at least one --slot NAME=RUN_DIR is required (or --from-anchor)")
        notes: dict[str, Any] = {"_encoder_chunk_mb": args.encoder_chunk_mb}
        slots = [export_slot(n, p, out, notes) for n, p in map(parse_slot_arg, args.slot)]
        output_slot = args.output_slot or slots[0]["name"]
        output_obj = None
        if args.output_spec:
            raw = args.output_spec
            spec = json.loads(Path(raw[1:]).read_text() if raw.startswith("@") else raw)
            output_obj, combined, prov = resolve_output(spec, dict(map(parse_slot_arg, args.slot)))
            if binz["kind"] == "top_fraction" and "threshold_logit" not in binz:
                binz["threshold_logit"] = float(np.quantile(combined, 1.0 - binz["fraction"]))
                binz["threshold_source"] = {**prov, "quantile": 1.0 - binz["fraction"], "score_space": "output"}
        if binz["kind"] == "top_fraction" and "threshold_logit" not in binz:
            run_dir = dict(map(parse_slot_arg, args.slot))[output_slot]
            found = threshold_from_preds(run_dir, binz["fraction"], args.score_space)
            if found is None:
                raise SystemExit(f"top_fraction binarization needs preds_*.parquet with a 'score' column in "
                                 f"{run_dir}, or --threshold-logit / --binarization logit_threshold:<v>")
            binz["threshold_logit"], binz["threshold_source"] = found
        manifest = {"format": MANIFEST_FORMAT, "smoke": False, "slots": slots, "output_slot": output_slot,
                    "binarization": binz}
        if output_obj is not None:
            manifest["output"] = output_obj
        if tta is not None:
            src_tta = (slots[[s["name"] for s in slots].index(output_slot)]["source"].get("run") or {}).get("tta")
            if binz["kind"] == "top_fraction" and "threshold_source" in binz \
                    and binz["threshold_source"].get("files") and list(src_tta or []) != tta:
                print(f"WARNING: --tta {tta} but the top_fraction threshold was computed from scores of a run "
                      f"without that TTA (run.json tta={src_tta}); export from results/runs/tta_<run_id> or pass "
                      f"--threshold-logit.", file=sys.stderr)

    if tta is not None:
        manifest["tta"] = tta
    manifest["export"] = {"git_sha": git_sha(), "timestamp": datetime.now(timezone.utc).isoformat(),
                          "argv": sys.argv[1:] if argv is None else argv, "torch": torch.__version__}
    validate_manifest(manifest, out)  # fail here, not on the organisers' machine
    with open(out / MANIFEST_NAME, "w") as f:
        json.dump(manifest, f, indent=2)
    files = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name != MANIFEST_NAME}
    with open(out / "export.json", "w") as f:
        json.dump({"files_sha256": files, "manifest": MANIFEST_NAME}, f, indent=2)

    print(f"wrote {out / MANIFEST_NAME}")
    print(f"  slots: {[s['name'] for s in manifest['slots']]}  output_slot: {manifest['output_slot']}")
    if manifest.get("output"):
        print(f"  output: {manifest['output']}")
    print(f"  binarization: {manifest['binarization']}")
    if manifest.get("tta"):
        print(f"  tta: {manifest['tta']} (mean logit over crops)")
    if manifest.get("smoke"):
        print("  SMOKE folder (random heads) -- plumbing test only, never submit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
