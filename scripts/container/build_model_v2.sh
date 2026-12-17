#!/usr/bin/env bash
# registration-v2 build (DECISIONS.md D-067): the final arm C encoder ->
# feature cache -> fit_final (anchor head recipe, all folds, seed 0) ->
# export_model into model_v2/ (never model/) -> pins -> verify -> organiser
# flows on 200 public records (CPU). Builds nothing docker-side, tags nothing,
# submits nothing. Each step is skipped when its output is already complete.
#   GPU=0 scripts/container/build_model_v2.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RID=${RID:-own_final_c_mse_per_lead_b1_all_s0}
HEAD_CONFIG=${HEAD_CONFIG:-configs/own_encoder_heads/${RID}_final.yaml}
GPU=${GPU:-0}
FIT=${FIT:-results/final/own_final_c_allfolds_s0}
OUT=${OUT:-model_v2}
PINS=${PINS:-configs/registered_model_pins_v2.json}
FLOWS_DIR=${FLOWS_DIR:-/tmp/sbn_flows_v2_$USER}
PY=.venv/bin/python
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
say() { echo "[build_model_v2 $(date -Is)] $*"; }

say "1/7 encoder"
test -f "results/runs/$RID/run.json" && test -f "results/runs/$RID/encoder.pt" || { say "encoder not finished"; exit 2; }

say "2/7 features (all 366,185 records)"
FEAT=$($PY -c "from scripts.experiments.own_encoder_queue import link_features as l; print(l('$RID'))")
if ! $PY -c "import json,sys; sys.exit(0 if json.load(open('$FEAT/meta.json')).get('complete') else 1)" 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=$GPU nice -n 5 $PY -m src.data.features --encoder-id "$RID" \
      --encoder-ckpt "results/runs/$RID/encoder.pt" --signals data/cache/signals_250hz.f32 \
      --device cuda:0 --out-dir "$FEAT"
fi

say "3/7 fit_final"
if [ ! -f "$FIT/run.json" ]; then
  CUDA_VISIBLE_DEVICES=$GPU nice -n 5 $PY -m scripts.container.fit_final \
      --config "$HEAD_CONFIG" --seed 0 --device cuda:0 --out "$FIT"
fi

say "4/7 export into $OUT"
if [ ! -f "$OUT/journal_manifest.json" ]; then
  if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then say "$OUT exists and is not empty; refusing"; exit 3; fi
  $PY -m scripts.container.export_model --out "$OUT" --slot "final=$FIT" --output-slot final \
      --binarization top_fraction:0.05 --encoder-chunk-mb 48
fi

say "5/7 pins -> $PINS"
$PY - "$OUT" "$PINS" "$RID" "$FIT" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out, pins, rid, fit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
run = json.loads((Path("results/runs") / rid / "run.json").read_text())
doc = {
    "what": "sha256 pins of the registration-v2 model folder (D-067, DRAFT until the registration-v2 tag). "
            "Every byte the container reads is a pinned file of the folder (the encoder ships as chunks), so "
            "good_disco_sha256 is null. src/container/submission.py reads this file when "
            "SBN_REGISTERED_PINS points to it.",
    "registration": "docs/journal/REGISTRATION_v2.md (draft; tag registration-v2 pending author review)",
    "folder": str(out),
    "files": files,
    "good_disco_sha256": None,
    "encoder": {"run_id": rid, "config_sha": run["config_sha"],
                "encoder_pt_sha256": sha(Path("results/runs") / rid / "encoder.pt")},
    "head_fit": {"dir": str(fit), "config_sha": json.loads((fit / "run.json").read_text())["config_sha"]},
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
pins.write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps({k: doc[k] for k in ("files", "encoder", "head_fit")}, indent=1))
PY

say "6/7 verify"
SBN_REGISTERED_PINS="$PINS" $PY -m src.container.submission verify "$OUT"

say "7/7 organiser flows (CPU, 200 public records)"
CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m scripts.container.simulate_organiser_flows --out "$FLOWS_DIR" \
    --n-records 200 --registered-dir "$OUT" --pins "$PINS" --preds "$FIT/preds_train_all.parquet" \
    --flows c_train_run,c_run_only,folder_run_only
say "BUILD_V2_DONE"
