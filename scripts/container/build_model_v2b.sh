#!/usr/bin/env bash
# model_v2b build (S4C_IMPROVE.md §4, DECISIONS.md D-087): the S4C final recipe e3_cmens_e1 as a
# three-slot journal model folder.
#   slot e1: the anchor head recipe on E1-final (own_final_mc_mse_per_lead_b1_all_s0: arm M seed 0
#            continued 60 epochs on every training record, configs/own_encoder/final_mc_mse.yaml);
#   slot m0, m1: the anchor head recipe on the MIMIC-only MSE encoders seed 0 and seed 1 (final as
#            they are: they never saw a training record);
#   output: (e1 + [mu0 + sd0 * (z0 + z1) / 2]) / 2, z_i the arm M logits z-scored with each head's
#            in-sample CODE-15% negatives (ensemble_runs.zscore_constants), exported as an affine
#            `output` (form x1_e3); threshold = 95th percentile of the combined in-sample scores.
# Steps: encoders -> E1-final features -> fit_final x3 (all folds, seed 0) -> offline combined
# scores -> export into model_v2b/ (a symlink to shared derived storage; model/ and model_v2/
# untouched) -> pins -> verify -> offline equivalence -> organiser flows on 200 public records (CPU).
# Builds nothing docker-side, tags nothing, pushes nothing, submits nothing. Each step is skipped
# when its output is already complete.
#   GPU=0 scripts/container/build_model_v2b.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
E1=${E1:-own_final_mc_mse_per_lead_b1_all_s0}
M0=own_m_mse_per_lead_b1_ext_s0
M1=own_m_mse_per_lead_b1_ext_s1
FIT_E1=${FIT_E1:-results/final/own_final_mc_allfolds_s0}
FIT_M0=${FIT_M0:-results/final/own_final_m_s0_allfolds_s0}
FIT_M1=${FIT_M1:-results/final/own_final_m_s1_allfolds_s0}
COMBINED=${COMBINED:-results/final/model_v2b_output_s0}
OUT=${OUT:-model_v2b}
SHARED=data/derived/swissbeatsnet_250hz
STORE=${STORE:-$SHARED/model_v2b}
PINS=${PINS:-configs/registered_model_pins_v2b.json}
FLOWS_DIR=${FLOWS_DIR:-/tmp/sbn_flows_v2b_$USER}
GPU=${GPU:-0}
PY=.venv/bin/python
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
say() { echo "[build_model_v2b $(date -Is)] $*"; }
SLOTS=(--slot "e1=$FIT_E1" --slot "m0=$FIT_M0" --slot "m1=$FIT_M1")

say "1/9 encoders"
test -f "results/runs/$E1/run.json" && test -f "results/runs/$E1/encoder.pt" || { say "E1-final not finished"; exit 2; }
for M in $M0 $M1; do test -f "results/runs/$M/encoder.pt" || { say "$M encoder missing"; exit 2; }; done

say "2/9 E1-final features (all 366,185 records; shared derived storage)"
FEAT=$($PY -c "from scripts.experiments.own_encoder_queue import link_features as l, SHARED_ROOT as S; print(l('$E1', S / 'features'))")
if ! $PY -c "import json,sys; sys.exit(0 if json.load(open('$FEAT/meta.json')).get('complete') else 1)" 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=$GPU nice -n 5 $PY -m src.data.features --encoder-id "$E1" \
      --encoder-ckpt "results/runs/$E1/encoder.pt" --signals data/cache/signals_250hz.f32 \
      --device cuda:0 --out-dir "$FEAT"
fi

say "3/9 fit_final (anchor head recipe, all folds, seed 0) x3"
for pair in "$E1:$FIT_E1" "$M0:$FIT_M0" "$M1:$FIT_M1"; do
  RID=${pair%%:*}; FIT=${pair#*:}
  if [ ! -f "$FIT/run.json" ]; then
    CUDA_VISIBLE_DEVICES=$GPU nice -n 5 $PY -m scripts.container.fit_final \
        --config "configs/own_encoder_heads/${RID}_final.yaml" --seed 0 --device cuda:0 --out "$FIT"
  fi
done

say "4/9 offline combined in-sample output scores (ensemble_runs.combine, x1_e3)"
$PY -m scripts.container.check_kslot_model combined --special x1_e3 "${SLOTS[@]}" --out "$COMBINED" | tail -n 4

say "5/9 export into $OUT (-> $STORE)"
if [ ! -f "$OUT/journal_manifest.json" ]; then
  if [ ! -e "$OUT" ]; then mkdir -p "$STORE"; ln -s "$STORE" "$OUT"; fi
  if [ -n "$(ls -A "$OUT/")" ]; then say "$OUT exists and is not empty; refusing"; exit 3; fi
  $PY -m scripts.container.export_model --out "$OUT" "${SLOTS[@]}" --output-slot e1 \
      --output-spec '{"kind": "x1_e3", "slots": ["e1", "m0", "m1"]}' \
      --binarization top_fraction:0.05 --encoder-chunk-mb 48
fi

say "6/9 pins -> $PINS"
$PY - "$OUT" "$PINS" "$E1,$M0,$M1" "$FIT_E1,$FIT_M0,$FIT_M1" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
out, pins = Path(sys.argv[1]), Path(sys.argv[2])
rids, fits = sys.argv[3].split(","), [Path(p) for p in sys.argv[4].split(",")]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
man = json.loads((out / "journal_manifest.json").read_text())
enc = {}
for slot, rid, fit in zip(("e1", "m0", "m1"), rids, fits):
    run = json.loads((Path("results/runs") / rid / "run.json").read_text()) if (Path("results/runs") / rid / "run.json").is_file() else {}
    enc[slot] = {"run_id": rid, "config_sha": run.get("config_sha"),
                 "encoder_pt_sha256": sha(Path("results/runs") / rid / "encoder.pt"),
                 "head_fit": {"dir": str(fit), "config_sha": json.loads((fit / "run.json").read_text())["config_sha"]}}
doc = {
    "what": "sha256 pins of the model_v2b folder (S4C final recipe e3_cmens_e1; S4C_IMPROVE.md §4, D-084/D-085/"
            "D-087; DRAFT until the registration-v2 tag). Every byte the container reads is a pinned file of the "
            "folder (three encoders shipped as chunks), so good_disco_sha256 is null. src/container/submission.py "
            "reads this file when SBN_REGISTERED_PINS points to it.",
    "registration": "docs/journal/REGISTRATION_v2.md (draft; tag registration-v2 pending author review)",
    "folder": "model_v2b",
    "files": files,
    "good_disco_sha256": None,
    "slots": enc,
    "output": man.get("output"),
    "binarization": {k: man["binarization"][k] for k in ("kind", "fraction", "threshold_logit") if k in man["binarization"]},
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
}
pins.write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps({k: doc[k] for k in ("files", "slots", "binarization")}, indent=1))
PY

say "7/9 verify"
SBN_REGISTERED_PINS="$PINS" $PY -m src.container.submission verify "$OUT"

say "8/9 offline equivalence (CPU, 300 public records)"
CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m scripts.container.check_kslot_model equivalence --model "$OUT" \
    "${SLOTS[@]}" --combined "$COMBINED/preds_train_all.parquet" --n 300 --seed 1 \
    --out results/container/model_v2b_equivalence.json

say "9/9 organiser flows (CPU, 200 public records)"
CUDA_VISIBLE_DEVICES= nice -n 10 $PY -m scripts.container.simulate_organiser_flows --out "$FLOWS_DIR" \
    --n-records 200 --registered-dir "$OUT" --pins "$PINS" --preds "$COMBINED/preds_train_all.parquet" \
    --flows c_train_run,c_run_only,folder_run_only
say "BUILD_V2B_DONE"
