#!/usr/bin/env bash
# Move a running own-encoder pretraining (D-048) onto other GPUs without losing
# work: wait for its next checkpoint, stop it, record the finished segment,
# resume with torchrun on GPUS. For runs started before the STOP-file feature.
#   scripts/jobs/own_encoder_migrate.sh RUN_ID CONFIG SEED GPUS [extra launcher args]
set -uo pipefail
RID="$1"; CONFIG="$2"; SEED="$3"; GPUS="$4"; shift 4
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
RUN="results/runs/$RID"
last=$(ls "$RUN"/ckpt/encoder_e*.pt 2>/dev/null | sed 's/.*encoder_e0*\([0-9]*\).pt/\1/' | sort -n | tail -1)
echo "[migrate] $RID: last checkpoint epoch ${last:-0}; waiting for the next one"
until next=$(grep -c . "$RUN/val_log.jsonl") && \
      .venv/bin/python -c "import json,sys;l=[json.loads(x) for x in open('$RUN/val_log.jsonl')];sys.exit(0 if l[-1]['epoch']>${last:-0} else 1)"; do
  sleep 20
done
sleep 5
pkill -TERM -f "pretrain_full --config $CONFIG --seed $SEED" ; sleep 30
pkill -KILL -f "pretrain_full --config $CONFIG --seed $SEED" 2>/dev/null
.venv/bin/python - "$RUN" <<'PY'
import json, sys, time, torch
from pathlib import Path
run = Path(sys.argv[1])
ck = torch.load(run / "ckpt" / "last.pt", map_location="cpu", weights_only=False)
vals = [json.loads(l) for l in (run / "val_log.jsonl").read_text().splitlines()]
v = [x for x in vals if x["epoch"] == ck["epoch"]][-1]
prev = [json.loads(l) for l in (run / "segments.jsonl").read_text().splitlines()] if (run / "segments.jsonl").exists() else []
start = prev[-1]["end_epoch"] if prev else 0
seg = {"start_epoch": start, "end_epoch": int(ck["epoch"]), "end_step": int(ck["step"]), "world_size": 1,
       "train_seconds": v["wall_s"], "gpu_hours": v["wall_s"] / 3600.0, "stopped": True,
       "note": "segment closed by own_encoder_migrate.sh (process stopped right after this checkpoint); "
               "train_seconds = val_log wall_s at the checkpoint", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
with (run / "segments.jsonl").open("a") as fh:
    fh.write(json.dumps(seg) + "\n")
print("[migrate] segment", seg)
PY
setsid nohup scripts/jobs/own_encoder_pretrain.sh "$GPUS" "$CONFIG" "$SEED" "$@" > /dev/null 2>&1 &
echo "[migrate] relaunched $RID on GPUs $GPUS"
