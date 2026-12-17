#!/usr/bin/env bash
# Launch (or resume) one S4 own-encoder pretraining run (D-048) with torchrun.
#   scripts/jobs/own_encoder_pretrain.sh GPUS CONFIG SEED [extra args for src.objectives.pretrain_full]
#   e.g. scripts/jobs/own_encoder_pretrain.sh 6 configs/own_encoder/cpilot_mse.yaml 0 --outer-fold 0
# Resumes automatically when the run directory already holds ckpt/last.pt.
# Writes <log>.done (exit code) when the process ends, for wake-up loops.
set -uo pipefail
GPUS="$1"; CONFIG="$2"; SEED="$3"; shift 3
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
NAME=$(basename "$CONFIG" .yaml)
LOGDIR="$ROOT/logs/jobs/own_encoder"
mkdir -p "$LOGDIR" /tmp/sbn_cache_own_${USER}/triton /tmp/sbn_cache_own_${USER}/inductor
RID=$(.venv/bin/python -c "
import sys; from src.objectives import pretrain as P
a=sys.argv[1:]; kw={}
if '--outer-fold' in a: kw['outer_fold']=int(a[a.index('--outer-fold')+1])
if '--run-id' in a: kw['run_id']=a[a.index('--run-id')+1]
c=P.load_config('$CONFIG', seed=$SEED, **kw); print(c.run_id or c.default_run_id())" "$@")
# one log (and .done marker) per run id: several folds share a config
LOG="$LOGDIR/pretrain_${RID}.log"
# 2026-10-02 and 2026-10-05: jobs died on "Disk quota exceeded" on the user
# volume although df showed hundreds of GB free (ZFS snapshots count against the
# quota). So: (1) checkpoints never go to the user volume -- results/runs/<run>/ckpt
# is a symlink to the checkpoint store; (2) before launching, real writes are
# probed with fsync: 2 GB on the checkpoint store, 64 MB in the run folder
# (64 MB only: on the user volume every byte written is kept by snapshots).
# Author rule 2026-10-06: the user volume must not grow. A new run folder lives in
# the bulk store (scratch unless it has < 300 GB free, then shared) behind
# results/runs/<run_id>; an older run folder on the user volume gets its final
# encoder.pt there (symlink created now, before the run writes it).
BULK_CKPT=$(.venv/bin/python -c "import sys; from scripts.experiments.own_encoder_queue import prepare_pretrain_run as p; print(p(sys.argv[1]))" "$RID")
CKPT_STORE=${CKPT_STORE:-$BULK_CKPT}
RUNDIR="$ROOT/results/runs/$RID"
mkdir -p "$RUNDIR"
if [ -d "$RUNDIR/ckpt" ] && [ ! -L "$RUNDIR/ckpt" ]; then
  mkdir -p "$CKPT_STORE/$RID"
  cp -p "$RUNDIR/ckpt/"* "$CKPT_STORE/$RID/" && mv "$RUNDIR/ckpt" "$RUNDIR/ckpt.old" && rm -rf "$RUNDIR/ckpt.old"
fi
if [ ! -L "$RUNDIR/ckpt" ]; then mkdir -p "$CKPT_STORE/$RID"; ln -s "$CKPT_STORE/$RID" "$RUNDIR/ckpt"; fi
CKPT_REAL=$(readlink -f "$RUNDIR/ckpt"); mkdir -p "$CKPT_REAL"
probe() {  # dir MB
  local f="$1/.write_probe_$$"
  if ! dd if=/dev/urandom of="$f" bs=1M count="$2" conv=fsync status=none 2>>"$LOG"; then rm -f "$f"; return 1; fi
  rm -f "$f"
}
if ! probe "$CKPT_REAL" 2048 || ! probe "$(readlink -f "$RUNDIR")" 64; then
  echo "=== $(date -Is) refusing to launch: write probe failed (quota?)" >> "$LOG"
  echo 3 > "$LOG.done"; exit 3
fi
RESUME=""
if [ -f "$ROOT/results/runs/$RID/ckpt/last.pt" ]; then RESUME="--resume"; fi
export CUDA_VISIBLE_DEVICES="$GPUS" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
       TRITON_CACHE_DIR=/tmp/sbn_cache_own_${USER}/triton \
       TORCHINDUCTOR_CACHE_DIR=/tmp/sbn_cache_own_${USER}/inductor \
       MPLCONFIGDIR=/tmp/mpl_own_$USER
rm -f "$LOG.done"
echo "=== $(date -Is) run=$RID gpus=$GPUS nproc=$NPROC resume='${RESUME}' args=$*" >> "$LOG"
nice -n 5 .venv/bin/torchrun --standalone --nproc_per_node "$NPROC" -m src.objectives.pretrain_full \
    --config "$CONFIG" --seed "$SEED" $RESUME "$@" >> "$LOG" 2>&1
RC=$?
echo "$RC" > "$LOG.done"
echo "=== $(date -Is) exit $RC" >> "$LOG"
exit $RC
