#!/usr/bin/env bash
# S0.1 (restated, D-013): the anchor's head fit on every reporting fold, three
# seeds, through src.run. Five jobs in parallel across GPUs 0-4. Skips runs
# that already have run.json. Usage: nohup scripts/stage0_rebaseline.sh > logs/stage0_rebaseline.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER
mkdir -p logs/runs
jobs_list=()
for k in 0 1 2 3 4; do for s in 0 1 2; do jobs_list+=("$k $s"); done; done
printf '%s\n' "${jobs_list[@]}" | xargs -P 5 -L 1 bash -c '
  k=$0; s=$1; gpu=$((k % 5)); rid=anchor_rebaseline_f${k}_s${s}
  if [ -f results/runs/$rid/run.json ]; then echo "[skip] $rid"; exit 0; fi
  echo "[$(date +%H:%M:%S)] start $rid on gpu $gpu"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 .venv/bin/python -m src.run --config configs/anchor_rebaseline.yaml \
      --seed $s --outer-fold $k --device cuda:0 --quiet > logs/runs/$rid.log 2>&1
  rc=$?; echo "[$(date +%H:%M:%S)] end $rid rc=$rc"; exit $rc'
echo "stage0 rebaseline finished"
