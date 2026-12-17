#!/usr/bin/env bash
# S0.7 -> S0.2 -> caches, in order, with hard stops. Run in the background:
#   nohup scripts/data/build_caches.sh > logs/build_caches.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "1/5 metadata table (PTB-XL presence rule: code_present, D-017)"
$PY -m src.data.metadata --wfdb data/wfdb --source data/raw \
    --ptbxl-db data/raw/ptbxl/ptbxl_database.csv --out data/cache/metadata.parquet \
    --jobs 40 --ptbxl-presence code_present
$PY - <<'PYEOF'
import pandas as pd
m = pd.read_parquet("data/cache/metadata.parquet")
print("rows", len(m)); print(m.source.value_counts().to_string())
exp = {"CODE-15%": 342755, "SaMi-Trop": 1631, "PTB-XL": 21799}
got = m.source.value_counts().to_dict()
assert got == exp, (got, exp)
assert m.record.is_unique and m.patient_key.notna().all()
print("chagas_raw by source:\n", m.groupby("source").chagas_raw.mean().to_string())
PYEOF

if [ -f configs/splits/frozen_splits.json ]; then
  log "2/5 frozen_splits.json already exists -- NOT rebuilt (immutable)"
else
  log "2/5 freezing splits"
  $PY -m src.data.splits --metadata data/cache/metadata.parquet \
      --out configs/splits/frozen_splits.json --force-new-file-i-understand
fi
log "2b/5 split check"
$PY -m src.data.splits --check --metadata data/cache/metadata.parquet --splits configs/splits/frozen_splits.json

log "3/5 attach folds to metadata"
$PY - <<'PYEOF'
from src.data.metadata import load_metadata, attach_splits
from src.data.splits import check_disjoint
m = load_metadata("data/cache/metadata.parquet")
m = attach_splits(m, "configs/splits/frozen_splits.json")
assert (m.outer_fold >= 0).all() and (m.inner_fold >= 0).all(), "unassigned patients"
check_disjoint(m)
m.to_parquet("data/cache/metadata.parquet", index=False)
print(m.groupby(["outer_fold", "source"]).size().unstack().to_string())
PYEOF

log "4/5 signal cache (anchor preprocessing, 250 Hz, [N,2250,12] float32)"
$PY -m src.data.signals --metadata data/cache/metadata.parquet --wfdb data/wfdb \
    --out data/cache/signals_250hz.f32 --jobs 48
ls -la data/cache/ | grep signals
[ -f data/cache/signals_250hz.f32.failed.jsonl ] && { log "failed rows:"; wc -l data/cache/signals_250hz.f32.failed.jsonl; } || log "no failed rows file"

log "5/5 anchor features on GPU"
CUDA_VISIBLE_DEVICES=7 $PY -m src.data.features --encoder-id anchor_good_disco \
    --signals data/cache/signals_250hz.f32 --device cuda:0 --batch-size 256
ls -la data/cache/features/anchor_good_disco/
log "ALL DONE"
