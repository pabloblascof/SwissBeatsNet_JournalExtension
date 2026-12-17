#!/usr/bin/env bash
# Wait until a run_jobs log reports "finished:", then launch the next queue.
# Usage: nohup scripts/jobs/chain.sh <wait_log> <queue.jsonl> <run_jobs args...> > logs/jobs/chain_<name>.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER
wait_log="$1"; queue="$2"; shift 2
until grep -q "finished:" "$wait_log" 2>/dev/null; do sleep 120; done
name=$(basename "$queue" .jsonl)
echo "[$(date +%H:%M:%S)] $wait_log finished; launching $name"
exec .venv/bin/python -m scripts.jobs.run_jobs "$queue" "$@" > "logs/jobs/$name.log" 2>&1
