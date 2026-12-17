#!/usr/bin/env bash
# Dry run of the Challenge container under the organisers' unmodified harness
# (PLAN.md S7.4). Builds the image, runs run_model.py inside it with NO
# network, checks every output, scores against public labels.
#
# This script NEVER submits anything. Submission is a human action (project rules
# constraint 1). It does not push, tag for a registry, or contact any remote.
#
# Usage:
#   scripts/container/dry_run.sh --data <wfdb dir> --model <model folder> [--out <dir>]
#                                [--cpu] [--timing] [--limit N] [--no-build] [--tag TAG]
#
#   --data      folder of WFDB records (e.g. data/wfdb/samitrop); mounted read-only
#   --model     journal model folder from scripts/container/export_model.py
#   --out       where outputs go (default: a fresh dir under /tmp)
#   --cpu       run without --gpus all (CPU inference; timing not representative)
#   --timing    time the run; also time a second, 1-record run so image start-up and model
#               load are reported apart from per-record throughput; extrapolate the
#               throughput to the ~81,000-record test set
#   --limit N   copy only the first N records into a temporary data dir first
#   --no-build  reuse an existing image instead of building
#   --tag       image tag (default: swissbeatsnet-journal:<git sha>)
#
# Exit status is non-zero if the build, the run, or the output check fails. A
# failed output check does not skip evaluate_model.py or timing.json: the check
# status is carried to the end so a failed dry run still leaves its evidence.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python

DATA=""; MODEL=""; OUT=""; CPU=0; TIMING=0; LIMIT=""; BUILD=1; TAG=""
TEST_SET_SIZE="${TEST_SET_SIZE:-81000}"
while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA="$2"; shift 2;;
    --model) MODEL="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --cpu) CPU=1; shift;;
    --timing) TIMING=1; shift;;
    --limit) LIMIT="$2"; shift 2;;
    --no-build) BUILD=0; shift;;
    --tag) TAG="$2"; shift 2;;
    -h|--help) sed -n '2,25p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$DATA" ] && [ -n "$MODEL" ] || { echo "--data and --model are required" >&2; exit 2; }
DATA="$(cd "$DATA" && pwd)"
MODEL="$(cd "$MODEL" && pwd)"
[ -f "$MODEL/journal_manifest.json" ] || { echo "$MODEL has no journal_manifest.json" >&2; exit 2; }

GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)"
TAG="${TAG:-swissbeatsnet-journal:${GIT_SHA}}"
OUT="${OUT:-$(mktemp -d /tmp/sbn_dry_run.XXXXXX)}"
mkdir -p "$OUT/test_outputs" "$OUT/extra"

# Optional subset: copy (not symlink -- symlinks do not resolve inside the bind mount).
if [ -n "$LIMIT" ]; then
  SUBSET="$OUT/test_data"
  mkdir -p "$SUBSET"
  (cd "$DATA" && find . -name '*.hea' | sort | head -n "$LIMIT" | sed 's/\.hea$//') | while read -r rec; do
    mkdir -p "$SUBSET/$(dirname "$rec")"
    cp "$DATA/$rec.hea" "$SUBSET/$rec.hea"
    [ -f "$DATA/$rec.dat" ] && cp "$DATA/$rec.dat" "$SUBSET/$rec.dat" || true
  done
  DATA="$SUBSET"
fi
N_RECORDS="$(find "$DATA" -name '*.hea' | wc -l)"
echo "== dry run: image=$TAG data=$DATA ($N_RECORDS records) model=$MODEL out=$OUT"

if [ "$BUILD" = 1 ]; then
  echo "== docker build"
  (cd "$REPO_ROOT" && docker build -t "$TAG" .)
fi

GPU_FLAG="--gpus all"
[ "$CPU" = 1 ] && GPU_FLAG=""
# Run as the invoking user so $OUT is not left root-owned.
USER_FLAG="--user $(id -u):$(id -g)"

# The organisers' invocation, verbatim, with no network. SBN_EXTRA_OUTPUT_DIR is
# set only here, for our own inspection; it is never set on the organisers' side.
# $1 = data dir, $2 = outputs dir, $3 = extra dir. Prints wall seconds on stdout.
run_container() {
  local data="$1" outputs="$2" extra="$3" t0 t1
  t0=$(date +%s.%N)
  # shellcheck disable=SC2086
  docker run --rm --network none $GPU_FLAG $USER_FLAG \
    -e SBN_EXTRA_OUTPUT_DIR=/challenge/extra \
    -v "$data":/challenge/test_data:ro \
    -v "$MODEL":/challenge/model:ro \
    -v "$outputs":/challenge/test_outputs \
    -v "$extra":/challenge/extra \
    "$TAG" python run_model.py -d test_data -m model -o test_outputs -v >&2
  t1=$(date +%s.%N)
  "$PYTHON" -c "print(f'{$t1 - $t0:.3f}')"
}

echo "== docker run (no network)"
WALL="$(run_container "$DATA" "$OUT/test_outputs" "$OUT/extra")"

echo "== check outputs"
CHECK_RC=0
(cd "$REPO_ROOT" && "$PYTHON" -m scripts.container.check_outputs -d "$DATA" -o "$OUT/test_outputs" \
    --extra "$OUT/extra" --score | tee "$OUT/check_outputs.json") || CHECK_RC=$?
[ "$CHECK_RC" = 0 ] || echo "== check outputs FAILED (rc=$CHECK_RC); continuing to collect evidence" >&2

echo "== official evaluate_model.py (Challenge score only)"
echo "WARNING: evaluate_model.py imports helper_code_patched, whose compute_auc returns 0;" >&2
echo "         its AUROC/AUPRC columns are stubs. Use the check_outputs.json numbers (src.eval.metrics)." >&2
(cd "$REPO_ROOT" && "$PYTHON" evaluate_model.py -d "$DATA" -o "$OUT/test_outputs" -s "$OUT/scores.csv" || true)

if [ "$TIMING" = 1 ]; then
  # A second run over a single record measures image start-up + model load
  # (good_disco is ~30 s cold); the difference is the per-record cost.
  ONE="$OUT/timing_one_record"
  mkdir -p "$ONE/test_data" "$ONE/test_outputs" "$ONE/extra"
  FIRST_HEA="$(find "$DATA" -name '*.hea' | sort | head -n 1)"
  cp "$FIRST_HEA" "$ONE/test_data/"
  [ -f "${FIRST_HEA%.hea}.dat" ] && cp "${FIRST_HEA%.hea}.dat" "$ONE/test_data/" || true
  echo "== docker run, 1 record (start-up + model load)"
  LOAD_S="$(run_container "$ONE/test_data" "$ONE/test_outputs" "$ONE/extra")"
  "$PYTHON" - "$WALL" "$LOAD_S" "$N_RECORDS" "$TEST_SET_SIZE" "$CPU" <<'PY' | tee "$OUT/timing.json"
import json, sys
wall, load, n, test_n, cpu = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
per_record = max(wall - load, 0.0) / max(n - 1, 1)
rps = 1.0 / per_record if per_record > 0 else float("inf")
print(json.dumps({
    "wall_s_full_run": round(wall, 1), "n_records": n,
    "startup_and_load_s": round(load, 1), "startup_and_load_note": "one-record run: image start-up + model load (+1 record)",
    "per_record_s": round(per_record, 4), "records_per_s": round(rps, 3),
    "extrapolated_hours_for_test_set": round(load / 3600 + test_n * per_record / 3600, 2),
    "test_set_size": test_n, "cpu": cpu,
}))
PY
fi
echo "== done: $OUT (check_outputs rc=$CHECK_RC)"
exit "$CHECK_RC"
