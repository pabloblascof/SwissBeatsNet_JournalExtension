#!/usr/bin/env bash
# Build the single-slot submission model folder (REGISTRATION.md, D-021, D-024).
#
#   scripts/container/build_submission.sh any_positive|drop_conflicting
#
# 1. fits the anchor recipe on all five folds under the chosen label policy
#    (skipped if results/final/<name> already exists),
# 2. exports it to ./model/ (the folder the organisers' harness receives with -m),
# 3. runs the organisers' unmodified run_model.py on 200 public records and
#    checks every output (plumbing only: these records are training data).
#
# It does NOT build, tag, push or submit a docker image. On a docker-capable
# host, after this script:   docker build -t swissbeatsnet-journal:$(git rev-parse --short HEAD) .
# Submitting is a human action (project constraint 1).
set -euo pipefail
cd "$(dirname "$0")/../.."
policy="${1:?usage: $0 any_positive|drop_conflicting}"
PY=.venv/bin/python
export MPLCONFIGDIR=/tmp/sbn_mpl_$USER
case "$policy" in
  any_positive)      cfg=configs/anchor_rebaseline.yaml ;;
  drop_conflicting)  cfg=configs/sensitivity/anchor_rebaseline_policy_drop_conflicting.yaml ;;
  *) echo "unknown policy $policy" >&2; exit 2 ;;
esac
if [ "$policy" = any_positive ]; then name=anchor_rebaseline_allfolds_s0; else name=anchor_rebaseline_${policy}_allfolds_s0; fi
out=results/final/$name
[ -f "$out/run.json" ] || $PY -m scripts.container.fit_final --config "$cfg" --seed 0 --device cuda:0 --out "$out"

rm -rf model.new
$PY -m scripts.container.export_model --out model.new --slot final="$out" --output-slot final --binarization top_fraction:0.05
cp model/.gitkeep model.new/ 2>/dev/null || true
rm -rf model && mv model.new model
echo "exported $out -> model/ (policy $policy)"

tmp=$(mktemp -d)
mkdir -p "$tmp/data"
for d in samitrop code_15; do
  find "data/wfdb/$d" -maxdepth 1 -name "*.hea" | sort | head -100 | while read h; do cp "$h" "${h%.hea}.dat" "$tmp/data/"; done
done
( cd "$tmp" && "$OLDPWD/$PY" "$OLDPWD/run_model.py" -d data -m "$OLDPWD/model" -o outputs )
$PY -m scripts.container.check_outputs -d "$tmp/data" -o "$tmp/outputs"
rm -rf "$tmp"
echo "model/ ready; sha256 of manifest: $(sha256sum model/journal_manifest.json | cut -d' ' -f1)"
