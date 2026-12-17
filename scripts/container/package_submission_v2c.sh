#!/usr/bin/env bash
# Assemble the organisers' zip for the registered model model_v2c (REGISTRATION_v2.md section 5, D-100).
#
#   scripts/container/package_submission_v2c.sh [--tag registration-v2] [--out DIR]
#
# 1. Exports the tagged commit with `git archive` (tracked files only) and keeps the paths listed in
#    scripts/container/submission_v2c/FILES: the organisers' scripts, team_code.py and the code the container
#    imports. Everything else is left out: paper, docs, results, tests, and the released third-party weights
#    and CSVs in st_mem/ and mm_mae/, which the registered model never reads.
# 2. Materialises model_v2c/ from shared storage (rsync -aL: the repo holds a symlink) and verifies its
#    13 sha256 pins.
# 3. Overlays Dockerfile, README.md, AUTHORS.txt and .dockerignore from scripts/container/submission_v2c/
#    (taken from HEAD, so the tagged code is untouched), writes PROVENANCE.md, and zips the folder.
#
# Output: <out>/swissbeatsnet-chagas/ and <out>/swissbeatsnet-chagas.zip, plus the zip's sha256.
# It does not build, push or submit anything. Submitting is a human action.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$(pwd)"
TAG=registration-v2
OUT=data/scratch/submission_v2c
MODEL_SRC=data/derived/swissbeatsnet_250hz/model_v2c
PINS=configs/registered_model_pins_v2c.json
NAME=swissbeatsnet-chagas
OVERLAY=scripts/container/submission_v2c
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    -h|--help) sed -n '2,17p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
PY="$REPO/.venv/bin/python"; [ -x "$PY" ] || PY=python

TAG_SHA="$(git rev-parse "$TAG^{commit}")"
HEAD_SHA="$(git rev-parse HEAD)"
git diff --quiet HEAD -- "$OVERLAY" || { echo "uncommitted changes in $OVERLAY; commit them first" >&2; exit 1; }

DEST="$OUT/$NAME"
rm -rf "$DEST" "$OUT/$NAME.zip"
mkdir -p "$DEST"

# 1. the tagged code, restricted to the runtime file set
mapfile -t paths < <(grep -vE '^\s*(#|$)' "$OVERLAY/FILES")
git archive "$TAG_SHA" -- "${paths[@]}" | tar -x -C "$DEST"
for p in "${paths[@]}"; do
  [ -e "$DEST/$p" ] || { echo "listed path missing from $TAG: $p" >&2; exit 1; }
done

# 2. the registered model, as real files, checked against the pins of the tagged commit
rsync -aL "$MODEL_SRC/" "$DEST/model_v2c/"
(cd "$DEST" && SBN_REGISTERED_PINS="$PINS" "$PY" -m src.container.submission verify model_v2c) > "$OUT/verify.json"
grep -q '"ok": true' "$OUT/verify.json" || { cat "$OUT/verify.json" >&2; exit 1; }

# 3. overlays from HEAD, provenance, zip
for f in Dockerfile README.md AUTHORS.txt .dockerignore; do
  git show "HEAD:$OVERLAY/$f" > "$DEST/$f"
done
find "$DEST" -name __pycache__ -type d -prune -exec rm -rf {} +
cat > "$DEST/PROVENANCE.md" <<EOF
# Provenance

- Code: commit \`$TAG_SHA\` (tag \`$TAG\`), exported with \`git archive\` and restricted to the runtime file set
  in \`scripts/container/submission_v2c/FILES\` of that repository. Every code file is byte-identical to that
  commit.
- Model: \`model_v2c/\`, the 13 files pinned by sha256 in \`$PINS\`. The Docker build re-verifies them.
- Added from commit \`$HEAD_SHA\`: \`Dockerfile\`, \`README.md\`, \`AUTHORS.txt\`, \`.dockerignore\`
  (\`scripts/container/submission_v2c/\`), and this file.
- Assembled by \`scripts/container/package_submission_v2c.sh\`. File times are set to the tagged commit's time,
  so rebuilding from the same two commits gives the same zip.
EOF
(cd "$OUT" && TZ=UTC find "$NAME" -exec touch -h -d "@$(git -C "$REPO" log -1 --format=%ct "$TAG_SHA")" {} + \
  && find "$NAME" -type f | LC_ALL=C sort | zip -q -X -@ "$NAME.zip")
(cd "$OUT" && sha256sum "$NAME.zip" | tee "$NAME.zip.sha256")
echo "files: $(find "$DEST" -type f | wc -l); folder $(du -sh "$DEST" | cut -f1); zip $(du -h "$OUT/$NAME.zip" | cut -f1)"
