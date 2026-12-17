#!/usr/bin/env bash
# Download ONE CODE-15% part from Zenodo, verify md5 against the Zenodo API
# value (data/manifests/code15_zenodo_md5.json), move into place only on match.
# Resumable (curl -C -). See DECISIONS.md D-015.
set -u
p="$1"
cd "$(dirname "$0")/../.."
DEST=data/raw/code15_redownload
MD5JSON=data/manifests/code15_zenodo_md5.json
mkdir -p "$DEST" logs
url="https://zenodo.org/records/4916206/files/${p}?download=1"
want=$(python3 -c "import json;print(json.load(open('$MD5JSON')).get('$p',''))")
for attempt in 1 2 3 4 5; do
  echo "[$(date +%H:%M:%S)] $p attempt $attempt (want md5 $want)"
  curl -sS -L --fail --retry 5 --retry-delay 10 -C - -o "$DEST/$p.part" "$url" 2>>"logs/redownload_${p}.err"
  got=$(md5sum "$DEST/$p.part" | cut -d' ' -f1)
  if [ -n "$want" ] && [ "$got" = "$want" ]; then
    mv "$DEST/$p.part" "$DEST/$p"; echo "[$(date +%H:%M:%S)] $p OK md5=$got"; exit 0
  fi
  echo "[$(date +%H:%M:%S)] $p md5 mismatch got=$got want=$want; retrying from scratch"; rm -f "$DEST/$p.part"
done
echo "[$(date +%H:%M:%S)] $p FAILED after retries"; exit 1
