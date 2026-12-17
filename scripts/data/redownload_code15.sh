#!/usr/bin/env bash
# Re-download the corrupt CODE-15% parts (D-015), 4 at a time, each verified.
cd "$(dirname "$0")/../.."
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'scripts/data/redownload_one.sh {} > logs/redownload_{}.log 2>&1'
echo "all done"
