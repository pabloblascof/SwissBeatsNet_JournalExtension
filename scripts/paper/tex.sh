#!/usr/bin/env bash
# Compile a LaTeX file with the local tectonic engine (this host has no system LaTeX).
#
# Usage:
#   scripts/paper/tex.sh [--outdir DIR] [--png] [--keep] [--quiet] FILE.tex [-- EXTRA_TECTONIC_ARGS...]
#
# What it does:
#   * Compiles FILE.tex in place (tectonic reads the source directory: \input{tables/...}, figures,
#     refs.bib), writes every product into a temporary build directory, then copies FILE's PDF to
#     --outdir (default: the directory of FILE.tex). Nothing else is written into the repository.
#   * Diagrams: a standalone TikZ source, e.g. scripts/paper/diagrams/<name>.tex, compiled with
#     `--outdir paper/figures --png` gives paper/figures/<name>.pdf (vector) and <name>.png
#     (300-dpi preview, pdftoppm).
#   * The manuscript body check: any file with \documentclass{iopjournal} (paper/main.tex) is
#     compiled with paper/iopjournal-stub.cls offered *as* iopjournal.cls from a temporary search
#     path (tectonic -Z search-path). No file named iopjournal.cls is ever created in the
#     repository (project rules: it would shadow the real class on Overleaf). The stub's layout is not
#     IOP's and that PDF is NOT submittable; paper/main.pdf is git-ignored.
#
# Environment:
#   TECTONIC        engine binary   (default /tmp/sbn_tectonic/tectonic)
#   TECTONIC_CACHE  bundle cache    (default /tmp/sbn_tectonic/cache; exported as XDG_CACHE_HOME
#                                    for the tectonic process only)
#
# Exit status: tectonic's, or 2 for a usage / setup error.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TECTONIC="${TECTONIC:-/tmp/sbn_tectonic/tectonic}"
TECTONIC_CACHE="${TECTONIC_CACHE:-/tmp/sbn_tectonic/cache}"
STUB="${REPO_ROOT}/paper/iopjournal-stub.cls"

usage() { sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

outdir=""
png=0
keep=0
quiet=0
src=""
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --outdir) outdir="${2:?--outdir needs a directory}"; shift 2 ;;
    --outdir=*) outdir="${1#*=}"; shift ;;
    --png) png=1; shift ;;
    --keep) keep=1; shift ;;
    --quiet) quiet=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; extra=("$@"); break ;;
    -*) echo "tex.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
    *) [[ -z "$src" ]] || { echo "tex.sh: one .tex file at a time" >&2; exit 2; }; src="$1"; shift ;;
  esac
done

[[ -n "$src" ]] || { usage >&2; exit 2; }
[[ -f "$src" && "$src" == *.tex ]] || { echo "tex.sh: not a .tex file: $src" >&2; exit 2; }
[[ -x "$TECTONIC" ]] || {
  echo "tex.sh: tectonic not found at $TECTONIC (set TECTONIC=/path/to/tectonic)" >&2; exit 2; }

src_abs="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
src_dir="$(dirname "$src_abs")"
base="$(basename "$src_abs" .tex)"
dest="${outdir:-$src_dir}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"

build="$(mktemp -d "${TMPDIR:-/tmp}/sbn_tex.XXXXXX")"
cleanup() { if [[ $keep -eq 0 ]]; then rm -rf "$build"; else echo "tex.sh: build kept in $build" >&2; fi; }
trap cleanup EXIT

args=(-X compile --outdir "$build/out" --keep-logs)
mkdir -p "$build/out"

# The manuscript: offer the stub as iopjournal.cls from a temporary search path, never in the repo.
uses_stub=0
if grep -Eq '^[[:space:]]*\\documentclass(\[[^]]*\])?\{iopjournal\}' "$src_abs"; then
  if [[ -f "$src_dir/iopjournal.cls" ]]; then
    echo "tex.sh: WARNING: $src_dir/iopjournal.cls exists. Never commit it (it shadows the real class on Overleaf)." >&2
  else
    [[ -f "$STUB" ]] || { echo "tex.sh: stub class missing: $STUB" >&2; exit 2; }
    mkdir -p "$build/stub"
    cp "$STUB" "$build/stub/iopjournal.cls"
    args+=(-Z "search-path=$build/stub")
    uses_stub=1
  fi
fi

if [[ $quiet -eq 0 ]]; then
  note=""
  [[ $uses_stub -eq 1 ]] && note=" (iopjournal-stub.cls as iopjournal.cls: body check only, NOT submittable)"
  echo "tex.sh: compiling $src_abs$note" >&2
fi

status=0
if [[ $quiet -eq 1 ]]; then
  (cd "$src_dir" && XDG_CACHE_HOME="$TECTONIC_CACHE" "$TECTONIC" "${args[@]}" "${extra[@]}" "$base.tex") \
    >"$build/tectonic.out" 2>&1 || status=$?
  [[ $status -eq 0 ]] || cat "$build/tectonic.out" >&2
else
  (cd "$src_dir" && XDG_CACHE_HOME="$TECTONIC_CACHE" "$TECTONIC" "${args[@]}" "${extra[@]}" "$base.tex") || status=$?
fi

if [[ $status -ne 0 || ! -f "$build/out/$base.pdf" ]]; then
  echo "tex.sh: compilation failed (status $status); log: $build/out/$base.log" >&2
  keep=1
  exit "${status/#0/1}"
fi

cp "$build/out/$base.pdf" "$dest/$base.pdf"
echo "$dest/$base.pdf"
if [[ $png -eq 1 ]]; then
  command -v pdftoppm >/dev/null || { echo "tex.sh: pdftoppm not found; no PNG preview" >&2; exit 0; }
  pdftoppm -png -r 300 -singlefile "$dest/$base.pdf" "$dest/$base"
  echo "$dest/$base.png"
fi

# Belt and braces: the stub must never land in the repository.
if [[ $uses_stub -eq 1 && -e "$src_dir/iopjournal.cls" ]]; then
  echo "tex.sh: ERROR: $src_dir/iopjournal.cls appeared during the build; delete it, never commit it" >&2
  exit 1
fi
