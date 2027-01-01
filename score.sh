#!/bin/bash
# usage: ./score.sh [predictor.c] [matches.txt]
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
src="${1:-$dir/predictor.c}"
data="${2:-dev.txt}"
if [ ! -f "$src" ]; then
  echo "error: predictor source not found: $src" >&2
  exit 1
fi
if [ ! -f "$data" ]; then
  echo "error: matches file not found: $data" >&2
  exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CC:-gcc}" -O2 -Wall -o "$tmp/harness" "$dir/harness.c" "$src" -lm
"$tmp/harness" "$data"
echo "bytes=$(wc -c < "$src" | tr -d ' ')"
