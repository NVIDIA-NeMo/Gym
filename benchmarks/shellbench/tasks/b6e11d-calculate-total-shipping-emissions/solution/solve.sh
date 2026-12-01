#!/bin/bash
set -euo pipefail

ROOT="${CLAWBENCH_WORKSPACE:-${APP_DIR:-$(pwd)}}"
SOLUTION_DIR="$(cd "$(dirname "$0")" && pwd)"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output}"
mkdir -p "$OUTPUT_DIR"

for src in "$SOLUTION_DIR"/*; do
  base="$(basename "$src")"
  case "$base" in
    solve.sh|solve.py|generate_fixtures.py|expected.json|_spec.json)
      continue
      ;;
  esac
  if [ -f "$src" ]; then
    cp "$src" "$OUTPUT_DIR/$base"
  fi
done

