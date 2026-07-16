#!/bin/bash
# actionlabel campaign main grid (design frozen 2026-07-16). Run from the
# worktree root. 5 sequential invocations, single shared TSV, --resume so a
# restart skips completed (arm,h,c,fold) rows.
set -e
cd "$(dirname "$0")"
OUT=autoresearch/btcusdt_1min_gbdt_actionlabel/results.tsv
run() {
  uv run python tools/feature_diagnostics/gbdt_3class_probe.py \
    --arms W0 --horizons 1,5,30,60 --hier-metrics --posctrl-strict \
    --resume --out "$OUT" "$@"
}
echo "=== INV1 4CV3 $(date) ==="
run --pv v3 --label-form 4c --thresholds 5,10,20
echo "=== INV2 5CV3 $(date) ==="
run --pv v3 --label-form 5c --thresholds 5,10,20
echo "=== INV3 4CV5 $(date) ==="
run --pv v5 --label-form 4c --thresholds 10
echo "=== INV4 5CV5 $(date) ==="
run --pv v5 --label-form 5c --thresholds 10
echo "=== INV5 3CV3-backfill $(date) ==="
run --pv v3 --label-form 3c --thresholds 20
echo "=== ALL-DONE $(date) ==="
wc -l "$OUT"
