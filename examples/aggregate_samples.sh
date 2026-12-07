#!/usr/bin/env bash
# Integrate several finished runs: consensus peaks, joint embedding, optional
# Harmony, and a replicate-level comparison between conditions.
#
#   bash examples/aggregate_samples.sh examples/samples.csv results/integrated
#
# The sample sheet names each run directory and any annotation; the comparison
# is made between samples (pseudobulk per replicate), never between spots.
set -euo pipefail
SHEET="${1:-examples/samples.csv}"; OUT="${2:-results/integrated}"

spatacflow aggregate --samples "$SHEET" --outdir "$OUT" \
    --batch-correction harmony --batch-key sample \
    --condition-key condition --replicate-key donor
