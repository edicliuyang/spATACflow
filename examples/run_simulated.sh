#!/usr/bin/env bash
# A complete run on a small simulated sample: no data and no reference needed.
#
#   bash examples/run_simulated.sh [workdir]          (about a minute)
#   bash examples/run_simulated.sh [workdir] --fastq  (from reads; needs chromap, a few minutes)
#
# `spatacflow simulate` writes a 24 x 24 array with four tissue domains, two
# depleted channels and some barcode leakage, the truth tables to check a
# result against, and the run configuration; `spatacflow run` then goes from
# the fragments (or, with --fastq, from the reads) to the interactive report.
set -euo pipefail
WORK="${1:-spatacflow_example}"
MODE="${2:-}"

SIM=(--rows 24 --cols 24 --domains 4 --mean-fragments 3000 --depleted 2 --leakage 0.03 --seed 1)
if [[ "$MODE" == "--fastq" ]]; then SIM+=(--fastq); fi

spatacflow simulate --outdir "$WORK" "${SIM[@]}"
spatacflow run --config "$WORK/config.yaml" --dry-run      # inputs checked, stages listed
spatacflow run --config "$WORK/config.yaml"
spatacflow status --outdir "$WORK/results"

echo
echo "report:  $WORK/results/outs/web_summary.html"
echo "truth:   $WORK/truth/   (spots.tsv, peaks.tsv, channels.tsv)"
echo
echo "Try next (each reuses what is already computed):"
echo "  spatacflow qc      --outdir $WORK/results --min-fragments 500      # only the flags are redone"
echo "  spatacflow analyze --outdir $WORK/results --spatial-weight 0       # domains from chromatin alone"
echo "  spatacflow report  --outdir $WORK/results"
