#!/usr/bin/env bash
# Start from an existing fragment file and tissue calls, e.g. the outputs of an
# earlier spATACflow run or of another pipeline: Modules 3-6 and the report.
#
#   bash examples/run_from_fragments.sh <fragments.tsv.gz> <tissue_positions.csv> <reference_dir> <outdir>
#
# The spot table needs the columns barcode, in_tissue and the array position
# (array_row, array_col).  The reference directory comes from `spatacflow mkref`
# (see examples/make_reference.sh); without a chromap index it still provides
# TSS, genes, chromosome sizes, blacklist and motifs, which is all this needs.
set -euo pipefail
if [[ $# -lt 4 ]]; then sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; fi
FRAGMENTS="$1"; POSITIONS="$2"; REFERENCE="$3"; OUT="$4"

spatacflow run \
    --sample-id "$(basename "$OUT")" \
    --fragments "$FRAGMENTS" --positions "$POSITIONS" \
    --reference "$REFERENCE" \
    --outdir "$OUT" --threads "${THREADS:-8}"
