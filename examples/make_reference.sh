#!/usr/bin/env bash
# Build a reference directory once per genome.
#
#   bash examples/make_reference.sh hg38 genome.fa genes.gtf /refs/hg38 [blacklist.bed] [motifs.jaspar]
#
# The directory then holds the chromap index, TSS and gene tables made from the
# GTF, chromosome sizes, and (when given) the blacklist and the motif file; a
# run names it with `--reference /refs/hg38` or reference.path.
#
# A blacklist is strongly recommended: without one, mitochondrial-like regions
# of the nuclear genome (e.g. chr1:629,000-635,000 in hg38) are called as peaks
# and can appear as the only "spatially variable" features of a sample.
set -euo pipefail
if [[ $# -lt 4 ]]; then sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 1; fi
GENOME="$1"; FASTA="$2"; GTF="$3"; OUT="$4"; BLACKLIST="${5:-}"; MOTIFS="${6:-}"

ARGS=(--genome "$GENOME" --fasta "$FASTA" --gtf "$GTF" --outdir "$OUT")
[[ -n "$BLACKLIST" ]] && ARGS+=(--blacklist "$BLACKLIST")
[[ -n "$MOTIFS" ]] && ARGS+=(--motifs "$MOTIFS")
case "$GENOME" in hg*|GRCh*) ARGS+=(--genome-size hs) ;; mm*|GRCm*) ARGS+=(--genome-size mm) ;; esac

spatacflow mkref "${ARGS[@]}"
