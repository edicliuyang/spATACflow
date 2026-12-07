#!/usr/bin/env python3
"""
Step 3: Generate a fragments TSV from a paired-end BAM.

Each output row: chrom  start  end  barcode  count
  - barcode is extracted from the BAM CB tag (written by chromap)
  - start/end are 0-based genomic coordinates with Tn5 offset applied:
      left  end (forward read): start += 4
      right end (reverse read): end   -= 5
  - fragment boundaries are reconstructed from each read pair using
    template_length: only the leftmost read of each pair is processed
    (template_length > 0) so each fragment is counted exactly once
  - reads below --min-mapq are excluded
  - mitochondrial reads are excluded (chrM for UCSC/GENCODE naming, MT for
    Ensembl naming; override with --exclude-chroms)
  - unpaired / improper-pair reads are excluded
  - output is sorted by (chrom, start, end, barcode) via external Unix sort
    and identical fragment keys are collapsed into one row with a count.

Duplicates
----------
This collapse IS the pipeline's PCR-duplicate removal.  Step 2 runs chromap
with --remove-pcr-duplicates-at-cell-level only; in chromap that flag selects
the level at which duplicates would be removed but does not switch removal on
(--remove-pcr-duplicates does), so the BAM still holds every read pair.  Here,
read pairs with the same barcode and the same shifted start and end become one
fragment row, and column 5 keeps how many read pairs it stands for:

  output_rows_collapsed   unique fragments (rows written)
  effective_fragments     read pairs that passed the filters (sum of column 5)
  duplicate rate          1 - output_rows_collapsed / effective_fragments

With --out-barcode-counts the same two numbers are also written per barcode
(barcode, unique_fragments, read_pairs), which is what the QC steps and any
per-spot saturation estimate need.

The output TSV is written uncompressed; compression is handled by the caller.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pysam

from spatacflow.preprocessing.fragment_counts import write_barcode_counts  # noqa: E402

# Tn5 transposase insertion offsets (standard ATAC-seq correction)
TN5_PLUS  =  4   # forward-strand (left)  end: shift start right by 4 bp
TN5_MINUS = -5   # reverse-strand (right) end: shift end   left  by 5 bp


def iter_fragments(bam_path, exclude_chroms, min_mapq, stats=None, tn5_shift=True,
                   excluded_per_barcode=None):
    """
    Yield fragment tuples from a paired-end BAM file.

    Filters:
      - unmapped, secondary, supplementary reads
      - not properly paired or mate unmapped
      - template_length <= 0  (processes each pair once via leftmost read)
      - mapping_quality < min_mapq
      - chromosomes in exclude_chroms
      - invalid coordinates (end <= start after Tn5 shift)

    Fragment boundaries:
      For the leftmost read of a proper pair (template_length > 0):
        start = reference_start + 4        (left  Tn5 cut, forward end)
        end   = reference_start + template_length - 5  (right Tn5 cut, reverse end)

      This is equivalent to:
        start = R1.reference_start + 4
        end   = R2.reference_end   - 5
      because template_length = R2.reference_end - R1.reference_start.

    Args:
        bam_path:       Path to the position-sorted input BAM file.
        exclude_chroms: Set of chromosome names to skip (e.g. {"chrM"}).
        min_mapq:       Minimum MAPQ required for the leftmost read.

    Yields:
        Tuples of (chrom, start, end, barcode).
    """
    bamfile = pysam.AlignmentFile(bam_path, "rb")
    shift_plus, shift_minus = (TN5_PLUS, TN5_MINUS) if tn5_shift else (0, 0)

    total = 0
    filtered_unpaired = filtered_tlen = 0
    filtered_mapq = filtered_chrom = filtered_invalid = filtered_missing_cb = 0

    try:
        for read in bamfile:
            total += 1

            # Drop unmapped, secondary, supplementary, or improperly paired reads
            if (read.is_unmapped
                    or read.is_secondary
                    or read.is_supplementary
                    or not read.is_proper_pair
                    or read.mate_is_unmapped):
                filtered_unpaired += 1
                continue

            # Process each pair exactly once: via the leftmost read (positive TLEN)
            # The rightmost read (negative TLEN) carries the same fragment info
            if read.template_length <= 0:
                filtered_tlen += 1
                continue

            if read.mapping_quality < min_mapq:
                filtered_mapq += 1
                continue

            chrom = bamfile.get_reference_name(read.reference_id)
            if chrom in exclude_chroms:
                filtered_chrom += 1
                if excluded_per_barcode is not None and read.has_tag("CB"):
                    cb = read.get_tag("CB")
                    excluded_per_barcode[cb] = excluded_per_barcode.get(cb, 0) + 1
                continue

            # Reconstruct fragment with Tn5 shift at both ends:
            #   left  cut: reference_start              + 4
            #   right cut: reference_start + tlen       - 5
            #             = R2.reference_end             - 5
            start = read.reference_start + shift_plus
            end   = read.reference_start + read.template_length + shift_minus

            if start < 0:
                start = 0
            if end <= start:
                filtered_invalid += 1
                continue

            if not read.has_tag("CB"):
                filtered_missing_cb += 1
                continue
            barcode = read.get_tag("CB")

            yield (chrom, start, end, barcode)

    finally:
        bamfile.close()

    # Each pair has one read with tlen>0 (counted) and one with tlen<=0 (filtered_tlen).
    # Fragments attempted = total - filtered_unpaired - filtered_tlen
    pairs_attempted = total - filtered_unpaired - filtered_tlen
    passed = (
        pairs_attempted
        - filtered_mapq
        - filtered_chrom
        - filtered_invalid
        - filtered_missing_cb
    )

    print(
        f"[step3] total_alignments      = {total:,}\n"
        f"[step3] filtered_unpaired     = {filtered_unpaired:,}  "
        f"(unmapped / secondary / supplementary / improper pair)\n"
        f"[step3] skipped_mate_read     = {filtered_tlen:,}  "
        f"(rightmost read of each pair, processed via leftmost)\n"
        f"[step3] filtered_mapq         = {filtered_mapq:,}  "
        f"(MAPQ < {min_mapq})\n"
        f"[step3] filtered_chroms       = {filtered_chrom:,}  "
        f"({', '.join(sorted(exclude_chroms))})\n"
        f"[step3] filtered_invalid_coords = {filtered_invalid:,}\n"
        f"[step3] filtered_missing_cb   = {filtered_missing_cb:,}\n"
        f"[step3] output_fragments      = {passed:,}"
    )

    if stats is not None:
        stats.update({
            "total_alignments":        total,
            "filtered_unpaired":       filtered_unpaired,
            "skipped_mate_read":       filtered_tlen,
            "filtered_mapq":           filtered_mapq,
            "filtered_chroms":         filtered_chrom,
            "filtered_invalid_coords": filtered_invalid,
            "filtered_missing_cb":     filtered_missing_cb,
            "output_fragments":        passed,
            "pairs_attempted":         pairs_attempted,
            "min_mapq":                min_mapq,
            "tn5_shift":               bool(tn5_shift),
            "exclude_chroms":          sorted(exclude_chroms),
        })


# Fragment-length classes used in the per-barcode statistics.
NUCLEOSOME_FREE_MAX = 147
MONONUCLEOSOME_MAX = 294


def write_fragment_stats(path, per_barcode: dict, excluded: dict) -> None:
    """Per-barcode fragment statistics (fragment_stats.tsv).

    read_pairs / unique_fragments count nuclear fragments only; mito_read_pairs
    are the read pairs on the excluded (mitochondrial) contigs, which never
    enter the fragment file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    barcodes = sorted(set(per_barcode) | set(excluded))
    with open(path, "wt", newline="\n") as fh:
        fh.write("barcode\tread_pairs\tunique_fragments\tduplicate_rate\tmito_read_pairs\t"
                 "mito_fraction\tmean_fragment_length\tnucleosome_free_fraction\t"
                 "mononucleosome_fraction\n")
        for bc in barcodes:
            uniq, pairs, len_sum, nfr, mono = per_barcode.get(bc, (0, 0, 0, 0, 0))
            mito = excluded.get(bc, 0)
            dup = f"{1 - uniq / pairs:.6f}" if pairs else "NA"
            mito_frac = f"{mito / (mito + pairs):.6f}" if (mito + pairs) else "NA"
            mean_len = f"{len_sum / uniq:.2f}" if uniq else "NA"
            nfr_frac = f"{nfr / uniq:.6f}" if uniq else "NA"
            mono_frac = f"{mono / uniq:.6f}" if uniq else "NA"
            fh.write(f"{bc}\t{pairs}\t{uniq}\t{dup}\t{mito}\t{mito_frac}\t{mean_len}\t"
                     f"{nfr_frac}\t{mono_frac}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bam", required=True, help="Input BAM file (paired-end, position-sorted)")
    ap.add_argument("--output", required=True, help="Output fragments TSV (plain text)")
    ap.add_argument("--exclude-chroms", default="chrM,MT",
                    help="Comma-separated chromosomes to exclude "
                         "(default: chrM,MT - mitochondrial under UCSC and Ensembl naming)")
    ap.add_argument("--min-mapq", type=int,
                    default=int(os.environ.get("MIN_MAPQ", "30")),
                    help="Minimum MAPQ to retain a read pair (default: 30)")
    ap.add_argument("--no-tn5-shift", dest="tn5_shift", action="store_false",
                    help="Write alignment coordinates without the +4/-5 Tn5 correction")
    ap.add_argument("--out-metrics", default=None, dest="out_metrics",
                    help="Optional path to write the metrics of this step as JSON")
    ap.add_argument("--out-barcode-counts", default=None, dest="out_barcode_counts",
                    help="Optional path to write per-barcode unique fragments and read pairs")
    ap.add_argument("--out-fragment-stats", default=None, dest="out_fragment_stats",
                    help="Optional path to write per-barcode fragment statistics "
                         "(duplication, mitochondrial read pairs, fragment lengths)")
    ap.add_argument("--sort-tmpdir", default=None, help="Directory for sort's temporary files")
    ap.add_argument("--sort-memory", default=None, help="sort -S value, e.g. 4G")
    ap.add_argument("--threads", type=int, default=1, help="Threads for sort")
    args = ap.parse_args(argv)

    exclude = set(c.strip() for c in args.exclude_chroms.split(",") if c.strip())
    print(f"[fragments] BAM: {args.bam}")
    print(f"[fragments] excluded contigs: {', '.join(sorted(exclude)) or 'none'}; "
          f"min MAPQ {args.min_mapq}; Tn5 shift {'on' if args.tn5_shift else 'off'}")

    stats = {}
    collapsed_rows = 0
    effective_fragments = 0
    # barcode -> [unique fragments, read pairs, summed length, <147 bp, 147-294 bp]
    per_barcode = {}
    excluded_per_barcode = {}
    length_hist = [0] * 1001          # unique fragments by length, 1000 = 1000 bp or more

    def emit(key, run_count, out_fh):
        out_fh.write("\t".join((*key, str(run_count))) + "\n")
        length = int(key[2]) - int(key[1])
        length_hist[length if length < 1000 else 1000] += 1
        entry = per_barcode.get(key[3])
        if entry is None:
            entry = per_barcode[key[3]] = [0, 0, 0, 0, 0]
        entry[0] += 1
        entry[1] += run_count
        entry[2] += length
        if length < NUCLEOSOME_FREE_MAX:
            entry[3] += 1
        elif length < MONONUCLEOSOME_MAX:
            entry[4] += 1

    sort_cmd = ["sort", "-k1,1", "-k2,2n", "-k3,3n", "-k4,4"]
    if args.sort_tmpdir:
        Path(args.sort_tmpdir).mkdir(parents=True, exist_ok=True)
        sort_cmd += ["-T", args.sort_tmpdir]
    if args.sort_memory:
        sort_cmd += ["-S", args.sort_memory]
    if args.threads > 1:
        sort_cmd += [f"--parallel={args.threads}"]
    sort_env = dict(os.environ, LC_ALL="C")

    with open(args.output, "wt", newline="\n") as out_fh:
        sort_proc = subprocess.Popen(sort_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=sort_env)

        def feed():
            try:
                for frag in iter_fragments(args.bam, exclude, args.min_mapq, stats,
                                           tn5_shift=args.tn5_shift,
                                           excluded_per_barcode=excluded_per_barcode):
                    sort_proc.stdin.write("\t".join(map(str, frag)) + "\n")
            finally:
                sort_proc.stdin.close()

        # sort only starts writing once its input is closed, so feeding it to the
        # end before reading cannot deadlock.
        feed()

        # Collapse adjacent identical keys: (chrom, start, end, barcode) -> count
        prev_key = None
        run_count = 0
        for line in sort_proc.stdout:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            key = (parts[0], parts[1], parts[2], parts[3])
            if key == prev_key:
                run_count += 1
                continue
            if prev_key is not None:
                emit(prev_key, run_count, out_fh)
                collapsed_rows += 1
                effective_fragments += run_count
            prev_key = key
            run_count = 1
        if prev_key is not None:
            emit(prev_key, run_count, out_fh)
            collapsed_rows += 1
            effective_fragments += run_count

        sort_proc.stdout.close()
        ret = sort_proc.wait()
        if ret != 0:
            print(f"[fragments] sort exited with code {ret}", file=sys.stderr)
            sys.exit(ret)

    excluded_pairs = sum(excluded_per_barcode.values())
    stats["output_rows_collapsed"] = collapsed_rows
    stats["effective_fragments"] = effective_fragments
    stats["barcodes_with_fragments"] = len(per_barcode)
    stats["excluded_contig_read_pairs"] = excluded_pairs
    if effective_fragments + excluded_pairs:
        stats["mito_fraction"] = round(excluded_pairs / (effective_fragments + excluded_pairs), 6)
    if effective_fragments:
        stats["duplicate_rate"] = round(1 - collapsed_rows / effective_fragments, 6)
    if collapsed_rows:
        stats["nucleosome_free_fraction"] = round(
            sum(length_hist[:NUCLEOSOME_FREE_MAX]) / collapsed_rows, 6)
        stats["mononucleosome_fraction"] = round(
            sum(length_hist[NUCLEOSOME_FREE_MAX:MONONUCLEOSOME_MAX]) / collapsed_rows, 6)
        half, running, median = collapsed_rows / 2, 0, 0
        for length, n in enumerate(length_hist):
            running += n
            if running >= half:
                median = length
                break
        stats["median_fragment_length"] = median
    stats["fragment_length_histogram"] = length_hist
    print(f"[fragments] unique fragments   {collapsed_rows:,}")
    print(f"[fragments] read pairs         {effective_fragments:,}  (passing the filters)")
    if effective_fragments:
        print(f"[fragments] duplicate rate     {stats['duplicate_rate']:.4f}")

    if args.out_barcode_counts:
        counts_path = Path(args.out_barcode_counts)
        counts_path.parent.mkdir(parents=True, exist_ok=True)
        write_barcode_counts(counts_path, {bc: v[:2] for bc, v in per_barcode.items()})
    if args.out_fragment_stats:
        write_fragment_stats(args.out_fragment_stats, per_barcode, excluded_per_barcode)

    if args.out_metrics:
        out_path = Path(args.out_metrics)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[fragments] wrote {args.output}")


if __name__ == "__main__":
    main()
