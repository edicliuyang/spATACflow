#!/usr/bin/env python3
"""Paired-end alignment with chromap, written as a coordinate-sorted BAM.

    read 1    filtered R1
    read 2    the genomic tail of R2 (DBiT) or filtered R3 (10x)
    barcode   the corrected barcodes written by preprocessing/barcode.py

What chromap is asked to do, and what it is not:

  * barcodes are matched exactly (--bc-error-threshold 0): they were corrected
    once, in the barcode step;
  * duplicates are NOT removed: --remove-pcr-duplicates-at-cell-level only
    selects the level at which chromap would remove them, and removal itself is
    left off, so the BAM keeps every read pair.  preprocessing/fragments.py
    collapses duplicates per barcode and keeps their number in column 5;
  * no Tn5 shift (SAM output); the shift is applied when fragments are made.

chromap aligns reads end to end and skips mates shorter than
--min-read-length (30 by default), which matters when the genomic tail of R2 is
short: with 150-nt reads and the genome starting at 127 the tail is 23 nt.

A failed run is retried with half the threads (chromap can run out of memory),
and a run that maps almost nothing is stopped with an explanation instead of
producing an empty fragment file.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


def write_plain_whitelist(src: Path, dst: Path) -> int:
    """First column of a whitelist (CSV/TSV/plain, also .gz), one barcode per line."""
    from spatacflow.utils.io import open_text

    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open_text(src) as fin, open(dst, "wt", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            cell = line.strip().split(",")[0].split("\t")[0].split()[0].split("-")[0]
            if not cell or cell.lower() in ("barcode", "barcodes"):
                continue
            fout.write(cell + "\n")
            n += 1
    if n == 0:
        raise RuntimeError(f"whitelist has no usable entries: {src}")
    return n


def dedup_mode_from_log(log_text: str) -> str:
    """Level at which chromap would remove duplicates: cell, bulk or unknown."""
    has_cell = "Will remove PCR duplicates at cell level" in log_text
    has_bulk = "Will remove PCR duplicates at bulk level" in log_text
    if has_cell and not has_bulk:
        return "cell"
    if has_bulk and not has_cell:
        return "bulk"
    return "unknown"


def dedup_enabled_from_log(log_text: str) -> Optional[bool]:
    """Whether chromap removed duplicates itself (None if its log does not say)."""
    if "Won't remove PCR duplicates after mapping" in log_text:
        return False
    if "Will remove PCR duplicates after mapping" in log_text:
        return True
    return None


_STAT_PATTERNS = {
    "reads": r"Number of reads:\s*(\d+)",
    "mapped_reads": r"Number of mapped reads:\s*(\d+)",
    "uniquely_mapped_reads": r"Number of uniquely mapped reads:\s*(\d+)",
    "reads_with_multi_mappings": r"Number of reads have multi-mappings:\s*(\d+)",
    "candidates": r"Number of candidates:\s*(\d+)",
    "mappings": r"Number of mappings:\s*(\d+)",
    "uni_mappings": r"Number of uni-mappings:\s*(\d+)",
    "multi_mappings": r"Number of multi-mappings:\s*(\d+)",
    "barcodes_in_whitelist": r"Number of barcodes in whitelist:\s*(\d+)",
    "corrected_barcodes": r"Number of corrected barcodes:\s*(\d+)",
    "output_mappings": r"Number of output mappings \(passed filters\):\s*(\d+)",
}


def parse_chromap_stats(log_text: str) -> dict:
    """The counts chromap prints at the end of a run (last occurrence of each)."""
    out = {}
    for key, pattern in _STAT_PATTERNS.items():
        found = re.findall(pattern, log_text)
        if found:
            out[key] = int(found[-1])
    if out.get("reads"):
        out["mapped_fraction"] = round(out.get("mapped_reads", 0) / out["reads"], 6)
    return out


def chromap_command(args, threads: int, tmp_sam: Path, whitelist: Path) -> list[str]:
    cmd = [
        args.chromap,
        "--max-insert-size", str(args.max_insert_size),
        "--remove-pcr-duplicates-at-cell-level",
        "--low-mem",
        "-q", str(args.min_mapq),
        "--bc-error-threshold", str(args.bc_error_threshold),
        "-x", str(args.index),
        "-r", str(args.reference),
        "-1", str(args.r1),
        "-2", str(args.r2),
        "-b", str(args.barcodes),
        "--barcode-whitelist", str(whitelist),
        "--SAM",
        "-o", str(tmp_sam),
        "-t", str(threads),
    ]
    if args.min_read_length is not None:
        cmd += ["--min-read-length", str(args.min_read_length)]
    if args.trim_adapters:
        cmd.append("--trim-adapters")
    if args.split_alignment:
        cmd.append("--split-alignment")
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--barcodes", required=True)
    ap.add_argument("--reference", required=True, help="genome FASTA")
    ap.add_argument("--index", required=True, help="chromap index")
    ap.add_argument("--whitelist", required=True)
    ap.add_argument("--out-bam", required=True)
    ap.add_argument("--tmpdir", required=True)
    ap.add_argument("--log", required=True, help="chromap's own log")
    ap.add_argument("--report", default=None, help="JSON report of the attempts")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-mapq", type=int, default=30)
    ap.add_argument("--max-insert-size", type=int, default=2000)
    ap.add_argument("--bc-error-threshold", type=int, default=0)
    ap.add_argument("--min-read-length", type=int, default=None)
    ap.add_argument("--no-trim-adapters", dest="trim_adapters", action="store_false")
    ap.add_argument("--split-alignment", action="store_true")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--retry-backoff-sec", type=int, default=15)
    ap.add_argument("--allow-low-map-rate", action="store_true")
    ap.add_argument("--chromap", default="chromap", help="chromap executable")
    ap.add_argument("--sort-memory", default=None, help="samtools sort -m per thread, e.g. 1G")
    args = ap.parse_args(argv)

    for label, p in (("--reference", args.reference), ("--whitelist", args.whitelist),
                     ("--r1", args.r1), ("--r2", args.r2), ("--barcodes", args.barcodes)):
        if not Path(p).exists():
            print(f"[align][error] {label} not found: {p}", file=sys.stderr)
            return 2
    index = Path(args.index)
    if not list(index.parent.glob(index.name + "*")):
        print(f"[align][error] chromap index not found: {index}", file=sys.stderr)
        return 2
    for tool in (args.chromap, "samtools"):
        if shutil.which(tool) is None:
            print(f"[align][error] {tool} is not on PATH", file=sys.stderr)
            return 2

    tmpdir = Path(args.tmpdir)
    tmpdir.mkdir(parents=True, exist_ok=True)
    out_bam = Path(args.out_bam)
    out_bam.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")
    tmp_sam = tmpdir / "chromap_aligned.sam"
    wl_plain = tmpdir / "whitelist_plain.txt"
    n_wl = write_plain_whitelist(Path(args.whitelist), wl_plain)
    print(f"[align] whitelist for chromap: {n_wl:,} barcodes")

    attempts = []
    rc = 1
    for i in range(1, args.max_retries + 1):
        threads = max(1, args.threads // (2 ** (i - 1)))
        cmd = chromap_command(args, threads, tmp_sam, wl_plain)
        print(f"[align] chromap attempt {i}/{args.max_retries} ({threads} threads)", flush=True)
        t0 = time.time()
        with open(log_path, "at") as log_fh:
            log_fh.write(f"\n[align][attempt {i}] {' '.join(cmd)}\n")
            log_fh.flush()
            rc = subprocess.run(cmd, stderr=log_fh, stdout=subprocess.DEVNULL).returncode
            log_fh.write(f"[align][attempt {i}] rc={rc}\n")
        attempts.append({"attempt": i, "threads": threads, "rc": rc,
                         "duration_sec": round(time.time() - t0, 3)})
        if rc == 0:
            break
        tmp_sam.unlink(missing_ok=True)
        if i < args.max_retries and args.retry_backoff_sec > 0:
            time.sleep(args.retry_backoff_sec)

    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    stats = parse_chromap_stats(log_text)
    mode = dedup_mode_from_log(log_text)
    chromap_dedups = dedup_enabled_from_log(log_text)
    report = {
        "command": chromap_command(args, args.threads, tmp_sam, wl_plain),
        "attempts": attempts,
        "final_rc": rc,
        "chromap_dedup": {"level": mode, "removes_duplicates": chromap_dedups},
        "chromap_stats": stats,
    }

    def save_report():
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(report, indent=2) + "\n")

    if rc != 0:
        save_report()
        print(f"[align][error] chromap failed after {len(attempts)} attempt(s); see {log_path}",
              file=sys.stderr)
        return rc
    if chromap_dedups is True:
        print("[align][warn] chromap removed duplicates itself: the duplicate rate reported "
              "by the fragment step will only reflect what chromap left")

    reads = stats.get("reads", 0)
    mapped = stats.get("mapped_reads", 0)
    if reads:
        print(f"[align] chromap: {reads:,} reads, {mapped:,} mapped "
              f"({mapped / reads:.2%}), {stats.get('output_mappings', 0):,} mappings written")
    if reads >= 1_000_000 and mapped < 0.001 * reads and not args.allow_low_map_rate:
        report["stopped"] = "low mapping rate"
        save_report()
        tmp_sam.unlink(missing_ok=True)
        print(
            f"[align][error] only {mapped:,} of {reads:,} reads mapped "
            f"({mapped / reads:.4%}). The usual causes are\n"
            f"  - a reference or index of another species or build;\n"
            f"  - read 2 starting inside the adapter (barcode.genomic_start) or genomic\n"
            f"    tails shorter than chromap's --min-read-length (alignment.min_read_length);\n"
            f"  - R1/R2 files that do not belong together.\n"
            f"Use alignment.allow_low_map_rate: true to continue anyway.", file=sys.stderr)
        return 4

    sort_cmd = ["samtools", "sort", "-@", str(args.threads), "-T", str(tmpdir / "sort"),
                "-o", str(out_bam)]
    if args.sort_memory:
        sort_cmd += ["-m", args.sort_memory]
    sort_cmd.append(str(tmp_sam))
    rc = subprocess.run(sort_cmd).returncode
    tmp_sam.unlink(missing_ok=True)
    if rc != 0:
        report["final_rc"] = rc
        save_report()
        print("[align][error] samtools sort failed", file=sys.stderr)
        return rc
    subprocess.run(["samtools", "index", "-@", str(args.threads), str(out_bam)])
    save_report()
    print(f"[align] wrote {out_bam}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
