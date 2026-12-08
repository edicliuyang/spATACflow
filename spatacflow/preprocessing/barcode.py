#!/usr/bin/env python3
"""Barcode extraction and correction (the only place barcodes are corrected).

DBiT-seq (--platform dbit):
    BC2 = R2[bc2_start : bc2_start + bc2_len]      row barcode
    BC1 = R2[bc1_start : bc1_start + bc1_len]      column barcode
    barcode written = corrected BC2 + corrected BC1
    genomic read 2  = R2[genomic start :]          (see below)

10x Chromium scATAC (--platform 10x):
    barcode = R2[bc2_start : bc2_start + bc2_len]  (R2 is the barcode read)
    R1 and R3 are the genomic reads.
    The barcode read is an index read: depending on the sequencer it holds the
    whitelist sequence or its reverse complement.  --barcode-orientation auto
    (the default) compares the first reads with the whitelist both ways and
    uses the orientation that matches; barcodes are always written as they
    stand in the whitelist.

Lanes: --r1, --r2 and --r3 each take one file or several, one per lane and in
the same lane order.  The lanes are read one after the other and each is
checked to hold the same number of records in all its files.

Correction: an observed block is replaced by the whitelist block within one
substitution of it (--max-mismatch 1).  A block that is within one substitution
of two whitelist blocks is resolved from the base qualities and kept only when
the posterior of the best candidate reaches --min-posterior.  The corrected
barcode is written to the barcode FASTQ; nothing downstream corrects it again
(chromap runs with --bc-error-threshold 0).

Genomic start of R2 (DBiT):
    --genomic-start N      fixed position (117 was the default up to 0.6.0; the
                           ME ends at 127 in the standard design)
    --genomic-start auto   the end of the Tn5 mosaic end (ME) is located in every
                           read (see preprocessing/trimming.py) and the genomic
                           tail starts right after it; reads without a
                           recognisable ME use the expected position
                           (--on-missing-me fixed) or are dropped (drop).
    With a fixed start the ME is still located in a sample of reads and the
    result is reported, so a start that leaves adapter bases in the read shows.

Outputs: the three filtered FASTQs (R1, genomic read 2, barcode), a metrics
JSON, and per-barcode statistics (--out-barcode-stats):

    barcode  reads  exact  corrected  corrected_ambiguous  corrected_fraction

plus the most frequent observed blocks that matched no whitelist block
(--out-unmatched), which is how a whitelist that lacks a barcode present on
the chip is found.

Inputs and outputs may be plain or .gz; .gz streams go through pigz/gzip.
"""
import argparse
import json
import math
import multiprocessing
import sys
from collections import Counter
from pathlib import Path

from spatacflow.preprocessing.trimming import (ME_REVCOMP, ME_SEQUENCE, locate_me, revcomp,
                                               trim_3p)
from spatacflow.utils.io import open_fastq_read, open_fastq_write, open_text

ALPHABET = "ACGT"

CHUNK_SIZE = 50_000             # read pairs per worker task
ME_SAMPLE_CHUNKS = 8            # chunks in which the ME is located when the start is fixed
UNMATCHED_PER_CHUNK = 100       # most frequent unmatched blocks kept per chunk
ORIENTATION_SAMPLE = 200_000    # barcode reads compared with the whitelist both ways (10x)
ORIENTATION_MIN_MATCH = 0.20    # below this in both orientations the whitelist does not fit

# Set once per worker process by _init_worker().
_W = {}
_min_posterior = 0.90


def _init_worker(settings: dict):
    global _W, _min_posterior
    _W = settings
    _min_posterior = settings["min_posterior"]


# ── barcode correction ────────────────────────────────────────────────────────

def neighbors_1mm(s: str):
    """s plus all single-base substitutions of s (3 * len(s) neighbours)."""
    out = [s]
    s_list = list(s)
    for i, orig in enumerate(s_list):
        for b in ALPHABET:
            if b != orig:
                t = s_list.copy()
                t[i] = b
                out.append("".join(t))
    return out


def build_unique_map(whitelist_blocks, max_mismatch: int = 1):
    """Map observed sequences to their whitelist block.

    Returns:
        mp:             obs -> canonical  (exact and unique one-mismatch matches)
        amb_candidates: obs -> [(canonical, mismatch_pos), ...] for sequences
                        within one mismatch of two or more whitelist blocks.
    """
    if max_mismatch <= 0:
        return {w: w for w in whitelist_blocks}, {}
    mp = {}
    pos_map = {}
    amb_candidates = {}

    for w in whitelist_blocks:
        for obs in neighbors_1mm(w):
            mpos = next((i for i in range(len(w)) if obs[i] != w[i]), None)

            if obs in amb_candidates:
                amb_candidates[obs].append((w, mpos))
                continue

            prev = mp.get(obs)
            if prev is None:
                mp[obs] = w
                pos_map[obs] = mpos
            elif prev == w:
                pass
            else:
                amb_candidates[obs] = [(prev, pos_map.pop(obs)), (w, mpos)]
                del mp[obs]

    return mp, amb_candidates


def log_likelihood(obs: str, candidate: str, qual_window: str) -> float:
    """log P(obs | true barcode = candidate) from per-base Phred scores."""
    ll = 0.0
    for o, c, qc in zip(obs, candidate, qual_window):
        p_err = 10.0 ** (-(ord(qc) - 33) / 10.0)
        p_err = min(max(p_err, 1e-10), 0.75)
        ll += math.log(1.0 - p_err) if o == c else math.log(p_err / 3.0)
    return ll


def resolve(obs: str, qual_window: str, mp: dict, amb_candidates: dict):
    """(corrected block, resolved-from-ambiguity flag), or (None, False)."""
    if obs in mp:
        return mp[obs], False
    if obs in amb_candidates:
        candidates = amb_candidates[obs]
        lls = [log_likelihood(obs, can, qual_window) for can, _ in candidates]
        max_ll = max(lls)
        exp_lls = [math.exp(ll - max_ll) for ll in lls]
        total_exp = sum(exp_lls)
        best_idx = max(range(len(exp_lls)), key=lambda i: exp_lls[i])
        if exp_lls[best_idx] / total_exp >= _min_posterior:
            return candidates[best_idx][0], True
    return None, False


# ── worker ────────────────────────────────────────────────────────────────────

COUNTER_KEYS = ("total", "kept", "exact", "corrected", "corrected_amb_resolved",
                "dropped_amb", "dropped_short", "dropped_no_map", "dropped_wl16",
                "dropped_short_tail", "dropped_no_me", "me_checked", "me_found",
                "me_at_expected", "trimmed_3p_r1", "trimmed_3p_r2", "bases_trimmed_3p")


def process_chunk(task):
    """Process one chunk of read pairs.

    task = (locate_me_here, records); records are
    (r2_header, r2_seq, r2_plus, r2_qual, r1_record, r3_record) with r3_record
    None for DBiT.  Returns the three lists of output records and the statistics
    of the chunk.
    """
    sample_me, chunk = task
    W = _W
    platform = W["platform"]
    bc2_start, bc2_len = W["bc2_start"], W["bc2_len"]
    bc1_start, bc1_len = W["bc1_start"], W["bc1_len"]
    map2, amb2, map1, amb1, wl = W["map2"], W["amb2"], W["map1"], W["amb1"], W["wl"]
    auto = W["genomic_auto"]
    fixed_start = W["genomic_start"]
    me, me_expected = W["me"], W["me_expected"]
    me_window, me_mm = W["me_window"], W["me_mm"]
    drop_no_me = W["drop_no_me"]
    min_tail = W["min_genomic_length"]
    trim3 = W["trim_3p"]
    adapter3 = W["adapter_3p"]
    flip = W.get("bc_revcomp", False)          # 10x: the read is the reverse complement
    locate = auto or (sample_me and me is not None and platform == "dbit")

    if platform == "10x":
        min_r2_len = bc2_start + bc2_len
    else:
        min_r2_len = max(bc2_start + bc2_len, bc1_start + bc1_len)

    r1_lines, cb_lines, geno_lines = [], [], []
    c = dict.fromkeys(COUNTER_KEYS, 0)
    per_bc = {}                       # barcode -> [exact, corrected, corrected_ambiguous]
    unmatched2, unmatched1 = Counter(), Counter()
    me_offsets = Counter()

    for (r2_h, r2_seq, r2_plus, r2_qual, r1_record, r3_record) in chunk:
        c["total"] += 1
        if len(r2_seq) < min_r2_len or len(r2_qual) < min_r2_len:
            c["dropped_short"] += 1
            continue

        obs2 = r2_seq[bc2_start:bc2_start + bc2_len]
        qual2 = r2_qual[bc2_start:bc2_start + bc2_len]
        if flip:
            obs2, qual2 = revcomp(obs2), qual2[::-1]
        c2, amb_res2 = resolve(obs2, qual2, map2, amb2)

        if platform == "10x":
            if c2 is None:
                if obs2 in amb2:
                    c["dropped_amb"] += 1
                else:
                    c["dropped_no_map"] += 1
                    unmatched2[obs2] += 1
                continue
            barcode, outqual = c2, qual2
            is_exact = c2 == obs2
            amb_res = amb_res2
            geno_record = r3_record
        else:
            obs1 = r2_seq[bc1_start:bc1_start + bc1_len]
            qual1 = r2_qual[bc1_start:bc1_start + bc1_len]
            c1, amb_res1 = resolve(obs1, qual1, map1, amb1)
            if c2 is None or c1 is None:
                if (c2 is None and obs2 in amb2) or (c1 is None and obs1 in amb1):
                    c["dropped_amb"] += 1
                else:
                    c["dropped_no_map"] += 1
                if c2 is None and obs2 not in amb2:
                    unmatched2[obs2] += 1
                if c1 is None and obs1 not in amb1:
                    unmatched1[obs1] += 1
                continue
            barcode, outqual = c2 + c1, qual2 + qual1
            is_exact = c2 == obs2 and c1 == obs1
            amb_res = amb_res2 or amb_res1
            geno_record = None

        if barcode not in wl:
            c["dropped_wl16"] += 1
            continue

        if platform == "dbit":
            start = fixed_start
            if locate:
                c["me_checked"] += 1
                end = locate_me(r2_seq, me_expected, me, me_window, me_mm)
                if end >= 0:
                    c["me_found"] += 1
                    me_offsets[end - len(me) - me_expected] += 1
                    if end - len(me) == me_expected:
                        c["me_at_expected"] += 1
                if auto:
                    if end >= 0:
                        start = end
                    elif drop_no_me:
                        c["dropped_no_me"] += 1
                        continue
                    else:
                        start = me_expected + len(me)
            geno_seq = r2_seq[start:]
            geno_qual = r2_qual[start:]
            if trim3:
                keep = trim_3p(geno_seq, adapter3)
                if keep < len(geno_seq):
                    c["trimmed_3p_r2"] += 1
                    c["bases_trimmed_3p"] += len(geno_seq) - keep
                    geno_seq, geno_qual = geno_seq[:keep], geno_qual[:keep]
            if len(geno_seq) < min_tail:
                c["dropped_short_tail"] += 1
                continue
            geno_record = r2_h + geno_seq + "\n" + r2_plus + geno_qual + "\n"

        if trim3:
            head, seq, plus, qual = r1_record.split("\n")[:4]
            keep = trim_3p(seq, adapter3)
            if keep < len(seq):
                if keep < min_tail:
                    c["dropped_short_tail"] += 1
                    continue
                c["trimmed_3p_r1"] += 1
                c["bases_trimmed_3p"] += len(seq) - keep
                r1_record = f"{head}\n{seq[:keep]}\n{plus}\n{qual[:keep]}\n"

        c["kept"] += 1
        entry = per_bc.get(barcode)
        if entry is None:
            entry = per_bc[barcode] = [0, 0, 0]
        if is_exact:
            c["exact"] += 1
            entry[0] += 1
        else:
            c["corrected"] += 1
            entry[1] += 1
            if amb_res:
                c["corrected_amb_resolved"] += 1
                entry[2] += 1

        r1_lines.append(r1_record)
        cb_lines.append(r2_h + barcode + "\n" + r2_plus + outqual + "\n")
        geno_lines.append(geno_record)

    stats = {
        "counters": c,
        "per_barcode": per_bc,
        "unmatched2": unmatched2.most_common(UNMATCHED_PER_CHUNK),
        "unmatched1": unmatched1.most_common(UNMATCHED_PER_CHUNK),
        "me_offsets": dict(me_offsets),
    }
    return r1_lines, cb_lines, geno_lines, stats


# ── reader ────────────────────────────────────────────────────────────────────

def iter_chunks(fin_r2, fin_r1, chunk_size, fin_r3=None, me_sample_chunks=ME_SAMPLE_CHUNKS,
                where=""):
    """Yield (locate_me_here, records) tasks; raises when the files disagree in length.

    `where` names the lane in the error messages when there are several.
    """
    chunk = []
    read_count = 0
    n_chunks = 0
    while True:
        r2_h = fin_r2.readline()
        r1_h = fin_r1.readline()
        if not r2_h and not r1_h:
            if fin_r3 is not None and fin_r3.readline():
                raise RuntimeError(
                    f"R3 holds more records than R1/R2{where} (after read {read_count}). "
                    "Check that R1, R2 and R3 come from the same sequencing run.")
            break
        if bool(r2_h) != bool(r1_h):
            raise RuntimeError(
                f"R1/R2 record count mismatch at read {read_count + 1}{where}: "
                f"{'R2' if not r2_h else 'R1'} ended first. "
                "Check that R1 and R2 come from the same sequencing run.")

        r2_seq = fin_r2.readline().rstrip("\r\n")
        r2_plus = fin_r2.readline()
        r2_qual = fin_r2.readline().rstrip("\r\n")
        r1_record = r1_h + fin_r1.readline() + fin_r1.readline() + fin_r1.readline()

        if fin_r3 is not None:
            r3_h = fin_r3.readline()
            if not r3_h:
                raise RuntimeError(
                    f"R3 ended before R1/R2 at read {read_count + 1}{where}. "
                    "Check that R1, R2 and R3 come from the same sequencing run.")
            r3_record = r3_h + fin_r3.readline() + fin_r3.readline() + fin_r3.readline()
        else:
            r3_record = None

        chunk.append((r2_h, r2_seq, r2_plus, r2_qual, r1_record, r3_record))
        read_count += 1
        if len(chunk) >= chunk_size:
            yield (n_chunks < me_sample_chunks, chunk)
            n_chunks += 1
            chunk = []
    if chunk:
        yield (n_chunks < me_sample_chunks, chunk)


def iter_lanes(lanes, chunk_size, opened: list):
    """The tasks of every lane in turn.

    lanes: [(r2, r1, r3 or None), ...].  A lane's files are opened when its turn
    comes and closed when it is read; `opened` holds the handles of the lane
    being read, for the caller to close if the run stops half way.  The ME is
    located in the first chunks of the first lane only.
    """
    for n, (r2, r1, r3) in enumerate(lanes):
        opened[:] = [open_fastq_read(r2), open_fastq_read(r1),
                     open_fastq_read(r3) if r3 else None]
        where = f" in lane {n + 1} ({Path(r1).name})" if len(lanes) > 1 else ""
        yield from iter_chunks(opened[0], opened[1], chunk_size, fin_r3=opened[2],
                               me_sample_chunks=ME_SAMPLE_CHUNKS if n == 0 else 0, where=where)
        handles, opened[:] = list(opened), []
        for fh in handles:
            if fh is not None:
                fh.close()                    # raises when decompression failed


def count_orientations(sequences, whitelist: set, start: int, length: int) -> dict:
    """How many barcode reads are in the whitelist, read both ways.

    Returns {"reads_sampled", "forward", "reverse_complement"}; the last two are
    the fractions of reads whose barcode window is a whitelist entry as read and
    after reverse complementing.  A random 16-mer is in a list of 737,000 once
    in 6,000 times, so the two numbers differ by orders of magnitude.
    """
    total = forward = reverse = 0
    for seq in sequences:
        window = seq[start:start + length]
        total += 1
        if window in whitelist:
            forward += 1
        if revcomp(window) in whitelist:
            reverse += 1
    return {"reads_sampled": total,
            "forward": round(forward / total, 6) if total else 0.0,
            "reverse_complement": round(reverse / total, 6) if total else 0.0}


def barcode_orientation(r2_path, whitelist: set, start: int, length: int,
                        n: int = ORIENTATION_SAMPLE) -> dict:
    """count_orientations() of the first n records of a barcode FASTQ."""
    def first_reads(fh):
        for _ in range(n):
            if not fh.readline():
                return
            yield fh.readline().rstrip("\r\n")
            fh.readline()
            fh.readline()

    fh = open_fastq_read(r2_path, buffering=1024 * 1024)
    try:
        return count_orientations(first_reads(fh), whitelist, start, length)
    finally:
        try:
            fh.close()
        except RuntimeError:                  # closed before the end of the file
            pass


def read_whitelist(path, platform: str) -> list[str]:
    """Barcodes of a whitelist file (plain or .gz; first column, a -1 suffix is dropped)."""
    out = []
    with open_text(path) as f:
        for line in f:
            s = line.strip().split(",")[0].split("\t")[0].replace(" ", "").replace("\r", "")
            if not s or s.lower() in ("barcode", "barcodes"):
                continue
            if platform == "10x" and "-" in s:
                s = s.split("-")[0]
            out.append(s.upper())
    if not out:
        raise ValueError(f"whitelist is empty: {path}")
    return out


def write_barcode_stats(path, whitelist: list[str], per_bc: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wt", newline="\n") as fh:
        fh.write("barcode\treads\texact\tcorrected\tcorrected_ambiguous\tcorrected_fraction\n")
        for bc in whitelist:
            exact, corr, amb = per_bc.get(bc, (0, 0, 0))
            reads = exact + corr
            frac = f"{corr / reads:.6f}" if reads else "NA"
            fh.write(f"{bc}\t{reads}\t{exact}\t{corr}\t{amb}\t{frac}\n")


def unmatched_table(unmatched: Counter, block_counts: Counter, block: str, top: int = 25):
    """Most frequent unmatched blocks with their size relative to a typical block."""
    typical = sorted(block_counts.values())[len(block_counts) // 2] if block_counts else 0
    rows = []
    for seq, n in unmatched.most_common(top):
        rows.append({"block": block, "sequence": seq, "reads_sampled": n,
                     "relative_to_median_block": round(n / typical, 4) if typical else None})
    return rows


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", default="dbit", choices=("dbit", "10x"))
    ap.add_argument("--r1", required=True, nargs="+",
                    help="R1 FASTQ (plain or .gz); several files are lanes, read in this order")
    ap.add_argument("--r2", required=True, nargs="+",
                    help="R2 FASTQ: barcodes + genomic tail (DBiT) or barcode read (10x)")
    ap.add_argument("--r3", default=None, nargs="+",
                    help="R3 FASTQ, second genomic read (10x)")
    ap.add_argument("--whitelist", required=True, help="barcode whitelist (plain or .gz)")
    ap.add_argument("--barcode-orientation", default="auto",
                    choices=("auto", "forward", "reverse_complement"),
                    help="10x: the barcode read is the whitelist sequence or its reverse "
                         "complement; auto decides from the first reads")
    ap.add_argument("--out-r1", required=True, help="R1 reads with a valid barcode")
    ap.add_argument("--out-r2", required=True,
                    help="genomic read 2: the R2 tail (DBiT) or filtered R3 (10x)")
    ap.add_argument("--out-barcodes", required=True, help="FASTQ of corrected barcodes")

    geo = ap.add_argument_group("read structure")
    geo.add_argument("--bc2-start", type=int, default=None)
    geo.add_argument("--bc2-len", type=int, default=None)
    geo.add_argument("--bc1-start", type=int, default=70)
    geo.add_argument("--bc1-len", type=int, default=8)
    geo.add_argument("--genomic-start", default="117",
                     help="0-based start of the genomic tail of R2, or 'auto' (DBiT)")
    geo.add_argument("--me-sequence", default=ME_SEQUENCE)
    geo.add_argument("--me-expected-start", type=int, default=None,
                     help="expected 0-based start of the ME (default: end of BC1 + 30)")
    geo.add_argument("--me-window", type=int, default=6)
    geo.add_argument("--me-max-mismatch", type=int, default=2)
    geo.add_argument("--on-missing-me", choices=("fixed", "drop"), default="fixed")
    geo.add_argument("--min-genomic-length", type=int, default=20)
    geo.add_argument("--trim-adapter-3p", action="store_true",
                     help="cut read-through into the opposite ME at the 3' end of both reads")

    ap.add_argument("--max-mismatch", type=int, default=1, choices=(0, 1))
    ap.add_argument("--min-posterior", type=float, default=0.90)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-metrics", default=None)
    ap.add_argument("--out-barcode-stats", default=None)
    ap.add_argument("--out-unmatched", default=None)
    args = ap.parse_args(argv)

    platform = args.platform
    r3_files = list(args.r3 or []) if platform == "10x" else []
    if len(args.r1) != len(args.r2) or (r3_files and len(r3_files) != len(args.r1)):
        ap.error(f"--r1, --r2 and --r3 need the same number of files, one per lane "
                 f"({len(args.r1)}, {len(args.r2)}"
                 + (f", {len(r3_files)})" if r3_files else ")"))
    lanes = [(r2, r1, r3_files[i] if r3_files else None)
             for i, (r2, r1) in enumerate(zip(args.r2, args.r1))]
    if platform == "10x":
        if not args.r3:
            ap.error("--r3 is required with --platform 10x")
        bc2_start = 0 if args.bc2_start is None else args.bc2_start
        bc2_len = 16 if args.bc2_len is None else args.bc2_len
        bc1_start = bc1_len = None
    else:
        bc2_start = 32 if args.bc2_start is None else args.bc2_start
        bc2_len = 8 if args.bc2_len is None else args.bc2_len
        bc1_start, bc1_len = args.bc1_start, args.bc1_len

    genomic_auto = platform == "dbit" and str(args.genomic_start).lower() == "auto"
    genomic_start = None if (genomic_auto or platform == "10x") else int(args.genomic_start)
    me = args.me_sequence.upper() if (platform == "dbit" and args.me_sequence) else None
    me_expected = None
    if platform == "dbit":
        me_expected = (args.me_expected_start if args.me_expected_start is not None
                       else bc1_start + bc1_len + 30)

    # ── whitelist and correction maps ────────────────────────────────────────
    wl_list = read_whitelist(args.whitelist, platform)
    wl_set = set(wl_list)
    if platform == "10x":
        lengths = {len(s) for s in wl_list}
        if len(lengths) != 1:
            raise ValueError(f"whitelist barcodes have different lengths: {sorted(lengths)}")
        if lengths != {bc2_len}:
            print(f"[barcode] whitelist barcodes are {lengths.pop()} nt, not {bc2_len}; "
                  f"using the whitelist length", file=sys.stderr)
            bc2_len = len(wl_list[0])
        map2 = amb2 = None            # built below, once the orientation is known
        map1, amb1 = {}, {}
        bc2_set, bc1_set = wl_set, set()
    else:
        total_len = bc2_len + bc1_len
        bad = next((s for s in wl_list if len(s) != total_len), None)
        if bad is not None:
            raise ValueError(
                f"whitelist entry '{bad}' has length {len(bad)}, expected {total_len} "
                f"(bc2_len={bc2_len} + bc1_len={bc1_len}); check the barcode positions")
        bc2_set = {s[:bc2_len] for s in wl_list}
        bc1_set = {s[bc2_len:] for s in wl_list}
        map2, amb2 = build_unique_map(bc2_set, args.max_mismatch)
        map1, amb1 = build_unique_map(bc1_set, args.max_mismatch)

    orientation = None
    orientation_check = None
    if platform == "10x":
        # Which way round the barcode read is: decided on the first reads.
        orientation_check = barcode_orientation(args.r2[0], wl_set, bc2_start, bc2_len)
        fwd, rev = orientation_check["forward"], orientation_check["reverse_complement"]
        orientation_check["mode"] = "auto" if args.barcode_orientation == "auto" else "set"
        if args.barcode_orientation == "auto":
            orientation = "reverse_complement" if rev > fwd else "forward"
            if orientation_check["reads_sampled"] and max(fwd, rev) < ORIENTATION_MIN_MATCH:
                print(
                    f"[barcode][error] of the first {orientation_check['reads_sampled']:,} "
                    f"barcode reads, {fwd:.1%} are in the whitelist as read and {rev:.1%} "
                    f"reverse-complemented: the whitelist does not fit these reads.\n"
                    f"  - is it the list of this chemistry (10x scATAC: 737K-cratac-v1; "
                    f"Multiome ATAC: 737K-arc-v1)?\n"
                    f"  - is R2 the {bc2_len}-nt barcode read, and R1 / R3 the genomic reads?\n"
                    f"Set barcode.orientation to forward or reverse_complement to run anyway.",
                    file=sys.stderr)
                return 3
        else:
            orientation = args.barcode_orientation
            other = fwd if orientation == "reverse_complement" else rev
            mine = rev if orientation == "reverse_complement" else fwd
            if other > max(mine, ORIENTATION_MIN_MATCH):
                print(f"[barcode] warning: barcode orientation is set to {orientation} "
                      f"({mine:.1%} of the first reads match the whitelist), but the other "
                      f"orientation matches {other:.1%}", file=sys.stderr)
        print(f"[barcode] 10x: barcode = R2[{bc2_start}:{bc2_start + bc2_len}], "
              f"genomic reads R1 + R3, whitelist {len(wl_list):,}", file=sys.stderr)
        print(f"[barcode] barcode read: {orientation.replace('_', ' ')} "
              f"({orientation_check['mode']}; first {orientation_check['reads_sampled']:,} "
              f"reads: {fwd:.1%} match as read, {rev:.1%} reverse-complemented)",
              file=sys.stderr)
        # every barcode and its one-mismatch neighbours: about 50 entries per barcode
        map2, amb2 = build_unique_map(wl_set, args.max_mismatch)
    else:
        where = ("right after the ME (located per read)" if genomic_auto
                 else f"R2[{genomic_start}:]")
        print(f"[barcode] DBiT: BC2 = R2[{bc2_start}:{bc2_start + bc2_len}], "
              f"BC1 = R2[{bc1_start}:{bc1_start + bc1_len}], genomic read 2 = {where}, "
              f"whitelist {len(wl_list):,} ({len(bc2_set)} x {len(bc1_set)})", file=sys.stderr)

    settings = {
        "platform": platform, "bc2_start": bc2_start, "bc2_len": bc2_len,
        "bc1_start": bc1_start, "bc1_len": bc1_len,
        "map2": map2, "amb2": amb2, "map1": map1, "amb1": amb1, "wl": wl_set,
        "min_posterior": args.min_posterior,
        "genomic_auto": genomic_auto, "genomic_start": genomic_start,
        "me": me, "me_expected": me_expected, "me_window": args.me_window,
        "me_mm": args.me_max_mismatch, "drop_no_me": args.on_missing_me == "drop",
        "min_genomic_length": args.min_genomic_length if platform == "dbit" or args.trim_adapter_3p
        else 1,
        "trim_3p": args.trim_adapter_3p, "adapter_3p": ME_REVCOMP,
        "bc_revcomp": orientation == "reverse_complement",
    }
    if len(lanes) > 1:
        print(f"[barcode] {len(lanes)} lanes, read in the order given", file=sys.stderr)

    totals = dict.fromkeys(COUNTER_KEYS, 0)
    per_bc = {}
    unmatched2, unmatched1 = Counter(), Counter()
    me_offsets = Counter()

    compress_threads = max(1, min(4, args.threads // 3))
    opened: list = []                 # the input handles of the lane being read
    fout_r1 = open_fastq_write(args.out_r1, compress_threads)
    fout_r2 = open_fastq_write(args.out_r2, compress_threads)
    fout_cb = open_fastq_write(args.out_barcodes, compress_threads)
    ok = False
    try:
        with multiprocessing.Pool(processes=max(1, args.threads), initializer=_init_worker,
                                  initargs=(settings,)) as pool:
            for r1_lines, cb_lines, geno_lines, stats in pool.imap(
                    process_chunk, iter_lanes(lanes, CHUNK_SIZE, opened), chunksize=1):
                fout_r1.writelines(r1_lines)
                fout_cb.writelines(cb_lines)
                fout_r2.writelines(geno_lines)
                for k, v in stats["counters"].items():
                    totals[k] += v
                for bc, (e, co, am) in stats["per_barcode"].items():
                    entry = per_bc.get(bc)
                    if entry is None:
                        per_bc[bc] = [e, co, am]
                    else:
                        entry[0] += e
                        entry[1] += co
                        entry[2] += am
                unmatched2.update(dict(stats["unmatched2"]))
                unmatched1.update(dict(stats["unmatched1"]))
                me_offsets.update(stats["me_offsets"])
        ok = True
    finally:
        for fh in (*opened, fout_r1, fout_r2, fout_cb):
            if fh is None:
                continue
            try:
                fh.close()
            except RuntimeError:
                if ok:
                    raise

    total = totals["total"]
    kept = totals["kept"]
    valid_fraction = kept / total if total else 0.0

    # ── per-block read counts and unmatched blocks ───────────────────────────
    block2, block1 = Counter(), Counter()
    suspects, silent2, silent1 = [], [], []
    if platform == "dbit":
        for bc, (e, co, _am) in per_bc.items():
            block2[bc[:bc2_len]] += e + co
            block1[bc[bc2_len:]] += e + co
        for b in bc2_set:
            block2.setdefault(b, 0)
        for b in bc1_set:
            block1.setdefault(b, 0)
        unmatched_rows = unmatched_table(unmatched2, block2, "BC2")
        unmatched_rows += unmatched_table(unmatched1, block1, "BC1")
        # A frequent unmatched block next to a whitelist block that is (almost) never
        # seen means the whitelist names a barcode the chip does not carry.
        suspects = [r for r in unmatched_rows
                    if r["relative_to_median_block"] is not None
                    and r["relative_to_median_block"] >= 0.25]
        silent2 = sorted(b for b, n in block2.items() if n == 0)
        silent1 = sorted(b for b, n in block1.items() if n == 0)
    else:
        # A list of cell barcodes is mostly unused and has no typical barcode, so
        # the two channel checks do not apply; the frequent unmatched sequences
        # are still listed.
        unmatched_rows = unmatched_table(unmatched2, Counter(), "barcode")

    print(f"[barcode] read pairs            {total:,}", file=sys.stderr)
    print(f"[barcode] with a valid barcode  {kept:,} ({valid_fraction:.2%})", file=sys.stderr)
    print(f"[barcode]   exact               {totals['exact']:,}", file=sys.stderr)
    print(f"[barcode]   corrected           {totals['corrected']:,} "
          f"({totals['corrected_amb_resolved']:,} resolved from two candidates)", file=sys.stderr)
    print(f"[barcode] dropped: read too short {totals['dropped_short']:,}, "
          f"no whitelist match {totals['dropped_no_map']:,}, "
          f"ambiguous {totals['dropped_amb']:,}, "
          f"combination not in whitelist {totals['dropped_wl16']:,}, "
          f"genomic part too short {totals['dropped_short_tail']:,}, "
          f"no ME {totals['dropped_no_me']:,}", file=sys.stderr)

    me_summary = None
    if platform == "dbit" and totals["me_checked"]:
        checked = totals["me_checked"]
        mode_offset = me_offsets.most_common(1)[0][0] if me_offsets else None
        me_end_mode = (me_expected + len(me) + mode_offset) if mode_offset is not None else None
        me_summary = {
            "reads_checked": checked,
            "found_fraction": round(totals["me_found"] / checked, 6),
            "at_expected_fraction": round(totals["me_at_expected"] / checked, 6),
            "expected_start": me_expected,
            "expected_genomic_start": me_expected + len(me),
            "most_common_genomic_start": me_end_mode,
            "offset_histogram": {str(k): v for k, v in sorted(me_offsets.items())},
        }
        print(f"[barcode] ME located in {me_summary['found_fraction']:.1%} of "
              f"{checked:,} reads; genome starts at R2[{me_end_mode}] in most of them",
              file=sys.stderr)
        if (not genomic_auto and me_end_mode is not None and genomic_start != me_end_mode
                and me_summary["found_fraction"] >= 0.5):
            left = me_end_mode - genomic_start
            what = (f"leaves {left} nt of adapter at the start of read 2" if left > 0
                    else f"cuts {-left} nt of genome from the start of read 2")
            print(f"[barcode] note: genomic_start={genomic_start} {what} "
                  f"(the ME ends at {me_end_mode}); set barcode.genomic_start to "
                  f"{me_end_mode} or to auto", file=sys.stderr)
    for row in suspects:
        print(f"[barcode] warning: {row['block']} sequence {row['sequence']} is not in the "
              f"whitelist but is as frequent as {row['relative_to_median_block']:.0%} of a "
              f"typical whitelist block: the whitelist may be missing it", file=sys.stderr)

    if args.out_barcode_stats:
        write_barcode_stats(args.out_barcode_stats, wl_list, per_bc)
    if args.out_unmatched:
        Path(args.out_unmatched).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_unmatched, "wt", newline="\n") as fh:
            fh.write("block\tsequence\treads_sampled\trelative_to_median_block\n")
            for r in unmatched_rows:
                rel = "NA" if r["relative_to_median_block"] is None \
                    else r["relative_to_median_block"]
                fh.write(f"{r['block']}\t{r['sequence']}\t{r['reads_sampled']}\t{rel}\n")

    if args.out_metrics:
        metrics = {
            "platform": platform,
            "total_reads": total,
            "reads_written": kept,
            "valid_barcode_fraction": round(valid_fraction, 6),
            "exact_matches": totals["exact"],
            "corrected_matches": totals["corrected"],
            "corrected_fraction": round(totals["corrected"] / kept, 6) if kept else None,
            "corrected_amb_resolved": totals["corrected_amb_resolved"],
            "dropped_short": totals["dropped_short"],
            "dropped_no_map": totals["dropped_no_map"],
            "dropped_ambiguous": totals["dropped_amb"],
            "dropped_wl_mismatch": totals["dropped_wl16"],
            "dropped_short_tail": totals["dropped_short_tail"],
            "dropped_no_me": totals["dropped_no_me"],
            "whitelist_size": len(wl_list),
            "barcodes_observed": len(per_bc),
            "bc2_start": bc2_start, "bc2_len": bc2_len,
            "bc1_start": bc1_start, "bc1_len": bc1_len,
            "max_mismatch": args.max_mismatch,
            "min_posterior": args.min_posterior,
            "genomic_start": "auto" if genomic_auto else genomic_start,
            "r2_genomic_start": None if genomic_auto else genomic_start,
            "me": me_summary,
            "trim_adapter_3p": bool(args.trim_adapter_3p),
            "reads_trimmed_3p_r1": totals["trimmed_3p_r1"],
            "reads_trimmed_3p_r2": totals["trimmed_3p_r2"],
            "bases_trimmed_3p": totals["bases_trimmed_3p"],
            "silent_bc2_blocks": silent2,
            "silent_bc1_blocks": silent1,
            "unmatched_blocks": unmatched_rows[:50],
            "suspected_missing_whitelist_blocks": suspects,
        }
        if platform == "10x":
            metrics["barcode_orientation"] = orientation
            metrics["barcode_orientation_check"] = orientation_check
        if len(lanes) > 1:
            metrics["lanes"] = len(lanes)
        out_path = Path(args.out_metrics)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
