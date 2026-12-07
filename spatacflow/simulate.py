"""`spatacflow simulate`: a synthetic spatial ATAC data set with known truth.

The data set is an array with tissue domains (artifacts/simulation.py), to
which channel depletion, enrichment, partial blocks, leakage and spot dropout
can be added.  It is written as files a run can start from:

    fragments.tsv.gz        the simulated fragments (column 5: read pairs)
    whitelist.csv           barcode,label for the array (BC2 = row, BC1 = column)
    positions.csv           spot table with the true tissue calls
    image.png               with image=True: a synthetic brightfield image of the
                            section (+ landmarks.csv when it is not cropped to
                            the array); the configuration then calls tissue from
                            the image instead of reading positions.csv
    reference/              chrom.sizes, tss.bed, genes.bed (+ genome.fa and a
                            chromap index with --fastq)
    truth/                  peaks, domains, channels and spots as simulated
    config.yaml             a configuration for `spatacflow run`

With fastq=True reads are written as well (R1.fastq.gz, R2.fastq.gz) in the
DBiT-seq layout, from a random genome, so that barcode extraction, alignment
and fragment generation can be tested and benchmarked against the fragments
that went in:

    R2 = linker(32) BC2(8) linker(30) BC1(8) linker(30) ME(19) genome...
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import simulation as sim
from .config import ME_SEQUENCE
from .utils.io import write_fragments

ME_REVCOMP = "CTGTCTCTTATACACATCT"
LINKERS = ("GTGGCCGATGTTTCGCATCGGCGTACGACTAG",          # 32 nt before BC2
           "ATCCACGTGCTTGAGAGGCCAGAGCATTCG",            # 30 nt between BC2 and BC1
           "GTGGCCGATGTTTCGCATCGGCGTACGACT")            # 30 nt between BC1 and the ME
_COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def channel_barcodes(n: int, length: int = 8, min_distance: int = 3, seed: int = 0,
                     avoid: list[str] | None = None) -> list[str]:
    """n DNA barcodes that differ from each other in at least min_distance positions."""
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = [np.frombuffer(a.encode(), dtype=np.uint8) for a in avoid or []]
    out: list[str] = []
    letters = np.frombuffer(b"ACGT", dtype=np.uint8)
    attempts = 0
    while len(out) < n:
        attempts += 1
        if attempts > 200_000:
            raise ValueError(f"could not find {n} barcodes of length {length} with distance "
                             f"{min_distance}")
        cand = letters[rng.integers(0, 4, length)]
        gc = np.isin(cand, (67, 71)).mean()
        if not 0.25 <= gc <= 0.75:
            continue
        if any((cand != c).sum() < min_distance for c in chosen):
            continue
        chosen.append(cand)
        out.append(cand.tobytes().decode())
    return out


def random_genome(chrom_sizes: dict, seed: int = 0) -> dict:
    """{contig: uint8 array of ASCII bases} of uniformly random sequence."""
    rng = np.random.default_rng(seed)
    letters = np.frombuffer(b"ACGT", dtype=np.uint8)
    return {c: letters[rng.integers(0, 4, n, dtype=np.uint8)] for c, n in chrom_sizes.items()}


def write_fasta(path: Path, genome: dict, width: int = 80) -> None:
    with open(path, "wb") as fh:
        for name, seq in genome.items():
            fh.write(f">{name}\n".encode())
            n = len(seq)
            full = (n // width) * width
            if full:
                block = np.empty((full // width, width + 1), dtype=np.uint8)
                block[:, :width] = seq[:full].reshape(-1, width)
                block[:, width] = 10
                fh.write(block.tobytes())
            if n > full:
                fh.write(seq[full:].tobytes() + b"\n")
    with open(str(path) + ".fai", "w") as fh:
        offset = 0
        for name, seq in genome.items():
            offset += len(name) + 2
            fh.write(f"{name}\t{len(seq)}\t{offset}\t{width}\t{width + 1}\n")
            offset += len(seq) + (len(seq) + width - 1) // width


def write_annotation(ref_dir: Path, truth: dict, seed: int = 0, n_genes: int = 600) -> dict:
    """chrom.sizes, tss.bed and genes.bed: genes start at the centre of simulated peaks."""
    ref_dir.mkdir(parents=True, exist_ok=True)
    sizes = truth["chrom_sizes"]
    with open(ref_dir / "chrom.sizes", "w") as fh:
        for c, n in sizes.items():
            fh.write(f"{c}\t{n}\n")
    peaks = truth["peaks"]
    rng = np.random.default_rng(seed)
    picked = np.sort(rng.choice(len(peaks), min(n_genes, len(peaks)), replace=False))
    with open(ref_dir / "tss.bed", "w") as tss, open(ref_dir / "genes.bed", "w") as genes:
        for i in picked:
            r = peaks.iloc[i]
            strand = "+" if i % 2 else "-"
            site = int(r.start) + 250
            name = f"G{i:05d}" + (f"_D{int(r.marker_of_domain) + 1}"
                                  if r.marker_of_domain >= 0 else "")
            length = int(rng.integers(3000, 20000))
            start, end = (site, min(site + length, sizes[r.chrom])) if strand == "+" \
                else (max(site - length, 0), site + 1)
            tss.write(f"{r.chrom}\t{site}\t{site + 1}\t{name}\t.\t{strand}\n")
            genes.write(f"{r.chrom}\t{start}\t{end}\t{name}\t.\t{strand}\tSIM{i:08d}\t"
                        f"protein_coding\n")
    return {"chrom_sizes": str(ref_dir / "chrom.sizes"), "tss": str(ref_dir / "tss.bed"),
            "genes": str(ref_dir / "genes.bed")}


def write_motifs(path: Path, genome: dict, truth: dict, n_motifs: int = 6, width: int = 10,
                 seed: int = 0) -> list[dict]:
    """Plant one motif per domain in its marker peaks and write them (JASPAR format).

    The genome arrays are changed in place.  Motifs beyond the number of domains
    are decoys that are planted nowhere.
    """
    rng = np.random.default_rng(seed + 11)
    peaks = truth["peaks"]
    n_domains = int(truth["params"]["n_domains"])
    letters = np.frombuffer(b"ACGT", dtype=np.uint8)
    records = []
    with open(path, "w") as fh:
        for m in range(max(n_motifs, n_domains)):
            consensus = letters[rng.integers(0, 4, width)]
            name = f"SIM{m + 1}"
            fh.write(f">MS{m + 1:04d}.1\t{name}\n")
            for base in b"ACGT":
                counts = np.where(consensus == base, 94, 2)
                fh.write(f"{chr(base)}  [ {' '.join(str(int(c)) for c in counts)} ]\n")
            planted = 0
            if m < n_domains:
                for r in peaks[peaks["marker_of_domain"] == m].itertuples():
                    for _ in range(2):
                        pos = int(r.start) + int(rng.integers(150, 350 - width))
                        site = consensus.copy()
                        if rng.random() < 0.5:
                            site = np.frombuffer(revcomp(site.tobytes().decode()).encode(),
                                                 dtype=np.uint8)
                        genome[r.chrom][pos:pos + width] = site
                        planted += 1
            records.append({"motif": name, "consensus": consensus.tobytes().decode(),
                            "domain": m + 1 if m < n_domains else None, "sites": planted})
    return records


def _mutate(seq: np.ndarray, rate: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Substitution errors; returns (sequence, quality) as ASCII arrays."""
    qual = np.full(seq.shape, ord("F"), dtype=np.uint8)
    if rate > 0:
        hit = rng.random(seq.shape) < rate
        if hit.any():
            idx = np.searchsorted(np.frombuffer(b"ACGT", dtype=np.uint8), seq[hit])
            new = (idx + rng.integers(1, 4, hit.sum())) % 4
            seq = seq.copy()
            seq[hit] = np.frombuffer(b"ACGT", dtype=np.uint8)[new]
            qual[hit] = ord("-")
    return seq, qual


def write_fastqs(out_dir: Path, frags, spots: pd.DataFrame, genome: dict, *,
                 r1_length: int = 50, r2_length: int = 150, error_rate: float = 0.002,
                 seed: int = 0, chunk: int = 200_000) -> dict:
    """Reads for the fragments (one pair per read pair of column 5).

    A fragment [start, end) of the fragment file is a Tn5-shifted insert: the
    read pair covers [start - 4, end + 5), which is what the pipeline has to
    turn back into the fragment.  Reads longer than the insert run into the
    mosaic end of the other side, as on a sequencer.
    """
    rng = np.random.default_rng(seed + 7)
    bc = spots["barcode"].to_numpy()
    k = len(bc[0]) // 2
    prefix_len = 32 + k + 30 + k + 30 + len(ME_SEQUENCE)
    tail_len = r2_length - prefix_len
    if tail_len < 15:
        raise ValueError(f"R2 length {r2_length} leaves a genomic tail of {tail_len} nt")
    prefixes = np.array([np.frombuffer((LINKERS[0] + b[:k] + LINKERS[1] + b[k:] + LINKERS[2]
                                        + ME_SEQUENCE).encode(), dtype=np.uint8) for b in bc])
    sizes = {c: len(s) for c, s in genome.items()}
    # the adapter a read runs into past the insert, then filler
    through = np.frombuffer((ME_REVCOMP + "G" * max(r1_length, tail_len)).encode(),
                            dtype=np.uint8)
    comp = np.zeros(256, dtype=np.uint8)
    for a, b in zip(b"ACGTN", b"TGCAN"):
        comp[a] = b

    chrom_names = frags.chroms
    order = np.repeat(np.arange(len(frags)), frags.count)
    rng.shuffle(order)
    # which end read 1 starts from: a property of the molecule, shared by its duplicates
    flipped = rng.random(len(frags)) < 0.5
    n_pairs = skipped = 0
    with gzip.open(out_dir / "R1.fastq.gz", "wb", compresslevel=3) as f1, \
            gzip.open(out_dir / "R2.fastq.gz", "wb", compresslevel=3) as f2:
        for lo in range(0, len(order), chunk):
            b1, b2 = [], []
            for i in order[lo:lo + chunk]:
                c = chrom_names[frags.chrom[i]]
                a, z = int(frags.start[i]) - 4, int(frags.end[i]) + 5
                if a < 0 or z > sizes[c]:
                    skipped += 1
                    continue
                insert = genome[c][a:z]
                if flipped[i]:
                    insert = comp[insert][::-1]
                n = len(insert)
                r1 = insert[:r1_length] if n >= r1_length else np.concatenate(
                    [insert, through[:r1_length - n]])
                other = comp[insert][::-1]
                tail = other[:tail_len] if n >= tail_len else np.concatenate(
                    [other, through[:tail_len - n]])
                r2 = np.concatenate([prefixes[frags.barcode[i]], tail])
                r1, q1 = _mutate(r1, error_rate, rng)
                r2, q2 = _mutate(r2, error_rate, rng)
                name = b"@sim:%d:%d" % (i, n_pairs)
                b1 += [name, b" 1\n", r1.tobytes(), b"\n+\n", q1.tobytes(), b"\n"]
                b2 += [name, b" 2\n", r2.tobytes(), b"\n+\n", q2.tobytes(), b"\n"]
                n_pairs += 1
            f1.write(b"".join(b1))
            f2.write(b"".join(b2))
    return {"read_pairs": n_pairs, "skipped_at_contig_ends": skipped, "r1_length": r1_length,
            "r2_length": r2_length, "genomic_start": prefix_len, "genomic_tail": tail_len,
            "error_rate": error_rate}


def write_image(out_dir: Path, spots: pd.DataFrame, *, rows: int, cols: int, spot_um: float,
                pitch_um: float, margin: float = 0.0, rotation: float = 0.0,
                nuclei_per_spot: float = 6.0, seed: int = 0) -> dict:
    """A synthetic brightfield image of the simulated section (image.png).

    The tissue is drawn where the simulated spots are under tissue, with a smooth
    outline, stain texture and dark nuclei; truth/nuclei.tsv holds the number of
    nuclei drawn inside every spot.

    Without margin and rotation the image is cropped to the array: its corners
    are the outer corners of the array (registration mode `cropped`).  With a
    margin (as a fraction of the array) or a rotation (degrees) the array sits
    inside a larger, turned field of view and landmarks.csv lists the centres of
    the four corner spots (registration mode `landmarks`).
    """
    import cv2
    from scipy import ndimage as ndi

    rng = np.random.default_rng([int(seed), 4242])
    width_um = (cols - 1) * pitch_um + spot_um
    height_um = (rows - 1) * pitch_um + spot_um
    scale = min(1.0, 2400.0 / max(width_um, height_um))              # pixels per micrometre
    W, H = int(round(width_um * scale)), int(round(height_um * scale))
    tissue = np.zeros((rows, cols), dtype=np.float32)
    under = spots["in_tissue"].to_numpy() > 0
    tissue[spots["array_row"].to_numpy()[under], spots["array_col"].to_numpy()[under]] = 1.0

    # every spot owns one pitch cell; the outer half gaps are cut off to get the array frame
    cell = max(int(round(pitch_um * scale)), 2)
    big = np.kron(tissue, np.ones((cell, cell), dtype=np.float32))
    half_gap = int(round((pitch_um - spot_um) * scale / 2.0))
    if half_gap:
        big = big[half_gap:-half_gap, half_gap:-half_gap]
    big = cv2.resize(big, (W, H), interpolation=cv2.INTER_LINEAR)
    mask = ndi.gaussian_filter(big, sigma=0.45 * cell) > 0.5

    coarse = ndi.gaussian_filter(rng.normal(size=(H, W)), sigma=cell * 0.8)
    coarse /= (np.abs(coarse).max() + 1e-9)
    fine = rng.normal(size=(H, W))
    paper = np.array([236.0, 234.0, 228.0])
    stain = np.array([214.0, 150.0, 190.0])
    img = np.empty((H, W, 3), dtype=np.float32)
    img[:] = paper
    img += rng.normal(scale=2.5, size=(H, W, 1))
    body = stain[None, None, :] + 22.0 * coarse[:, :, None] + 7.0 * fine[:, :, None]
    img[mask] = body[mask]

    # nuclei: dark discs inside the tissue; those whose centre lies in a spot are counted
    radius = max(3.5 * scale, 1.6)
    counts = np.zeros((rows, cols), dtype=np.int64)
    rr, cc = np.nonzero(tissue > 0)
    layer = np.zeros((H, W), dtype=np.float32)
    for r, c in zip(rr, cc):
        for _ in range(int(rng.poisson(nuclei_per_spot * (pitch_um / spot_um) ** 2))):
            x_um = c * pitch_um + spot_um / 2 + (rng.random() - 0.5) * pitch_um
            y_um = r * pitch_um + spot_um / 2 + (rng.random() - 0.5) * pitch_um
            x, y = x_um * scale, y_um * scale
            if not (0 <= x < W and 0 <= y < H) or not mask[int(y), int(x)]:
                continue
            cv2.circle(layer, (int(round(x)), int(round(y))), int(round(radius)), 1.0, -1,
                       lineType=cv2.LINE_AA)
            inside = (0 <= x_um - c * pitch_um <= spot_um) and (0 <= y_um - r * pitch_um <= spot_um)
            counts[r, c] += int(inside)
    layer = ndi.gaussian_filter(layer, sigma=0.6)[:, :, None]
    img = img * (1 - layer) + np.array([70.0, 45.0, 120.0])[None, None, :] * layer

    info = {"image": "image.png", "um_per_px": 1.0 / scale, "registration": "cropped",
            "nuclei": int(counts.sum())}
    if margin > 0 or rotation != 0:
        # array frame -> field of view: turn about the centre, then add the margin
        pad = int(round(margin * max(W, H)))
        theta = np.deg2rad(rotation)
        cos, sin = np.cos(theta), np.sin(theta)
        corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=float) - [W / 2, H / 2]
        turned = corners @ np.array([[cos, sin], [-sin, cos]])
        span = turned.max(axis=0) - turned.min(axis=0)
        W2, H2 = int(np.ceil(span[0])) + 2 * pad, int(np.ceil(span[1])) + 2 * pad
        A = np.array([[cos, -sin, W2 / 2 - cos * W / 2 + sin * H / 2],
                      [sin, cos, H2 / 2 - sin * W / 2 - cos * H / 2]])
        img = cv2.warpAffine(img, A, (W2, H2), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(paper))
        outside = cv2.warpAffine(np.ones((H, W), np.float32), A, (W2, H2)) < 0.5
        img[outside] += rng.normal(scale=2.5, size=(int(outside.sum()), 1))
        with open(out_dir / "landmarks.csv", "w") as fh:
            fh.write("row,col,x_px,y_px,anchor\n")
            for r, c in ((0, 0), (0, cols - 1), (rows - 1, cols - 1), (rows - 1, 0)):
                x = (c * pitch_um + spot_um / 2) * scale
                y = (r * pitch_um + spot_um / 2) * scale
                px, py = A @ np.array([x, y, 1.0])
                fh.write(f"{r},{c},{px:.2f},{py:.2f},center\n")
        info.update(registration="landmarks", landmarks="landmarks.csv", margin=margin,
                    rotation_deg=rotation)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / "image.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    table = spots[["barcode", "array_row", "array_col"]].copy()
    table["nuclei"] = counts[table["array_row"].to_numpy(), table["array_col"].to_numpy()]
    table.to_csv(out_dir / "truth" / "nuclei.tsv", sep="\t", index=False)
    info["size_px"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return info


def simulate(outdir: str | Path, *, rows: int = 30, cols: int = 30, domains: int = 4,
             mean_fragments: float = 3000.0, frip: float = 0.35, genome_mb: float | None = None,
             n_peaks: int | None = None, duplicate_mean: float = 1.4,
             spot_um: float = 50.0, pitch_um: float | None = None,
             depleted: int = 0, depletion: float = 0.6, enriched: int = 0,
             enrichment: float = 2.0, partial: int = 0, leakage: float = 0.0,
             dropout: float = 0.0, fastq: bool = False, r1_length: int = 50,
             r2_length: int = 150, error_rate: float = 0.002, motifs: bool = True,
             build_index: bool = True, threads: int = 4, seed: int = 0,
             sample_seed: int | None = None, condition_fold: float = 1.0,
             condition_fraction: float = 0.05, image: bool = False, image_margin: float = 0.0,
             image_rotation: float = 0.0, log=print) -> dict:
    """Write a synthetic data set; returns a summary (also truth/simulation.json).

    Samples of one experiment share `seed` (genome, barcodes, peaks, domain
    markers) and differ in `sample_seed`; `condition_fold` makes a sample a
    treated one (see artifacts.simulation.synthetic_dataset).
    """
    out = Path(outdir)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    ref_dir = out / "reference"
    pitch_um = pitch_um or 2.0 * spot_um
    genome_mb = genome_mb or (12.0 if fastq else 90.0)
    total = int(genome_mb * 1e6)
    chrom_sizes = {"chr1": int(total * 0.45), "chr2": int(total * 0.33),
                   "chr3": total - int(total * 0.45) - int(total * 0.33)}
    n_peaks = n_peaks or max(200, int(round(genome_mb * 44)))
    per_domain = max(10, n_peaks // (4 * max(domains, 1)))

    bc_rows = channel_barcodes(rows, seed=seed)
    bc_cols = channel_barcodes(cols, seed=seed + 1)
    barcodes = [b2 + b1 for b2 in bc_rows for b1 in bc_cols]          # row-major, BC2 + BC1
    frags, spots, truth = sim.synthetic_dataset(
        rows, cols, n_domains=domains, n_peaks=n_peaks, n_marker_per_domain=per_domain,
        mean_fragments=mean_fragments, frip=frip, chrom_sizes=chrom_sizes,
        duplicate_mean=duplicate_mean, seed=seed, barcodes=barcodes, spot_um=spot_um,
        pitch_um=pitch_um, sample_seed=sample_seed, condition_fold=condition_fold,
        condition_fraction=condition_fraction)
    art_seed = seed if sample_seed is None else seed * 1000 + sample_seed + 1
    spec = sim.random_spec(rows, cols, n_depleted=depleted, depletion=depletion,
                           n_enriched=enriched, enrichment=enrichment, n_partial=partial,
                           leakage=leakage, dropout=dropout, seed=art_seed,
                           avoid_edges=min(3, max(0, min(rows, cols) // 6)))
    injected = bool(spec.depletion or spec.enrichment or spec.partial or leakage or dropout)
    truth_channels = pd.DataFrame(columns=["axis", "index", "artifact", "efficiency"])
    truth_spots = None
    if injected:
        frags, truth_channels, truth_spots = sim.inject(frags, spots, spec)
    log(f"simulated {len(frags):,} fragments ({int(frags.count.sum()):,} read pairs) on a "
        f"{rows} x {cols} array, {domains} domains, {n_peaks:,} peaks, "
        f"{genome_mb:g} Mb genome")

    write_fragments(out / "fragments.tsv.gz", frags)
    with open(out / "whitelist.csv", "w") as fh:
        for r in range(rows):
            for c in range(cols):
                # label XxY: X counts rows from the bottom, Y columns from the left
                fh.write(f"{bc_rows[r]}{bc_cols[c]},{rows - r}x{c + 1}\n")
    spots[["barcode", "array_row", "array_col", "in_tissue", "tissue_overlap", "x_um",
           "y_um"]].to_csv(out / "positions.csv", index=False)

    reference = write_annotation(ref_dir, truth, seed=seed)
    t = truth["peaks"].copy()
    t["marker_of_domain"] = np.where(t["marker_of_domain"] >= 0, t["marker_of_domain"] + 1, 0)
    t.to_csv(out / "truth" / "peaks.tsv", sep="\t", index=False)
    truth_table = spots[["barcode", "array_row", "array_col"]].copy()
    truth_table["domain"] = np.where(truth["domains"] >= 0, truth["domains"] + 1, 0)
    truth_table["expected_fragments"] = truth["depth"]
    if truth_spots is not None:
        extra = truth_spots.drop(columns=[c for c in ("barcode", "array_row", "array_col")
                                          if c in truth_spots.columns])
        truth_table = pd.concat([truth_table, extra.reset_index(drop=True)], axis=1)
    truth_table.to_csv(out / "truth" / "spots.tsv", sep="\t", index=False)
    truth_channels.to_csv(out / "truth" / "channels.tsv", sep="\t", index=False)

    summary = {"array": [rows, cols], "domains": domains, "peaks": n_peaks,
               "marker_peaks_per_domain": per_domain, "fragments": int(len(frags)),
               "read_pairs": int(frags.count.sum()), "chrom_sizes": chrom_sizes,
               "artifacts": {"depletion": spec.depletion, "enrichment": spec.enrichment,
                             "partial": spec.partial, "leakage": leakage, "dropout": dropout},
               "seed": seed, "sample_seed": sample_seed, "condition_fold": condition_fold,
               "condition_responsive_peaks": int(truth["peaks"]["condition_responsive"].sum())}
    config = {
        "sample_id": out.name or "simulated", "chemistry": "dbit_atac",
        "input": {"whitelist": str(out / "whitelist.csv")},
        "reference": dict(reference, genome="simulated", genome_size=total),
        "geometry": {"rows": rows, "columns": cols, "spot_width_um": spot_um,
                     "pitch_um": pitch_um},
        "qc": {"min_fragments": int(max(100, mean_fragments * 0.2))},
        "execution": {"outdir": str(out / "results"), "threads": threads},
    }
    if fastq:
        genome = random_genome(chrom_sizes, seed)
        if motifs:
            summary["motifs"] = write_motifs(ref_dir / "motifs.jaspar", genome, truth, seed=seed)
            config["reference"]["motifs"] = str(ref_dir / "motifs.jaspar")
        fasta = ref_dir / "genome.fa"
        write_fasta(fasta, genome)
        config["reference"]["fasta"] = str(fasta)
        fq = write_fastqs(out, frags, spots, genome, r1_length=r1_length, r2_length=r2_length,
                          error_rate=error_rate, seed=seed)
        summary["fastq"] = fq
        log(f"wrote {fq['read_pairs']:,} read pairs (R1 {r1_length} nt, R2 {r2_length} nt, "
            f"genomic tail {fq['genomic_tail']} nt from position {fq['genomic_start']})")
        if build_index:
            from .reference import mkref
            meta = mkref(ref_dir, genome="simulated", fasta=fasta,
                         chrom_sizes=ref_dir / "chrom.sizes", tss=ref_dir / "tss.bed",
                         genes=ref_dir / "genes.bed",
                         motifs=config["reference"].get("motifs"), genome_size=total, log=log)
            config["reference"] = {"path": str(ref_dir)}
            summary["reference"] = meta.get("files")
        config["input"].update(r1=str(out / "R1.fastq.gz"), r2=str(out / "R2.fastq.gz"))
    else:
        config["input"].update(fragments=str(out / "fragments.tsv.gz"))
    if image:
        # tissue is called from the image, so the spatial module is exercised
        info = write_image(out, spots, rows=rows, cols=cols, spot_um=spot_um, pitch_um=pitch_um,
                           margin=image_margin, rotation=image_rotation,
                           seed=seed if sample_seed is None else seed * 1000 + sample_seed + 1)
        summary["image"] = info
        config["input"]["image"] = str(out / "image.png")
        if info["registration"] == "landmarks":
            config["spatial"] = {"registration": {"mode": "landmarks",
                                                  "landmarks_file": str(out / "landmarks.csv")}}
        log(f"image: {info['size_px'][0]} x {info['size_px'][1]} px, "
            f"{info['um_per_px']:.2f} um/px, registration {info['registration']}, "
            f"{info['nuclei']:,} nuclei inside spots")
    else:
        # the true tissue calls stand in for an image
        config["input"]["positions"] = str(out / "positions.csv")
    import yaml
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (out / "truth" / "simulation.json").write_text(json.dumps(summary, indent=2, default=str)
                                                   + "\n")
    log(f"configuration: {out / 'config.yaml'}  (spatacflow run --config {out / 'config.yaml'})")
    return summary
