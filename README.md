# spATACflow 1.0

A modular, end-to-end workflow for **spatial ATAC-seq** (DBiT-style barcode arrays): from FASTQ files and a tissue image to fragments, tissue calls, per-spot quality flags, an analysis of barcode-channel artifacts, peaks and count matrices, spatial domains, marker and spatially variable peaks, motif activity, multi-sample comparison, and one interactive report.

Every module can be run on its own. A run can start from reads, from an existing fragment file, or from fragments plus tissue calls, and a finished stage is not repeated unless its inputs or settings change.

| Module | Command | What it does |
|---|---|---|
| 1. Preprocessing | `spatacflow count` | barcode extraction and correction, chromap alignment, Tn5 shift, duplicate collapsing per barcode, fragment file, sequencing saturation |
| 2. Spatial image processing | `spatacflow spatial` | array layout, image registration, tissue detection, tissue cover per spot, optional nuclei counts, manual adjustments |
| 3. Spatial QC | `spatacflow qc` | per-spot metrics (fragments, TSS enrichment, FRiP, nucleosome signal, ...) and non-exclusive flags |
| 4. Artifacts | `spatacflow artifact` | channel efficiency, stripes and local outliers, exact fragment sharing (candidate leakage), correction factors; optionally a repaired fragment file (lane repair) |
| 5. Features | `spatacflow analyze` | pseudobulk peaks (MACS3), peak / bin / gene-activity matrices, BigWig tracks |
| 6. Analysis | `spatacflow analyze` | TF-IDF, LSI, UMAP, Leiden clusters, spatial domains, marker peaks, Moran's I with an artifact screen, motif enrichment and activity, signature scores |
| 7. Integration | `spatacflow aggregate` | consensus peaks, joint embedding, optional Harmony, replicate-level comparison of conditions |

Also: `spatacflow run` (everything), `mkref` (reference directory), `simulate` (synthetic arrays with known truth), `report`, `status`.

## Installation

```bash
conda env create -f environment.yml      # or mamba / micromamba; external tools and Python packages
conda activate spatacflow
pip install --no-deps -e .               # installs the `spatacflow` command
spatacflow --version
```

- `environment-lite.yml` is a smaller environment for preprocessing and QC only.
- With pip alone, `pip install ".[all]"` installs the Python packages; chromap, samtools, bgzip, tabix and MACS3 must then be on `PATH`. The extras `preprocessing`, `image`, `analysis`, `integration`, `tracks`, `report` and `nuclei` install parts.
- Missing optional tools change what is used, not whether a run works: without MACS3 the built-in peak caller is used, without leidenalg k-means, without umap-learn the LSI coordinates, without pyBigWig a bedGraph. The preflight check of every command says which applies.
- A `Dockerfile` is included. The image has not been built or tested yet.

## Quick start: a simulated sample

No data and no reference are needed; this takes about a minute.

```bash
spatacflow simulate --outdir demo --rows 24 --cols 24 --domains 4 --depleted 2 --leakage 0.03 --seed 1
spatacflow run --config demo/config.yaml --dry-run     # checks inputs and tools, lists the stages
spatacflow run --config demo/config.yaml
spatacflow status --outdir demo/results
```

Open `demo/results/outs/web_summary.html`. `demo/truth/` holds what was simulated (domain of every spot, marker peaks, the channels that were depleted), so every result can be checked. Add `--fastq` to `simulate` to start from reads instead (needs chromap). `bash examples/run_simulated.sh` does the same in one step.

## Running your data

1. Build a reference once per genome (`examples/make_reference.sh`):

   ```bash
   spatacflow mkref --genome hg38 --fasta genome.fa --gtf genes.gtf \
       --blacklist hg38-blacklist.bed --motifs JASPAR_vertebrates.jaspar \
       --genome-size hs --outdir /refs/hg38
   ```

   A blacklist is strongly recommended. Without one, mitochondrial-like regions of the nuclear genome are called as peaks and can come out as the only spatially variable features of a sample.

2. Write a run file. `configs/dbit_50um.yaml` lists every setting with its default; a run file keeps only what differs:

   ```yaml
   sample_id: S1
   chemistry: dbit_atac
   input:
     r1: S1_R1.fastq.gz          # genomic read
     r2: S1_R2.fastq.gz          # barcodes, linkers, mosaic end, genomic tail
     image: S1.tif               # leave out to skip Module 2
   reference:
     path: /refs/hg38
   execution:
     outdir: results/S1
     threads: 16
   ```

3. Run it:

   ```bash
   spatacflow run --config S1.yaml
   # on a cluster: sbatch scripts/run_pipeline.sh S1.yaml     (starts the same command)
   ```

Other starting points:

```bash
# an existing fragment file with tissue calls (Modules 3-6 and the report)
spatacflow run --fragments fragments.tsv.gz --positions tissue_positions.csv \
    --reference /refs/hg38 --outdir results/S1

# 10x Chromium scATAC: no array, so no layout, image, channel or leakage analysis
spatacflow run --config configs/10x_atac.yaml
```

A read sequenced on several lanes is given as a list of files (`r1: [L001_R1.fastq.gz, L002_R1.fastq.gz]`), with the lanes in the same order for every read. For 10x libraries the run finds out from the first reads whether the barcode read is reverse-complemented ([docs/configuration.md](docs/configuration.md#10x-mode)).

Any setting can be given on the command line as `--set section.key=value`. Settings are layered: chemistry preset, then the configuration file, then command-line options. Without `--config`, a command started on an existing run directory uses the settings that run was last started with (`<outdir>/config.resolved.yaml`).

## Working with a run

```bash
spatacflow qc      --outdir results/S1 --min-fragments 500   # only the flags and what depends on them are redone
spatacflow analyze --outdir results/S1 --resolution 1.0
spatacflow artifact --outdir results/S1 --method robust
spatacflow artifact --outdir results/S1 --lane-repair        # also write a repaired fragment file (see Artifacts)
spatacflow report  --outdir results/S1
spatacflow run     --outdir results/S1 --from peaks          # redo from a stage on
spatacflow run     --outdir results/S1 --force analysis --until analysis
```

Stages, in order: `barcodes align fragments layout tissue nuclei saturation tissue_fragments qc_metrics artifact peaks qc_flags matrices analysis tracks domain_peaks lane_repair metrics report`. `lane_repair` is part of a run only when it is switched on.

A stage is skipped when its inputs, its settings and its outputs are unchanged since it last completed; a changed threshold therefore redoes only the stages that use it. A failed stage is recorded, and starting the same command again resumes there. Resume does not notice a change of the code: after an update, use `--from <stage>`.

Before anything runs, a preflight check verifies input files, the reference and the tools each stage needs, and stops with a list of what is missing. `--dry-run` shows that check and the state of every stage without running or writing anything.

## Outputs

Everything is in `<outdir>/outs/`; logs per stage are in `<outdir>/logs/`. The full list is in [docs/outputs.md](docs/outputs.md).

```
outs/
├── web_summary.html             interactive report (one self-contained file)
├── summary_metrics.json         run-level metrics;  alarms.json: their alert levels
├── fragments.tsv.gz             all valid nuclear fragments (column 5 = read pairs)
├── fragments_tissue.tsv.gz      fragments of spots under tissue
├── fragments_filtered.tsv.gz    fragments of spots kept by QC
├── barcode_stats.tsv, fragment_stats.tsv, saturation.tsv
├── barcode_layout.csv           barcode, barcode_A, barcode_B, row, col, x_um, y_um
├── spatial/                     tissue_positions.csv, tissue mask, registration.json, overlays
├── qc/                          spot_metrics.tsv, spot_qc.tsv (flags), TSS profile
├── artifacts/                   channel tables, stripes, fragment sharing, correction_factors.tsv
├── lane_repair/                 only with lane repair: fragments_repaired.tsv.gz, lane_repair.tsv
├── features/                    peaks.bed, peak_matrix.h5ad/.h5, bin and gene-activity matrices, tracks/
├── analysis/                    analysis.h5ad, spots.tsv, marker and spatial peaks, motifs
└── plots/                       static figures (PNG)
```

### Spot flags

A spot can carry several flags (`qc/spot_qc.tsv`): `MISSING`, `OFF_TISSUE`, `LOW_DEPTH`, `LOW_TSS`, `LOW_FRIP`, `CHANNEL_ARTIFACT`, `CONTAMINATION`, or `PASS`. `keep` marks the spots used for analysis: those without a flag listed in `qc.exclude_flags`. By default `CHANNEL_ARTIFACT` and `CONTAMINATION` are reported but do not exclude a spot. Flags that could not be evaluated (for example `OFF_TISSUE` without an image) are listed as such in `qc/qc_summary.json`. Thresholds are applied in a step of their own, so changing one takes seconds and never repeats alignment.

### Artifacts

Module 4 looks for technical effects that follow the barcode channels, and never changes the fragment file:

- **Channel efficiency:** rows and columns that deliver fewer or more fragments than the channels on both sides, including channels that fail along part of their length.
- **Stripes and local outliers:** residual depth after removing a smooth background.
- **Exact fragment sharing:** identical fragments in two spots, in excess of what unrelated spots share, by relation (same row, same column, adjacent, distant, tissue to off-tissue). This is a candidate sign of barcode leakage, not proof of it.
- **Correction:** a penalised negative-binomial model of depth with row, column and smooth spatial terms gives each channel an efficiency with a confidence. Confident effects become size factors stored next to the counts; failed channels are masked. The correction removes, moves and creates no fragment.

Spatially variable peaks are screened against these results: a peak whose pattern runs along one array axis, follows the correction factors, or disappears when flagged channels are left out is marked (not deleted). See [docs/artifacts.md](docs/artifacts.md).

### Lane repair (optional)

A failed channel leaves a row or column of the array empty. With `--lane-repair` (or `artifact.lane_repair: true`) the run also writes `outs/lane_repair/fragments_repaired.tsv.gz`, a second fragment file in which failed channels are filled and weak channels are topped up with fragments copied from the neighbouring lanes. It is off by default.

- The measured fragment files are not changed, and QC, peaks, matrices, domains and tests of the run keep using them.
- Repaired spots are imputed, not measured, and resemble their neighbours by construction. `lane_repair.tsv` lists every one of them. Use the repaired file for maps and tracks, or start a deliberate second run from it, and say which lanes were imputed where results are shown.
- A lane is repaired only when a healthy lane exists on both sides within reach, so a failed lane at the edge of the array stays empty.

The rule, its settings, its limits and a benchmark against simulated truth are in [docs/artifacts.md](docs/artifacts.md#45-lane-repair-optional).

## Several samples

```bash
spatacflow aggregate --samples samples.csv --outdir results/joint \
    --batch-correction harmony --condition-key condition --replicate-key donor
```

`samples.csv` names each finished run and any annotation (`sample,outdir,donor,condition`). The module builds consensus peaks, counts every sample on them, and computes a joint embedding; with Harmony the uncorrected embedding is kept beside the corrected one. Conditions are compared between replicates (pseudobulk per donor or sample with a moderated t-test), never between spots, and the pseudobulk counts are written out for edgeR or DESeq2.

## What has been tested

- `python -m pytest tests` runs 306 tests in a few minutes, including complete runs of simulated samples through the command line (`-m "not slow"` for the unit tests only).
- Complete runs were checked against simulated truth: from reads and from fragments, with and without an image (cropped, and registered by landmarks with rotation), in 10x mode from a fragment file, and four samples through `aggregate`.
- Real DBiT data: five public DBiT spatial ATAC-seq samples were run from their sequencer FASTQs through every module, each with the authors' tissue image. They cover mouse embryo E11 and E13, mouse P21 brain and human tonsil (GEO GSM5238385, GSM6204624, GSM5238386, GSM6043256, GSM5238388); 20–50 µm channels; 50 × 50 and 100 × 100 arrays. Four of the images are brightfield and one is fluorescence. For four of the samples, the fragments were compared with the authors' published fragment files.
- Tissue detection on these real images:
  - The default registration (`cropped`) misplaced the array on all five, with a median spot error of 46–128 spot pitches. `cropped` assumes that the image is the array. In four of the images the array covers only 19–74% of the image width. The fifth image is the array but mirrored.
  - Registration by landmarks on the four corner spots (`landmarks`) placed the grid to within 0.01 pitch. Against the authors' tissue calls it gave a Dice of 0.92–0.97 on the three embryos and 91% agreement on the tonsil.
  - On the fluorescence image (P21 brain), tissue detection did not separate tissue from background. The authors' tissue calls were supplied with `--overrides`.
  - For real images, register by landmarks unless the image is cropped exactly to the array. Check `spatial/grid_overlay.png` before going on.
- One real 50 × 50 sample was also run through lane repair.
- Lane repair was compared with simulated truth for failed, weak and partly failed lanes (`benchmarks/lane_repair_accuracy.py`).
- 10x mode was run from reads:
  - on 10x-style FASTQs derived from a simulated sample (two lanes, a reverse-complemented barcode read and a list of 737,000 barcodes), 99.9% of the simulated fragments came back;
  - on the FASTQs of two 10x Genomics instrument runs (PBMC 1k and 5k, Next GEM v1.1), compared with Cell Ranger ATAC 2.0, the fragment Jaccard index was 0.965 over all barcodes for both.
- Not yet exercised: StarDist and Cellpose nuclei segmentation, and the Docker image.
- The artifact thresholds and the alert levels in `spatacflow/qc/metrics_registry.csv` are starting values calibrated on simulations. The real samples above were run with these defaults.

`benchmarks/` holds the scripts behind the method choices and the manuscript figures ([benchmarks/README.md](benchmarks/README.md)).

## Documentation

- [docs/configuration.md](docs/configuration.md): settings, presets, layout and landmark files
- [docs/outputs.md](docs/outputs.md): every output file
- [docs/methods.md](docs/methods.md): what each module computes
- [docs/artifacts.md](docs/artifacts.md): artifact detection, correction, lane repair and simulation
- [docs/changes.md](docs/changes.md): differences from version 0.6.0

## License

MIT, see `LICENSE`.
