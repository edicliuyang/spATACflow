# Configuration

A run is described by a YAML file. [`configs/dbit_50um.yaml`](../configs/dbit_50um.yaml) lists every setting with its default and a comment, and is the reference for this page; a run file only needs the settings that differ. The other presets are [`configs/dbit_10um.yaml`](../configs/dbit_10um.yaml) and [`configs/10x_atac.yaml`](../configs/10x_atac.yaml).

## Where a setting comes from

Later sources replace earlier ones:

1. the chemistry preset (`chemistry: dbit_atac` or `10x_atac`);
2. the configuration file given with `--config`. When `--config` is left out and `--outdir` is an existing run directory, the settings that run was last started with are used (`<outdir>/config.resolved.yaml`);
3. command-line options (`--fragments`, `--min-fragments`, ...) and `--set section.key=value`, which can be repeated.

Every real invocation writes the settings it used to `<outdir>/config.resolved.yaml`. A module command with a new option (for example `spatacflow artifact --method robust`) therefore changes the setting for later commands on that run directory as well. `--dry-run` writes nothing.

Unknown keys and values out of range are errors that name the setting; nothing is started.

## Sections

| Section | Contents |
|---|---|
| `sample_id`, `chemistry` | name shown in the report; `dbit_atac` or `10x_atac` |
| `input` | `r1`, `r2` (`r3` for 10x), each one FASTQ file or a list with one file per lane; `image`, `whitelist`, `layout`, or the later starting points `fragments`, `positions`, `peaks` |
| `reference` | `path` of a directory made by `spatacflow mkref`, or single files: `fasta`, `chromap_index`, `gtf`, `tss`, `genes`, `chrom_sizes`, `blacklist`, `peaks`, `motifs`, `genome_size` |
| `barcode` | positions of the two barcode blocks in read 2, start of the genomic part (`genomic_start: auto`), correction limits; for 10x the `orientation` of the barcode read |
| `geometry` | `rows`, `columns`, `spot_width_um`, `pitch_um` |
| `alignment` | `min_mapq`, `tn5_shift`, `retain_duplicate_counts`, `max_insert_size` |
| `spatial` | image `orientation`, `registration` (mode, model, landmark file), tissue-call thresholds, `nuclei`, manual `overrides` |
| `qc` | flag thresholds and `exclude_flags` |
| `artifact` | which detections run, `correction`, `method`, `min_confidence`, and the optional `lane_repair` |
| `analysis` | peak calling, counting, matrices, clustering, domains, spatial test, motifs, signatures |
| `execution` | `outdir`, `threads`, `resume`, `keep_intermediate` |

## Starting points

| Given | Stages that run |
|---|---|
| `input.r1` and `input.r2` | everything from barcode extraction |
| `input.fragments` | Module 1 is skipped; the fragment file is read in place and never changed |
| `input.fragments` and `input.positions` | Modules 1 and 2 are skipped; tissue calls come from the table |
| `input.image` | Module 2 runs; without an image and without `positions` no spot is called off tissue |
| `input.peaks` | no peak calling; this peak set is used |

A sample sequenced on several lanes is given as lists, with the lanes in the same order for every read. On the command line the option is repeated (`--r1 L001_R1.fastq.gz --r1 L002_R1.fastq.gz`).

```yaml
input:
  r1: [S1_L001_R1.fastq.gz, S1_L002_R1.fastq.gz]
  r2: [S1_L001_R2.fastq.gz, S1_L002_R2.fastq.gz]
```

The lanes are read one after the other. A lane whose files hold different numbers of reads stops the run and is named, and the check before the run reports lanes that are listed in a different order for one of the reads.

## The array

The array is described by the whitelist or by a layout file.

- **Whitelist** (default: the bundled 50 × 50 DBiT whitelist): rows and columns are taken from the two barcode blocks, in whitelist order.
- **Layout file** (`input.layout`): one line per spot, `barcode,barcode_A,barcode_B,row,col,x_um,y_um`. Use it for chips whose channel order or geometry differs from the whitelist order, for rectangular arrays, and for other channel widths. Every run writes the layout it used to `outs/barcode_layout.csv` in this format.

`geometry.spot_width_um` and `geometry.pitch_um` set the physical size when no layout file gives coordinates. For 10 µm channels see `configs/dbit_10um.yaml`.

## Image registration

`spatial.registration.mode`:

- `cropped` (default): the image is cropped to the array, so the array corners are the image corners. Use this mode only when that is exactly true. On the five published DBiT images tested, it misplaced the array on all five: four images extended beyond the array, and one was mirrored.
- `landmarks`: a CSV of points whose array position and pixel position are both known, `row,col,x_px,y_px[,anchor]` (see [`examples/landmarks.csv`](../examples/landmarks.csv)): fiducials, channel crossings, or the corners of the array. Rows and columns may be fractional; `anchor` is `center` (default, the centre of that spot) or `corner` (its top-left corner). Three or more landmarks fit an affine transform, two or more a similarity (`spatial.registration.model`).
- `auto`: the channel pattern is looked for in the image (periodic stripes at the channel pitch along both axes). When no convincing grid is found, the image is treated as cropped and that is recorded. This mode has not been validated on real images. Tissue outlines alone do not fix the position of the array, so nothing is registered from the tissue.

For `landmarks` and `auto` the image is resampled into the frame of the array (`image_registered.png`), so that every later step works on one kind of image. The fitted transform, its residuals and a QA verdict are written to `outs/spatial/registration.json`; `grid_overlay.png` shows the spots on the image.

`spatial.orientation: auto` compares the tissue found on the image with the fragments per spot and turns or mirrors the image when another orientation clearly fits better; `fixed` uses the image as supplied; an operation name (`flip_tb`, `rot90cw`, ...) applies that operation.

Manual tissue calls: `spatial.overrides` names a CSV `row,col,action` with `add` or `remove` ([`examples/overrides.csv`](../examples/overrides.csv)). The changes are logged in `outs/spatial/overrides_applied.json`.

## QC thresholds

`qc.min_fragments`, `qc.min_tss`, `qc.min_frip`, `qc.min_tissue_overlap`, `qc.max_contamination` and `qc.outlier_z` set the flags; `qc.exclude_flags` lists the flags that take a spot out of the analysis. Changing any of them redoes only the flag step and what depends on it:

```bash
spatacflow qc --outdir results/S1 --min-fragments 500 --set qc.exclude_flags="[MISSING, OFF_TISSUE, LOW_DEPTH, CHANNEL_ARTIFACT]"
```

## Lane repair

Off by default. When it is on, the run also writes `outs/lane_repair/` with a second fragment file in which failed channels are filled and weak channels are topped up with fragments copied from neighbouring lanes. The measured files and every other result of the run stay as they are. The rule and its limits are described in [artifacts.md](artifacts.md#45-lane-repair-optional).

| Setting | Default | Meaning |
|---|---|---|
| `artifact.lane_repair` | `false` | write the repaired file; needs `artifact.detect_channels` and an array |
| `artifact.lane_repair_fill` | `[failed, low, partial]` | channel statuses that are repaired; `[failed]` fills failed lanes only, as version 0.6.0 did |
| `artifact.lane_repair_max_gap` | 3 | most lanes between the two donor lanes; wider bands are not repaired |
| `artifact.lane_repair_seed` | 0 | seed of the draw of copied fragments |

```bash
spatacflow artifact --outdir results/S1 --lane-repair       # add it to a finished run
spatacflow report   --outdir results/S1                     # then refresh the report
spatacflow run --config S1.yaml --set artifact.lane_repair=true
```

Changing one of these settings redoes the repair only. `--no-lane-repair` switches the step off again; files already in `outs/lane_repair/` are not deleted.

## Analysis settings worth knowing

| Setting | Default | Meaning |
|---|---|---|
| `analysis.peak_caller` | `macs3` | `builtin` needs no external tool and is coarser; `none` with `input.peaks` |
| `analysis.count_mode` | `cutsites` | count Tn5 insertion sites; `fragments` counts overlapping fragments |
| `analysis.resolution` | 0.8 | Leiden resolution |
| `analysis.scale_components` | `false` | LSI components keep the weight of their singular value; `true` gives each unit variance (Signac / ArchR convention). See [methods](methods.md#embedding) |
| `analysis.spatial_weight` | 0.3 | share of the array graph in the domain graph; 0 gives domains from chromatin alone |
| `analysis.spatial_refine` | `false` | also write domains smoothed over array neighbours |
| `analysis.spatial_permutations` | 50 | permutations for the null of Moran's I; 0 uses the normal approximation, which is not calibrated for sparse peaks |
| `analysis.spatial_radius` | 2 | neighbourhood of Moran's I in array steps |
| `analysis.artifact_aware` | `true` | screen spatially variable features against the artifact results |
| `analysis.domain_peaks` | `false` | also call peaks per domain |
| `analysis.signatures` | none | CSV `signature,gene[,weight]` for signature scores ([`examples/signatures.csv`](../examples/signatures.csv)) |

## 10x mode

`chemistry: 10x_atac` is a preset without an array. The stages `layout`, `tissue`, `nuclei`, `tissue_fragments` and `artifact` do not run; barcodes are cells and domains are clusters. Metrics that describe an array or the channel barcodes of a chip are reported as not applicable, and the report shows the Overview and Analysis tabs only.

From reads, a 10x run needs three reads and the barcode list of the chemistry ([`configs/10x_atac.yaml`](../configs/10x_atac.yaml)):

| Setting | Contents |
|---|---|
| `input.r1`, `input.r3` | the two genomic reads |
| `input.r2` | the 16-nt barcode read. The `I1` files (sample index) are not used |
| `input.whitelist` | the barcode list of the chemistry, plain or `.gz`. For 10x scATAC it is `737K-cratac-v1.txt`, which comes with Cell Ranger ATAC (`lib/python/atac/barcodes/`) |
| `barcode.orientation` | `auto` (default), `forward` or `reverse_complement` |

The barcode read is an index read. Depending on the sequencer it holds the barcode as it stands in the list or its reverse complement. With `auto`, the first 200,000 barcode reads are compared with the list both ways and the orientation that matches is used; `barcode_metrics.json` records the choice and both match rates. Barcodes are written as they stand in the list in either case, without a `-1` suffix. If neither orientation matches 20% of the reads, the list does not fit the reads and the run stops; setting the orientation by hand runs it anyway.

- Cells are the barcodes that pass the QC thresholds (`qc.min_fragments`, `min_tss`, `min_frip`). There is no cell calling from the barcode-rank curve.
- The correction table for a list of 737,000 barcodes takes about a minute to build and about 6 GB of memory (measured on a simulated sample).
- This mode has been run from a fragment file, from 10x-style reads derived from a simulated sample, and from the FASTQs of two 10x Genomics instrument runs (PBMC 1k and 5k, Next GEM v1.1). For the instrument runs, fragments matched Cell Ranger ATAC 2.0 with a fragment Jaccard of 0.965 over all barcodes.

## Reference directory

```bash
spatacflow mkref --genome hg38 --fasta genome.fa --gtf genes.gtf \
    --blacklist blacklist.bed --motifs motifs.jaspar --genome-size hs --outdir /refs/hg38
```

The directory holds `reference.json`, the chromap index, `chrom.sizes`, `tss.bed`, `genes.bed`, and the optional blacklist, motif file and reference peaks. `--reference /refs/hg38` or `reference.path` then fills in every path; a bare name is looked up under `$SPATACFLOW_REFERENCES`. Without a FASTA no index is built and the reference still serves runs that start from a fragment file. Motif enrichment and activity need both the FASTA and the motif file.
