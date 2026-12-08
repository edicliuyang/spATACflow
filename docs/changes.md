# Changes from version 0.6.0

Version 1.0 keeps the step implementations of 0.6.0 for barcode extraction, alignment, fragment generation, tissue detection, image orientation and channel QC, and puts them behind one workflow engine. Everything from spatial QC flags onwards is new. Version 0.6.0 is not modified by installing 1.0; the two can be used side by side.

## What a 0.6.0 user has to change

| 0.6.0 | 1.0 |
|---|---|
| `spatacflow count --id ... --r1 ... --genome ... --index ...` | `spatacflow run --config run.yaml`, or the same inputs as options (`--r1`, `--r2`, `--image`, `--reference`, `--outdir`) |
| `config/config.sh`, flat YAML keys | YAML with sections ([configuration.md](configuration.md)). The 0.6.0 files are not read |
| genome FASTA, chromap index, TSS BED given one by one | a reference directory made once by `spatacflow mkref`; single files can still be given under `reference:` |
| steps 1 to 6, `--start-from <number>` | named stages, `--from <stage>`; `scripts/run_pipeline.sh` also accepts `--start-from <stage>` |
| `pipeline/run_pipeline.sh` with its own implementation of the steps | `scripts/run_pipeline.sh` only starts `spatacflow run`: one engine, one set of records |
| results in `<outdir>/` and `<tissue-out>/` | results in `<outdir>/outs/`, in one folder per module ([outputs.md](outputs.md)) |
| `channel_qc.csv`, `channel_factors.csv`, `channel_qc.json` | `outs/artifacts/channel_qc.tsv`, `channel_efficiency.tsv` (per spot), `artifact_summary.json`; the factors of the correction model are in `correction_factors.tsv` |
| `step1_metrics.json`, `step3_metrics.json` | `barcode_metrics.json`, `fragment_metrics.json` |
| static `web_summary.html` | interactive `web_summary.html` with the tabs Overview, Spatial QC, Artifacts and Analysis |

File names that mean the same thing are unchanged: `fragments.tsv.gz`, `fragments_tissue.tsv.gz`, `barcode_counts.tsv`, `barcode_layout.csv`, `tissue_positions.csv`, `tissue_barcodes.txt`, `orientation.json`, `summary_metrics.json`, `alarms.json`.

## Behaviour that differs

- **Genomic start of read 2.** The default was position 117. It is now `auto`: the end of the Tn5 mosaic end is located in each read. For the standard design that is position 127, so reads are 10 nt shorter and no longer carry mosaic-end bases. Fragment coordinates of a rerun can therefore differ slightly from a 0.6.0 run. Set `barcode.genomic_start: 117` to reproduce 0.6.0.
- **`barcode_layout.csv`** now has the columns `barcode, barcode_A, barcode_B, row, col, x_um, y_um`, and the same format is accepted as input (`input.layout`). In 0.6.0 the table used `array_row`, `array_col`, `bc2`, `bc1` and carried tissue calls; tissue calls are now in `spatial/tissue_positions.csv` and `qc/spot_qc.tsv`.
- **Tissue detection** fills regions enclosed by tissue. Switch this off with `spatial.tissue_flags: "--no-fill-interior"` to reproduce 0.6.0.
- **Image registration** can use landmarks or look for the channel pattern; `cropped`, the only mode of 0.6.0, remains the default.
- **Channel correction** by default comes from a negative-binomial model with a smooth spatial term. `artifact.method: robust` uses the two-sided median estimator of 0.6.0. The channel statuses of 0.6.0 are still reported.
- **Lane repair is off by default.** In 0.6.0 a run with a dead channel wrote, unless `--lane-repair off` was given, an extra fragment file in which the spots of that channel were filled with fragments copied from neighbouring lanes. Version 1.0 writes it only with `artifact.lane_repair: true` (or `spatacflow artifact --lane-repair`), to `outs/lane_repair/`. As before, the measured files and all statistics of the run are untouched. The rule differs ([artifacts.md](artifacts.md#45-lane-repair-optional)):
  - weak channels (`low`) and the depleted stretch of partly failed channels are topped up, in addition to failed channels being filled. `artifact.lane_repair_fill: [failed]` gives the 0.6.0 selection;
  - a donor lane must have status `ok` and an efficiency estimate between 0.67 and 1.5;
  - with tissue calls, a donor spot on the other side of the tissue edge is not used. In 0.6.0 such a spot got the mean of both donors, so the repaired file did not depend on the image; now it does;
  - the table of repaired spots is `lane_repair.tsv` (it was `lane_repair.csv`) and has the new status `topped_up`.

  A repaired file of 1.0 is therefore not identical to one of 0.6.0 for the same sample.

## New in 1.0

- A read can be given as several FASTQ files, one per lane.
- 10x libraries: the orientation of the barcode read is found from the first reads, and the barcode list can be gzipped.
- Sequencing saturation and per-barcode correction and fragment statistics.
- Per-spot QC metrics and non-exclusive flags, with thresholds that can be changed without repeating earlier stages.
- Stripe, segment and local-outlier detection; exact fragment sharing as a candidate leakage signal; contamination score per spot.
- Peak calling, peak, bin and gene-activity matrices, BigWig tracks, optional peaks per domain.
- Embedding, clusters, spatial domains, marker peaks and genes, spatially variable features with an artifact screen, motif enrichment and activity, signature scores.
- Multi-sample integration and replicate-level comparison of conditions.
- `spatacflow simulate`: synthetic arrays with known truth, optionally with reads, an image and injected artifacts.
- `spatacflow status`, `--dry-run`, `--until`, `--force`, and settings on the command line with `--set`.
