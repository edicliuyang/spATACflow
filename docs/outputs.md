# Outputs

A run directory holds

```
<outdir>/
├── outs/                    results (below)
├── logs/                    pipeline.log and one log per stage
├── config.resolved.yaml     the settings of the last invocation
└── .state/                  one record per stage (status, inputs, settings); used to resume
```

Which files exist depends on where the run started: the Module 1 files need reads, `spatial/` needs an image, motif files need a genome FASTA and a motif file.

## Run level

| File | Contents |
|---|---|
| `web_summary.html` | interactive report, one self-contained file |
| `summary_metrics.json` | run-level metrics; with lane repair also `lane_repair_lanes_repaired`, `lane_repair_lanes_not_repaired`, `lane_repair_spots_filled`, `lane_repair_spots_topped_up` and `lane_repair_copied_fraction` (numbers only, no alert levels) |
| `alarms.json` | each metric with its level (`OK`, `WARN`, `ERROR`, `MISSING` when it could not be computed, `NA` when it does not apply) and a message; thresholds are in `spatacflow/qc/metrics_registry.csv` |
| `run_info.json` | sample, chemistry, version, reference, array geometry, inputs, and every stage with its status and duration |
| `plots/` | `qc_overview.png`, `spatial_qc.png`, `artifacts.png`, `domains.png` |

## Module 1: preprocessing

| File | Contents |
|---|---|
| `fragments.tsv.gz` (+ `.tbi`) | all valid nuclear fragments, including off-tissue spots: `chrom, start, end, barcode, read_pairs`. Coordinates are Tn5-corrected and half-open. Column 5 is the number of read pairs collapsed into the fragment. Never modified by a later stage |
| `barcode_stats.tsv` | per barcode: `reads, exact, corrected, corrected_ambiguous, corrected_fraction` |
| `unmatched_barcodes.tsv` | the most frequent barcode blocks that match no whitelist block |
| `fragment_stats.tsv` | per barcode: `read_pairs, unique_fragments, duplicate_rate, mito_read_pairs, mito_fraction, mean_fragment_length, nucleosome_free_fraction, mononucleosome_fraction` |
| `barcode_counts.tsv` | per barcode: `unique_fragments, read_pairs` |
| `saturation.tsv`, `saturation.json` | unique fragments, saturation and median fragments per spot at fractions of the sequencing depth; rows beyond the actual depth are extrapolated and marked |
| `barcode_metrics.json`, `alignment_metrics.json`, `fragment_metrics.json` | counts of each step. `barcode_metrics.json` of a 10x run also has `barcode_orientation` (`forward` or `reverse_complement`) and `barcode_orientation_check` (reads compared, share matching the whitelist each way, `auto` or `set`); with several lanes it has `lanes` |
| `possorted_bam.bam` (+ `.bai`) | position-sorted alignments |

## Module 2: spatial

| File | Contents |
|---|---|
| `barcode_layout.csv` | `barcode, barcode_A, barcode_B, row, col, x_um, y_um` for every spot of the array |
| `fragments_tissue.tsv.gz` (+ `.tbi`) | fragments of spots under tissue; written when there are tissue calls (an image or `input.positions`) |
| `spatial/tissue_positions.csv` | `barcode, in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres` |
| `spatial/tissue_barcodes.txt` | barcodes under tissue |
| `spatial/registration.json` | registration mode and model, the matrices between array micrometres and image pixels, landmark residuals, QA verdict, orientation |
| `spatial/scalefactors_json.json` | pixel sizes of the images |
| `spatial/tissue_mask.png`, `refined_mask.png` | tissue mask |
| `spatial/tissue_hires_image.png`, `tissue_lowres_image.png` | the image as used |
| `spatial/grid_overlay.png`, `qc_overlay.png` | spots on the image; tissue calls on the image |
| `spatial/orientation.json`, `orientation_maps.png` | what was decided about the image orientation and why |
| `spatial/nuclei.tsv`, `nuclei_counts.tsv`, `nuclei_overlay.png` | with `spatial.nuclei`: nuclei found and nuclei per spot |
| `spatial/overrides_applied.json` | manual tissue calls that were applied |
| other files in `spatial/` | intermediate images and diagnostics of tissue detection |

## Module 3: QC

| File | Contents |
|---|---|
| `qc/spot_metrics.tsv` | one row per spot: position, tissue cover, `fragments`, `read_pairs`, `duplicate_rate`, `tss_enrichment`, `frip`, `nfr_fraction`, `nucleosome_signal`, `blacklist_fraction`, `mito_fraction`, `local_depth_z`, and with nuclei `nuclei`, `fragments_per_nucleus` |
| `qc/spot_qc.tsv` | the metrics plus artifact columns, one 0/1 column per flag, `flags` and `keep`. This is the table every later module reads |
| `qc/qc_metrics.json` | library-level metrics |
| `qc/qc_summary.json` | thresholds used, spots per flag, flags that could not be evaluated, source of FRiP (`preliminary` or `final` peaks) |
| `qc/tss_profile.tsv`, `fragment_lengths.tsv` | aggregate TSS profile and fragment length distribution |
| `qc/preliminary_peaks.bed` | peaks of the built-in caller used for a first FRiP |
| `fragments_filtered.tsv.gz` (+ `.tbi`) | fragments of the spots with `keep = 1` |

## Module 4: artifacts

| File | Contents |
|---|---|
| `artifacts/artifact_summary.json` | everything below in summary |
| `artifacts/channel_qc.tsv` | one row per channel: `status` (`ok`, `low`, `high`, `failed`, `partial`, ...), `efficiency`, confidence, the stretch of a partial failure |
| `artifacts/stripes.tsv`, `segments.tsv`, `local_artifacts.tsv` | channels, stretches of channels and patches whose depth departs from the smooth background |
| `artifacts/fragment_sharing_classes.tsv` | exactly shared fragments by relation of the two spots: observed, expected from the background, excess, enrichment with interval |
| `artifacts/fragment_sharing_distance.tsv`, `fragment_sharing_spots.tsv` | sharing by distance along a channel; per spot, the share of fragments received from related spots (`contamination_score`) |
| `artifacts/channel_model.tsv` | the correction model: per channel `effect_log`, `se`, `confidence`, `efficiency`, `action` (`none`, `corrected`, `masked`) |
| `artifacts/correction_factors.tsv` | per spot: `size_factor`, `masked`, `adjusted_fragments` |
| `artifacts/spot_artifacts.tsv` | per spot, all of the above and `channel_artifact` |
| `artifacts/channel_artifact_map.png` | array maps of depth, residuals and factors |

With `artifact.lane_repair: true` (off by default; see [artifacts.md](artifacts.md#45-lane-repair-optional)) the run also has `lane_repair/`. No other stage reads these files.

| File | Contents |
|---|---|
| `lane_repair/fragments_repaired.tsv.gz` (+ `.tbi`) | all fragments, with failed lanes filled and weak lanes topped up with fragments copied from neighbouring lanes. Same columns and sort order as `fragments.tsv.gz`. Not written when no lane could be repaired |
| `lane_repair/fragments_tissue_repaired.tsv.gz` (+ `.tbi`) | the same for spots under tissue; written when there are tissue calls |
| `lane_repair/lane_repair.tsv` | one row per spot of a selected lane: `barcode`, `array_row`, `array_col`, `lane`, `status` (`imputed`, `topped_up`, `kept_measured`, `not_repaired`), `reason`, `donors` (barcode:weight), `fill_fraction` (copied share of the interpolated depth), `lane_fill_fraction`, `in_tissue`, `donor_across_tissue_edge`, `measured_fragments`, `expected_fragments` (interpolated from the donors), `copied_fragments`, `skipped_copies`, `repaired_fragments` |
| `lane_repair/lane_repair.json` | status, the selected lanes with their donors, totals, settings, and the note that repaired spots are imputed |
| `lane_repair/lane_repair.png` | measured depth next to repaired depth |

## Module 5: features

| File | Contents |
|---|---|
| `features/peaks.bed` | fixed-width, non-overlapping peaks: `chrom, start, end, name, score, strand, signal, -log10 p, -log10 q, summit offset` |
| `features/peak_matrix.h5ad` | spots × peaks, integer counts; `obs` is the spot table with flags and factors. Every spot of the array is a row |
| `features/peak_matrix.h5` | the same counts in the 10x HDF5 layout (Seurat/Signac `Read10X_h5`, Scanpy `read_10x_h5`) |
| `features/bin_matrix_5kb.h5ad` | spots × genome bins |
| `features/gene_activity.h5ad` | spots × genes: insertions in the gene body plus 2 kb upstream |
| `features/tracks/*.bw`, `tracks.tsv` | insertion coverage per million, pseudobulk and per domain |
| `features/domain_peaks.bed`, `domain_peaks/` | with `analysis.domain_peaks`: peaks called per domain |
| `features/macs3/` | MACS3 output and log |

## Module 6: analysis

| File | Contents |
|---|---|
| `analysis/analysis.h5ad` | analysed spots × peaks with `obsm` (`X_lsi`, `X_umap`), cluster and domain labels |
| `analysis/spots.tsv` | every spot: position, flags, `analysed`, `cluster`, `domain` (`domain_refined` when asked for), UMAP coordinates |
| `analysis/marker_peaks.tsv`, `marker_genes.tsv` | per domain: `log2fc`, mean and detection inside and outside, `pvalue`, `padj` |
| `analysis/spatial_peaks.tsv`, `spatial_genes.tsv` | Moran's I with `pvalue`, `padj`, `spatially_variable`, and the artifact screen: `screen` (`pass`, `anisotropic`, `factor_correlated`, `channel_dependent`), `morans_i_row`, `morans_i_col`, `anisotropy`, `morans_i_clean`, `padj_clean` |
| `analysis/motif_enrichment.tsv` | motifs in the marker peaks of each domain against GC-matched background peaks |
| `analysis/motif_variability.tsv`, `motif_activity.h5ad` | chromVAR-style deviation scores per spot and motif |
| `analysis/signature_scores.tsv` | with `analysis.signatures`: one score per spot and signature |
| `analysis/analysis_summary.json` | numbers of clusters and domains, marker peaks per domain (`domain_support`), spatial-test summary, components dropped for following depth |

## Module 7: aggregate

`spatacflow aggregate` writes to its own directory:

| File | Contents |
|---|---|
| `outs/consensus_peaks.bed`, `consensus_peaks.tsv` | consensus peaks with the number of samples supporting each |
| `outs/matrices/` | one matrix per sample on the consensus peaks |
| `outs/integrated.h5ad` | all spots: LSI and UMAP, and the Harmony-corrected embedding beside them when requested |
| `outs/spots.tsv`, `cluster_composition.tsv` | joint clusters; spots per cluster and sample |
| `outs/pseudobulk_counts.tsv.gz`, `pseudobulk_samples.tsv` | counts per replicate, for use in edgeR or DESeq2 |
| `outs/differential_peaks.tsv` | comparison of two conditions over replicates: `log2fc`, `mean_logcpm`, `statistic`, `pvalue`, `padj` |
| `outs/differential_peaks_by_cluster.tsv` | the same comparison within each joint cluster (significant peaks) |
| `outs/integration_summary.json` | samples, mixing of the samples before and after correction, comparison summary |
