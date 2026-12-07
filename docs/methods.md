# Methods

What each module computes, in the order of a run. Settings are named as in the configuration file; the scripts that support a choice are in `benchmarks/`.

## Module 1: reads to fragments

**Barcodes.** The two barcode blocks are read at fixed positions of read 2 and corrected against the whitelist within one substitution. A block within one substitution of two whitelist blocks is resolved from the base qualities and kept only when the posterior of the best candidate reaches `barcode.min_posterior`. Barcodes are corrected in this step only; chromap runs with barcode correction switched off. `barcode_stats.tsv` records exact, corrected and ambiguous reads per barcode, and `unmatched_barcodes.tsv` lists frequent blocks that match no whitelist block, which is how a whitelist that does not fit the chip shows.

**Genomic part of read 2.** With `barcode.genomic_start: auto` the end of the Tn5 mosaic end is located in every read and the genomic tail starts right after it. Reads without a recognisable mosaic end use the expected position or are dropped (`barcode.on_missing_me`). A fixed position can be given instead; 117, the default of earlier versions, leaves 10 nt of mosaic end on the aligned read for the standard design, in which the mosaic end stops at 127. `benchmarks/genomic_start.py` compares settings on a subsample.

**Alignment and fragments.** Chromap aligns the read pairs. Fragments are built from properly paired alignments with MAPQ of at least `alignment.min_mapq`; mitochondrial reads are counted and left out. The Tn5 shift (+4 / -5) is applied once, here. Read pairs with the same barcode and the same shifted start and end are one fragment, and column 5 keeps how many read pairs it stands for. That collapse is the duplicate removal of the pipeline.

**Saturation.** Because column 5 holds the read pairs behind every fragment, the number of unique fragments at a fraction *f* of the depth is computed exactly, without subsampling: a fragment seen *k* times survives with probability 1 − (1 − *f*)ᵏ. Saturation is 1 − unique fragments / read pairs. Depths beyond the actual one are extrapolated with the Lander–Waterman model and marked as extrapolated.

## Module 2: image to tissue calls

The image is registered to the array ([configuration](configuration.md#image-registration)), tissue is segmented, and for every spot the tissue-covered fraction of its area is computed. A spot is under tissue when that fraction reaches the threshold of `spatial.final_mode` (strict 0.40, loose 0.20). Tissue detection is the procedure of version 0.6.0 (contrast enhancement, several detector maps, seed classes, GrabCut refinement), with one addition: regions enclosed by tissue are filled (switch off with `--no-fill-interior` in `spatial.tissue_flags`).

**Orientation.** The tissue per spot is correlated with the fragments per spot for the image as supplied and for the seven other orientations. With `spatial.orientation: auto` the image is turned when another orientation clearly fits better. The decision and all correlations are in `orientation.json`.

**Nuclei** (`spatial.nuclei: classical`): local thresholding and a watershed on the nuclear signal give nuclei per spot and fragments per nucleus. `stardist` and `cellpose` are accepted when installed; they have not been tested here.

Registration QA checks landmark residuals, shear and anisotropy of the transform, array corners outside the image, and the agreement between tissue and fragments.

## Module 3: QC

Per spot, in one pass over the fragment file: unique fragments, read pairs, duplicate rate, TSS enrichment, fraction of fragments in peaks, nucleosome-free and mononucleosome fractions, blacklist and mitochondrial fractions, and the depth relative to the neighbouring spots (`local_depth_z`).

**TSS enrichment** of a spot is the density of cut sites within 50 bp of the nearest TSS over the density 1,000 to 2,000 bp away. The library score is the peak of the aggregate profile over the mean of the same flanks.

**FRiP** is computed first on preliminary peaks (a supplied peak set, or peaks of the built-in caller) so that flags exist before peak calling, and again on the final peaks; `qc_summary.json` says which one the flags used.

Metrics and flags are separate steps. The flags, their meaning and the role of `qc.exclude_flags` are described in the [README](../README.md#spot-flags).

## Module 4: artifacts

See [artifacts.md](artifacts.md).

## Module 5: peaks and matrices

**Peaks.** MACS3 is run on the pseudobulk of the spots under tissue with the two cut sites of each fragment as tags (`--shift -75 --extsize 150`). Each fragment counts once, whatever its read-pair count. Summits are extended to a fixed width (`analysis.peak_width`, 501 bp); overlapping peaks are resolved by keeping the more significant one. Peaks on unplaced or mitochondrial contigs and peaks overlapping the blacklist are dropped. Without MACS3 a built-in caller is used (Poisson test of cut sites in sliding windows against the local rate), which is coarser.

**Matrices.** Counts are Tn5 insertion sites per region (`analysis.count_mode: cutsites`) or overlapping fragments. Matrices hold integer counts for every spot of the array, with the QC flags and correction factors as spot annotation; nothing derived replaces the counts.

**Gene activity** is the number of insertions in the gene body extended 2 kb upstream. It summarises accessibility of a locus and is not a measurement of expression.

**Tracks** are insertions per 50-bp bin per million insertions, for the pseudobulk and for every domain.

## Module 6: analysis

Analysed spots are those with `keep = 1`.

### Embedding

Counts are transformed by TF-IDF and reduced by a truncated SVD (LSI, 30 components). Components that follow sequencing depth (correlation with log depth above 0.75 in absolute value, usually the first) are left out.

The remaining components are centred and keep the weight of their singular value. Signac and ArchR instead bring every component to unit variance. On an array with a handful of domains only a few components carry structure, and with unit variance the many noise components dominate the neighbour graph. On three simulated 24 × 24 arrays with four domains, three components stood above the noise level; clusters from unit-variance components had a mean adjusted Rand index of 0.32 against the true domains (one to three clusters found), clusters from singular-value-weighted components 1.00 (`benchmarks/embedding_scaling.py`). `analysis.scale_components: true` restores unit variance.

### Clusters and domains

A shared-nearest-neighbour graph is built on the embedding and clustered with Leiden. Three labelings are kept:

- `cluster`: chromatin graph alone. It uses no spatial information.
- `domain`: Leiden on a mixture of the chromatin graph and the array adjacency graph, weighted by `analysis.spatial_weight`.
- `domain_refined` (optional): `domain` after majority smoothing over array neighbours. Smoothing can remove small or sharply bounded structures, so it is off by default.

The array graph can merge a small domain into its neighbour even when chromatin separates them: on a simulated array, two domains of 13 and 26 spots formed their own clusters and became one domain at the default weight. Compare `domain` with `cluster`, or lower `analysis.spatial_weight`, when small structures matter.

When chromatin has little structure the array graph decides, and the result is compact patches that look like domains and differ in nothing. Marker peaks show whether that happened: `domain_support` in `analysis_summary.json` counts the domains with at least 10 marker peaks, and the run warns when domains have none.

### Marker peaks and genes

Each domain is compared with the other analysed spots by Welch's t-test on depth-normalised, log-transformed counts (FDR 0.05, at least 1.4-fold). These p-values describe one section. Spots of one section are not independent replicates of a condition; differences between conditions are tested in Module 7.

### Spatially variable features

Moran's I is computed for every peak and gene on the graph that joins each spot to the spots within `analysis.spatial_radius` array steps, on depth-normalised counts on the linear scale. P-values come from a permutation null that is pooled over features detected in a similar number of spots, followed by Benjamini–Hochberg.

The normal approximation is not usable for sparse peaks: for a peak seen in five spots, one chance pair of neighbours gives a very large z-score. On 15,300 simulated features without spatial structure it called 125 at FDR 0.05; the pooled permutation null called none, and its p-values were uniform in every detection stratum (share with p < 0.01 between 0.0085 and 0.0105). A larger radius gains power on sparse features: of 300 planted patch features, 2, 15, 42 and 52 were found with radius 1, 2, 3 and 4 (`benchmarks/spatial_test_calibration.py`). Power is low for features present in few spots at any radius.

Spatially variable features are then screened against the artifact results ([artifacts.md](artifacts.md#what-the-flags-do-downstream)).

### Motifs

With a genome FASTA and a motif file (JASPAR or MEME): motif occurrences in peaks by log-odds scan with a per-motif score threshold; enrichment in the marker peaks of each domain by a hypergeometric test against GC-matched background peaks; and per-spot activity as chromVAR-style deviations against background peak sets matched for GC content and accessibility. Background matching is a simplification of chromVAR's sampling. The matrices are standard AnnData and 10x HDF5 files, so chromVAR itself can be run on them when its exact procedure is required.

### Signature scores

For a table of gene sets (`analysis.signatures`), the score of a spot is the mean log-normalised gene activity of the set minus that of control genes drawn from the same activity bins. Scores suggest which cell types a domain may contain; they are not cell-type proportions.

## Module 7: several samples

**Consensus peaks.** Each sample's peaks are brought to the same width, pooled, and overlaps are resolved by keeping the stronger peak, where strength is the rank of the peak within its own sample, so that the deepest sample does not win every overlap. Each consensus peak records how many samples support it (`--min-samples`).

**Joint embedding.** Every sample is counted on the consensus peaks; the kept spots are concatenated and reduced as in Module 6. With `--batch-correction harmony`, Harmony is applied to the LSI embedding. The uncorrected embedding and clusters are kept, and the mixing of samples is reported for both. Samples must share a reference genome.

**Comparison of conditions.** Counts are summed per replicate (`--replicate-key`, by default the donor, else the sample), so that replicates and not spots are the observations. Library sizes are scaled by the median ratio of each replicate to the average replicate, which does not move when a set of peaks changes in one direction. Conditions are compared on log2 CPM with a moderated t-test: each peak's variance is shrunk towards the variance typical of peaks of its abundance, and the weight of that prior is estimated from the data (empirical Bayes, as in limma-trend). The same comparison is made within each joint cluster.

In simulations with unequal library sizes and peak-specific dispersion, the share of null peaks with p < 0.05 was 0.046 to 0.052 and the share of false discoveries at FDR 0.05 was 0.04 to 0.05 for two to four replicates per condition. With two replicates per condition and moderate dispersion, 94% of 3-fold changes were found, against 69% with a fixed prior of 4 degrees of freedom; with two replicates and strong, peak-specific dispersion none were found by either (`benchmarks/pseudobulk_calibration.py`). Without two replicates in each condition only fold changes are reported. The pseudobulk count table is written for edgeR or DESeq2.

## Run metrics and alerts

`summary_metrics.json` collects the metrics of all modules. Each is compared with the thresholds in `spatacflow/qc/metrics_registry.csv` and gets a level in `alarms.json`. Another registry can be given with `qc.registry`. The thresholds are starting values.

## Workflow engine

Every command builds a list of stages and hands it to one engine (`spatacflow/workflow.py`); `scripts/run_pipeline.sh` only starts `spatacflow run`. A stage declares its inputs, outputs and the settings it depends on. After it completes, a record with fingerprints of all three is written to `.state/`. A stage is skipped when its record is complete and nothing it depends on has changed. Outputs are checked after every stage, each stage has its own log, and a failure is recorded with its message.
