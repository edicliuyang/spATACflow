# Artifacts of barcode arrays: detection, correction, simulation

In a DBiT-style array every spot is the crossing of a row channel and a column channel. A channel that delivers less barcode, leaks, or is blocked along part of its length changes every spot on it, and the result is a stripe that looks like spatial structure. Module 4 (`spatacflow artifact`, stage `artifact`) measures these effects. It works on the fragments per spot and on exact fragment coordinates, and it never changes the fragment file.

Settings are in the `artifact` section; outputs are in `outs/artifacts/`.

## 4.1 Channel efficiency

Question: does this row or column deliver fewer or more fragments than the channels on both sides of it?

A channel is called only when it differs from its neighbours on both sides, so a tissue edge or a broad gradient is not called. Up to three adjacent bad channels are resolved. Each channel gets a status in `channel_qc.tsv`:

| Status | Meaning |
|---|---|
| `ok` | like its neighbours |
| `low`, `high` | fewer or more fragments than its neighbours |
| `failed` | under 10% of its neighbours |
| `partial` | a stretch of the channel departs from the rest; `partial_start`, `partial_end` |
| `unresolved`, `insufficient` | could not be assessed (a wider band of bad channels, or too few spots with signal) |

This is the channel test of version 0.6.0.

## 4.2 Stripes and local outliers

The same depth map is examined without assuming where the problem is. A median filter several channels wide gives a background that tissue structure goes into and a single channel does not; the residual is tested per channel (stripes), per stretch of a channel against the same stretch of neighbouring channels (segments), and per connected group of outlying spots (local artifacts such as a bubble or detached tissue). Outputs: `stripes.tsv`, `segments.tsv`, `local_artifacts.tsv`.

The two tests overlap on purpose. On simulated arrays the stripe test finds weaker depletions than the efficiency test (see the benchmark below), and the efficiency test is the more conservative of the two.

## 4.3 Exact fragment sharing

Tn5 cuts every genome on its own, so the same fragment, with identical chromosome, start and end, should almost never appear under two barcodes. When it does, either the site is recurrent or the molecule reached two barcodes. Leakage along a channel has a signature: the spot pairs that share fragments lie on the same row or column more often than their depth explains.

- Coordinates found under more than `artifact.leakage_max_spots_per_site` barcodes (default 20) are recurrent sites and are left out.
- Two spots with *n*ᵢ and *n*ⱼ fragments share by coincidence in proportion to *n*ᵢ·*n*ⱼ. The sharing rate of a class of pairs is its shared pairs divided by the sum of *n*ᵢ·*n*ⱼ over the class. The rate of distant pairs is the background; the **enrichment** of a class is its rate over the background.
- Classes: adjacent on the same row, adjacent on the same column, diagonal neighbours, same row, same column, distant; and, with tissue calls, tissue to tissue, tissue to off-tissue, off to off.
- Per spot, the **contamination score** is the share of its fragments received from related spots beyond what the background predicts. A fragment is attributed to the barcode with the most read pairs. The flag `CONTAMINATION` is set above `qc.max_contamination`.

How to read it: an enrichment near 1 means sharing is what depth predicts. Adjacent spots hold similar cells and share a little more by coincidence, so same-row and same-column pairs that are far apart are the cleaner evidence. The enrichment is a ratio to a very small background rate and can be large when the amount is small; the size of the effect is `excess_fraction_of_fragments` in `artifact_summary.json`. All of this is a candidate contamination signal, not proof of leakage: it says where to look.

## 4.4 Correction model

Unique fragments *Y* of the spot at row *i*, column *j* are modelled as negative binomial:

```
log μ_ij = α + r_i + c_j + f(x_i, y_j) + β'X_ij
```

`r_i` and `c_j` are the channel effects, `f` is a smooth surface over the array (tensor-product B-splines), and `X` holds per-spot covariates when the image provides them (tissue cover, nuclei). The fit is penalised maximum likelihood: a ridge penalty on the channel effects, a smoothness penalty on `f` chosen by AIC, and a dispersion estimated by maximum likelihood. Spots the model cannot explain get zero weight and the model is refitted.

A smooth change from channel to channel could be written as channel effects or as part of `f`. Only the part of a channel effect that its neighbours do not share is reported: the median of the neighbouring channels is subtracted. Each channel gets an effect, a standard error, and a confidence (`channel_model.tsv`).

What is done with the estimates:

- An effect is applied only when its confidence reaches `artifact.min_confidence` (0.95) and the fold change is large enough.
- A channel with very low efficiency is **masked**, not corrected: dividing by 0.05 does not bring back fragments that were never captured.
- The correction is a **size factor per spot**, the product of the efficiencies of its row and column, in `correction_factors.tsv` with `adjusted_fragments = fragments / size_factor`. The matrices keep the measured integer counts and carry the factor as a column.
- No fragment is created, moved or removed. Spots of failed channels are not filled in.

`artifact.method: robust` takes the factors from the two-sided median estimator of 4.1 instead of the model.

## What the flags do downstream

- `CHANNEL_ARTIFACT` marks spots on a flagged channel, in a flagged stretch or patch, or with outlying local depth. `CONTAMINATION` marks spots with a high contamination score. Both are reported and, by default, do **not** exclude a spot; add them to `qc.exclude_flags` to exclude. Spots on a masked channel are excluded.
- With `analysis.artifact_aware: true`, every spatially variable feature gets a `screen` verdict in `analysis/spatial_peaks.tsv`:

  | Verdict | Meaning |
  |---|---|
  | `pass` | none of the following |
  | `anisotropic` | the autocorrelation runs along one array axis only |
  | `factor_correlated` | the feature follows the channel correction factors |
  | `channel_dependent` | it is no longer spatially variable when flagged channels are left out (`padj_clean`) |

  Nothing is deleted. A real structure that is a band along one axis is also `anisotropic`, so a marked feature needs a look, not removal.

## 4.5 Simulation

`spatacflow simulate` writes a synthetic array with known domains, domain marker peaks and realistic depth, and can inject artifacts:

| Option | Artifact |
|---|---|
| `--depleted N --depletion d` | N channels lose a fraction *d* of their fragments |
| `--enriched N --enrichment e` | N channels are *e* times deeper than the rest |
| `--partial N` | N channels are blocked along part of their length |
| `--leakage p` | a fraction *p* of the fragments is copied to other spots of the same channel |
| `--dropout p` | a fraction *p* of the spots loses nearly all fragments |

The output directory holds the fragments (and reads with `--fastq`, an image with `--image`), a ready run configuration, and `truth/` with the domain of every spot, the marker peaks and what was done to each channel. `spatacflow.artifacts.simulation.inject()` applies the same artifacts to real fragments, so that sensitivity can be measured on real tissue structure.

## Benchmark

`python benchmarks/artifact_grid.py` injects each artifact over a range of severities and scores the calls. On a synthetic 40 × 40 array (1,200 tissue spots, about 2,500 fragments per spot, two channels per run, two placements per level):

| Injected | Efficiency test (4.1) | Stripe test (4.2) | Correction model (4.4) |
|---|---|---|---|
| nothing | 0 false calls | 0 | 0 |
| depletion 20% | 0 of 2 | 0 of 2 | 1 of 2 |
| depletion 35% | 0 of 2 | 1 of 2 | 2 of 2 |
| depletion 50% | 1 of 2 | 2 of 2 | 2 of 2 |
| depletion 70% and 95% | 2 of 2 | 2 of 2 | 2 of 2 |
| enrichment 1.5× | 0 of 2 | 1 of 2 | 2 of 2 |
| enrichment 2× | 0.5 of 2 | 2 of 2 | 2 of 2 |
| enrichment 3× and 5× | 2 of 2 | 2 of 2 | 2 of 2 |
| partial failure over 25% of a channel | 0.5 of 2 | 0 of 2 | 2 of 2 |
| partial failure over 50% and 75% | 2 of 2 | 2 of 2 | 2 of 2 |

Values are means of channels found per run. No uninjected channel was called in these runs, except with spot dropout of 5% or more, where a channel was called in one run of two. Efficiencies of detected channels were estimated within about 4% (median log error between -0.04 and 0.02). With leakage of 1%, 5%, 10% and 20%, the excess of shared fragments was 1.0%, 4.8%, 9.1% and 16.6% of all fragments, and sharing along rows and columns was enriched 84-fold to about 1,200-fold over distant pairs, against 1.1 to 1.2 without leakage. Dropped spots under tissue were all found as local depth outliers.

These numbers come from simulations. The thresholds of this module and the alert levels in `spatacflow/qc/metrics_registry.csv` are starting values and have not been calibrated on chips with known defects.

`python benchmarks/screen_accuracy.py --simulate <dir>` measures the screen of spatially variable peaks: on a simulated array with two depleted channels, one enriched channel and 3% leakage, 46 peaks that are not domain markers were called spatially variable; the screen marked 29 of them and left 17, and it also marked 98 of 813 true marker peaks. On the same array without artifacts it marked 49 of 901 marker peaks. The screen therefore costs 5 to 12% of true spatial peaks, which is why it marks and does not remove.
