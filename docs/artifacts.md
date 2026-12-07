# Artifacts of barcode arrays: detection, correction, simulation

In a DBiT-style array every spot is the crossing of a row channel and a column channel. A channel that delivers less barcode, leaks, or is blocked along part of its length changes every spot on it, and the result is a stripe that looks like spatial structure. Module 4 (`spatacflow artifact`, stage `artifact`) measures these effects. It works on the fragments per spot and on exact fragment coordinates, and it never changes the fragment file.

Settings are in the `artifact` section; outputs are in `outs/artifacts/`. The optional lane repair (4.5) writes a second, repaired fragment file to `outs/lane_repair/`.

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
- The correction creates, moves and removes no fragment, and it does not fill the spots of failed channels. Filling them is a separate, optional step that writes its own file (4.5).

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

## 4.5 Lane repair (optional)

A failed channel leaves a row or column of the array without fragments, and a weak one leaves it with too few. Lane repair writes a second fragment file in which the spots of such lanes carry fragments copied from the spots beside them. It is off by default:

```bash
spatacflow artifact --outdir results/S1 --lane-repair        # an existing run
spatacflow run --config S1.yaml --set artifact.lane_repair=true
```

The measured files are never changed. The repaired file is an extra output in `outs/lane_repair/`, and no other stage reads it: QC, peaks, matrices, domains and tests of the run use measured fragments, with or without lane repair.

**Which lanes.** The calls of the channel test (4.1, `channel_qc.tsv`) decide:

| Status | What lane repair does |
|---|---|
| `failed` | every spot of the lane is **filled** |
| `low` | every spot is **topped up**; filled instead when the lane delivers under 10% of its donor lanes |
| `partial`, depleted stretch | only the spots of the stretch: filled when the stretch delivers under 10%, topped up otherwise |
| `ok` | nothing; the lane can give fragments |
| `high`, `unresolved`, `insufficient`, `partial` with an enriched stretch | left as measured, and never used as a donor |

`artifact.lane_repair_fill` selects the classes (default `[failed, low, partial]`). `[failed]` is the selection of version 0.6.0.

**Where the fragments come from.** The donors of a lane are the nearest lane on each side that has status `ok` and an efficiency estimate between 0.67 and 1.5. Both must exist, with at most `artifact.lane_repair_max_gap` (3) lanes between them; a lane at the edge of the array is therefore not repaired. A spot takes fragments from the spot at its own position in each donor lane, with weights that fall linearly with distance. Where two repaired lanes cross, the four corner spots are used. With tissue calls, a donor spot on the other side of the tissue edge is left out.

**How much a spot gets.**

- A **filled** spot is imputed entirely: each donor fragment is copied with the probability of its weight, and the few fragments the spot had are left out of the repaired file. A spot of a failed lane that still has real depth keeps its own fragments instead.
- A **topped-up** spot keeps all its own fragments, and copies are added. The spot is raised to the smaller of two estimates of its full depth: its own depth divided by the efficiency of the lane, and the depth interpolated from its neighbours. A spot that is already as deep as its neighbours gets nothing.
- The efficiency of a weak lane is the estimate of the channel test, or the lane's median depth relative to its donor lanes when that is smaller. A weak lane that delivers under 10% of its donor lanes is filled like a failed one.
- The draw of the copies is fixed by `artifact.lane_repair_seed`, so a rerun gives the same file.

**Outputs** (`outs/lane_repair/`):

| File | Contents |
|---|---|
| `fragments_repaired.tsv.gz` (+ `.tbi`) | all fragments with the selected lanes repaired; sorted and indexed like the measured file |
| `fragments_tissue_repaired.tsv.gz` (+ `.tbi`) | the same for spots under tissue, when there are tissue calls |
| `lane_repair.tsv` | one line per spot of a selected lane: `status` (`imputed`, `topped_up`, `kept_measured`, `not_repaired`), donors and weights, measured, copied and repaired fragments, and the reason when nothing was done |
| `lane_repair.json` | lanes, donors, totals and settings |
| `lane_repair.png` | measured depth next to repaired depth |

The Artifacts tab of the report shows the same maps and the table of lanes.

**Using the repaired file.** A filled spot is not a measurement. Its fragments are copies of its neighbours' fragments, so it resembles them by construction, and at a border between two domains it carries a mixture of both. The file is meant for maps and tracks without stripes. For an analysis on repaired data, start a second run from it in another directory and state in every result which lanes were imputed (`lane_repair.tsv` lists the spots):

```bash
spatacflow run --config S1.yaml --outdir results/S1_repaired \
    --fragments results/S1/outs/lane_repair/fragments_repaired.tsv.gz \
    --positions results/S1/outs/spatial/tissue_positions.csv
```

`--positions` gives the second run the tissue calls of the first one; leave it out when the run file already names a positions table.

**Limits.**

- A lane without a usable lane on both sides within reach is not repaired. This includes lanes at the array edge and bands of failed lanes wider than `lane_repair_max_gap`.
- Only lanes the channel test calls are repaired, and the test is cautious: a lane is `low` only when its efficiency is below 0.67 with about 95% confidence and its two sides agree. In the benchmark below it called every failed lane away from the tissue edge and about half of the lanes that had lost 55% of their fragments.
- Over-loaded lanes (`high`) are not changed: lane repair adds fragments and does not thin a lane.
- Copies are exact duplicates of fragments in neighbouring spots. In the repaired file, fragment sharing between a repaired spot and its donors is therefore high and says nothing about leakage: a second run on the repaired file no longer reports the repaired channels, and it flags most repaired spots and many of their donors `CONTAMINATION` (the flag is reported and does not exclude a spot by default).

## 4.6 Simulation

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

`python benchmarks/lane_repair_accuracy.py --work <dir>` measures lane repair against known truth. Sixteen 30 × 30 arrays with four domains and about 2,000 fragments per spot were simulated, four for each kind of damage, and repaired with the default settings. Only spots under tissue are scored. Depth is given relative to the fragments the spot had before the damage was injected, as the median with the 5th and 95th percentiles.

| Injected | Lanes repaired | Spots | Depth measured | Depth after repair | Within 1.5-fold of the truth |
|---|---|---|---|---|---|
| failed lanes, 3% left | 11 of 12 | 264 filled | 0.04 | 1.01 (0.56–1.55) | 85% |
| weak lanes, 25% left | 10 of 12 | 232 topped up | 0.32 | 0.95 (0.58–1.09) | 91% |
| weak lanes, 45% left | 6 of 12 | 150 topped up | 0.54 | 0.97 (0.61–1.06) | 92% |
| 20% left on 40% of a lane | 4 of 8 | 41 topped up | 0.26 | 0.93 (0.54–1.12) | 88% |

Lanes that were not repaired were not called by the channel test and stayed as measured; one of them was a failed lane next to the tissue edge. No lane without injected damage was selected. In the last scenario three healthy spots next to a damaged stretch were topped up as well, to between 1.03 and 1.27 times their true depth.

The chromatin signal of a repaired spot was measured as the share of its marker-peak fragments that lie in the marker peaks of its own domain. Untouched spots gave 0.65. Filled spots whose donors lie in the same domain gave 0.66, and filled spots with a donor in another domain gave 0.41, as expected for a mixture. Topped-up spots gave 0.65 to 0.66 inside a domain and 0.47 to 0.55 at a border.
