# Benchmarks

Scripts that support the method choices of spATACflow and produce the numbers and tables behind the manuscript figures. All of them run from the repository root in the spATACflow environment, need no data unless stated, and print their result; most take `--out` to write a table. Each script documents its options with `--help`.

| Script | Question | Needs | Time |
|---|---|---|---|
| `genomic_start.py` | Where should the genomic part of read 2 start (117, 127, located per read)? Simulates reads, runs `spatacflow count` with each setting and compares the fragments with the simulated ones | chromap | minutes |
| `compare_fragments.py` | Does a fragment file contain the fragments that were simulated, and which read end is responsible for a difference? | a simulated run from reads | seconds |
| `artifact_grid.py` | How well are depleted, enriched and partly failed channels, leakage and dropout detected, and how accurate is the estimated efficiency? | nothing, or real fragments with `--fragments --spots` | 1 min |
| `screen_accuracy.py` | What does the artifact screen do to true and false spatially variable peaks? | nothing (`--simulate`) or a finished run with its truth | 1 min |
| `lane_repair_accuracy.py` | How close does the optional lane repair bring failed, weak and partly failed lanes to the simulated depth, and do repaired spots carry the chromatin signal of their own domain? | nothing | 3 min |
| `embedding_scaling.py` | Should LSI components be brought to unit variance before clustering? | nothing (`--simulate`) or finished runs | 1 min |
| `spatial_test_calibration.py` | Are the p-values of Moran's I calibrated on sparse counts, and which neighbourhood radius gives power? | nothing | 1 min |
| `pseudobulk_calibration.py` | Is the replicate-level comparison calibrated, and what is its power with two to four replicates? | nothing | seconds |

## Manuscript figures

| Figure | Content | Source |
|---|---|---|
| 1 | Overview of spATACflow | modules, commands and report; `spatacflow status` and `web_summary.html` of an example run (`examples/run_simulated.sh`) |
| 2 | Preprocessing: accuracy and efficiency | `genomic_start.py`, `compare_fragments.py`; `saturation.tsv`, `barcode_stats.tsv`, `fragment_stats.tsv`, stage times in `run_info.json` |
| 3 | Image registration and spatial QC | `spatial/registration.json`, `grid_overlay.png`, `qc_overlay.png`; `qc/spot_qc.tsv`; `plots/spatial_qc.png`; simulated images with `spatacflow simulate --image --image-margin --image-rotation` |
| 4 | Artifact detection and correction | `artifact_grid.py`, `screen_accuracy.py`; `artifacts/` and `plots/artifacts.png` of real samples |
| 5 | Spatial chromatin accessibility programs | `embedding_scaling.py`, `spatial_test_calibration.py`; `analysis/` and `plots/domains.png` |
| 6 | Generality across samples | `pseudobulk_calibration.py`; outputs of `spatacflow aggregate` |

Panels that show real samples are drawn from the output tables named above; there is no separate plotting script for them yet. The static figures in `outs/plots/` are made by `spatacflow/reporting/plotting.py` during every run.

## Reference results

Results of the simulation benchmarks at their default settings are quoted in [docs/methods.md](../docs/methods.md) and [docs/artifacts.md](../docs/artifacts.md). They depend on the seed; rerun the script to reproduce them.
