# Week 10 - Cora Feature Imputation

Node classification on the largest connected component of Cora with entire feature rows missing. Each method uses the fixed graph, data splits and masks at 10%, 50%, 90% and 99.5% missingness, with seeds 42, 43 and 44. The two baselines use the supplied 3-layer GCN and fixed training settings.

## Final v50 Test

The selected v50 checkpoints achieved **79.805% mean Test accuracy** and **+12.936 percentage points** over the stronger Zero/Mean baseline, averaged equally across the four missing rates. Test was run once for the frozen v50 selection using the supplied evaluation cell.

| Missing rate | Zero (%) | Mean (%) | v50 (%) | Stronger baseline | Gain (pp) |
| --- | ---: | ---: | ---: | --- | ---: |
| 10.0% | 81.794 | 81.861 | 81.286 | Mean | -0.575 |
| 50.0% | 79.391 | 78.240 | 80.677 | Zero | +1.286 |
| 90.0% | 69.036 | 69.239 | 79.188 | Mean | +9.949 |
| 99.5% | 36.988 | 27.783 | 78.071 | Zero | +41.083 |

The largest gain was at 99.5% missingness, where observation-mass-normalized Feature Propagation used graph paths to recover different word estimates for different nodes. Mean Imputation led at 10% missingness.

- [Executed v50 submission notebook](results/AILAB_w10_2020440016_%EA%B9%80%EB%8F%99%EC%9C%A4.ipynb)
- [Test accuracy figure](results/v50_final/test_accuracy.jpg)
- [Final artifact bundle](results/v50_final_artifacts.zip)
- [Per-seed Test results](results/v50_final/final_test_results.csv)
- [Validation history chart](results/validation_trend_original_v50.png)
- [v31-v50 experiment notes](results/validation_comparison_v30_v50.md)

## Validation by version

Each row shows the best settings selected by mean Validation accuracy across the three seeds at each missing rate. The previous selection was included as a candidate in each new version. The original starter uses the same Mean Imputation and GCN settings as the saved Mean baseline.

| Version | Main experiment | 10% | 50% | 90% | 99.5% | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Starter Mean Imputation | 82.647% | 79.534% | 71.765% | 26.495% | 65.110% |
| v1 | Anchored Feature Propagation, mass normalization and 2-/3-layer GCNs | 82.794% | 81.765% | 80.319% | 75.931% | 80.202% |
| v2 | Diffusion length, restart and normalization | 82.843% | 82.010% | 80.319% | 76.740% | 80.478% |
| v3 | GCN depth with v2 imputers | 82.843% | 82.010% | 80.319% | 77.304% | 80.619% |
| v3.1 | Dropout, weight decay and learning rate | 82.843% | 82.034% | 80.441% | 77.475% | 80.699% |
| v4 | Shortest-path donors and finite random-walk kernels | 82.843% | 82.426% | 80.441% | 77.475% | 80.797% |
| v5 | Feature-similarity edge weights for imputation | 82.843% | 82.426% | 80.441% | 77.475% | 80.797% |
| v6 | Low-frequency graph spectral ridge | 82.868% | 82.426% | 80.441% | 77.475% | 80.803% |
| v7 | Sparse and sharpened features, local/spectral blends | 82.868% | 82.623% | 80.441% | 77.475% | 80.852% |
| v8 | Depth and optimizer tuning after imputation changes | 82.966% | 82.623% | 80.466% | 77.500% | 80.888% |
| v9 | Fresh three-seed run of the v9 candidate grid | 83.088% | 82.672% | 80.515% | 77.672% | 80.987% |
| v10 | Local search around diffusion and ridge settings | 83.088% | 82.696% | 80.515% | 77.672% | 80.993% |
| v11 | Observation-mass scaling and mean shrinkage | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v12 | Screened harmonic diffusion | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v13 | Local diffusion and harmonic blends | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v14 | Spectral donor neighborhoods with graph distance | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v15 | Learning-rate decay and parameter averaging | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v16 | Triangle- and degree-weighted imputation edges | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v17 | Observed-only low-rank feature denoising | 83.088% | 82.696% | 80.613% | 77.672% | 81.017% |
| v18 | Longer training at 99.5% missingness | 83.088% | 82.696% | 80.613% | 78.554% | 81.238% |
| v19 | Adaptive short- and long-range diffusion | 83.088% | 82.696% | 80.613% | 78.554% | 81.238% |
| v20 | GCN depth with the longer training budget | 83.088% | 82.696% | 80.613% | 78.554% | 81.238% |
| v21 | Observed vocabulary weights at fixed predicted mass | 83.088% | 82.696% | 80.613% | 78.554% | 81.238% |
| v22 | Gradient averaging over independent dropout masks | 83.088% | 82.696% | 80.613% | 78.554% | 81.238% |
| v23 | Graph contrast enhancement and smoothing | 83.088% | 82.696% | 80.686% | 78.554% | 81.256% |
| v24 | Finer contrast adjustments at 50% and 90% | 83.088% | 82.819% | 80.686% | 78.554% | 81.287% |
| v25 | Input dropout during training | 83.088% | 82.819% | 80.686% | 78.554% | 81.287% |
| v26 | Momentum SGD and tuned learning rates | 83.088% | 82.819% | 80.686% | 78.554% | 81.287% |
| v27 | Propagation of residuals from observed rows | 83.088% | 82.819% | 80.686% | 78.554% | 81.287% |
| v28 | Long constant LR, cosine schedules and EMA | 83.088% | 82.819% | 80.686% | 78.578% | 81.293% |
| v29 | Spectral dimension, walk/ridge mix and regularization | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v30 | Contrast, regularization and diffusion length | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v31 | Spectral contrast, feature mass, learning rate and confidence scaling | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v32 | Diffusion with downweighted immediate edge reversal | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v33 | Sharpened and flattened donor probabilities | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v34 | Ridge regression with an even random-walk kernel | 83.088% | 82.868% | 80.686% | 78.578% | 81.305% |
| v35 | NAdam, RAdam and Adamax | 83.456% | 82.868% | 80.686% | 78.578% | 81.397% |
| v36 | Degree-conditioned calibration of predicted word mass | 83.456% | 82.868% | 80.686% | 78.578% | 81.397% |
| v37 | Rising and falling dropout schedules | 83.480% | 82.868% | 80.686% | 78.578% | 81.403% |
| v38 | Feature blends fitted on temporarily held-out observed features | 83.480% | 82.868% | 80.686% | 78.578% | 81.403% |
| v39 | Word-frequency priors from graph spectral communities | 83.480% | 82.868% | 80.686% | 78.578% | 81.403% |
| v40 | Observed word co-occurrence correction | 83.505% | 82.868% | 80.686% | 78.578% | 81.409% |
| v41 | Biharmonic graph interpolation | 83.505% | 82.868% | 80.686% | 78.578% | 81.409% |
| v42 | Stepwise learning-rate decay and stochastic weight averaging | 83.505% | 82.868% | 80.686% | 78.578% | 81.409% |
| v43 | Soft rank-based shrinkage of weak words | 83.505% | 82.868% | 80.686% | 78.652% | 81.428% |
| v44 | NAdam learning rate and weight decay refinement | 83.505% | 82.868% | 80.686% | 78.652% | 81.428% |
| v45 | Longer early-stopping patience at 99.5% | 83.505% | 82.868% | 80.686% | 78.676% | 81.434% |
| v46 | Weaker community priors and walk-ridge blends | 83.505% | 82.868% | 80.686% | 78.676% | 81.434% |
| v47 | Word co-occurrence strength and GCN depth | 83.505% | 82.868% | 80.686% | 78.676% | 81.434% |
| v48 | Soft-rank strength and auxiliary feature blends | 83.505% | 82.868% | 80.686% | 78.676% | 81.434% |
| v49 | Contrast refinement and mean shrinkage | 83.505% | 82.917% | 80.686% | 78.676% | 81.446% |
| v50 | Final dropout, weight decay, optimizer and gradient clipping checks | 83.505% | 82.917% | 80.686% | 78.676% | 81.446% |

## Files

- [scripts/](scripts/) contains the notebook sources and experiment helpers.
- [results/](results/) contains executed notebooks, candidate and per-seed metrics, training curves and available checkpoint archives. The final archive contains the 36 frozen v50 checkpoints and Test artifacts.
