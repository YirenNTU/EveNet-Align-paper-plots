# Z → ττ polarization bias test

The paper figure compares epoch 287 with [DGPO step 7,500](../selection/README.md). Across the six polarized shapes, the mean total variation distance to MC truth fell from **5.225 to 3.258 percentage points** on the common events. The relative reduction was **37.65%** (paired 95% MC interval 35.59–38.71%). Four of six shapes improved. The leptonic plus and half samples had larger distances with DGPO.

The mean error in the polarization-induced change from SM fell from 2.522 to 2.378 percentage points. The paired 95% MC interval for DGPO minus pretrained was [-0.259, -0.055] percentage points. These intervals condition on the frozen models. Both methods use the same resampled events, both legs stay together, and all polarized comparisons share each SM draw. Each bootstrap uses 2,000 replicates with seed 42.

## Events and selections

| Sample | Preselected | Common overlap |
| --- | ---: | ---: |
| SM | 595,012 | 434,716 |
| Plus | 219,006 | 161,190 |
| Minus | 267,709 | 197,285 |
| Half | 241,392 | 177,490 |

The SM denominator uses the original full validation sample used for checkpoint ranking. The separate 15% holdout belongs to the final uncertainty comparison. We aligned the saved predictions by event ID and checked MC targets, decay categories and weights before recomputing the cuts.

- `overlap` uses events passing the truth, epoch 287, step 7,500 and truth-only step 3,000 selections. Updating the intersection also changes the displayed truth and pretrained histograms.
- `individual-cuts` applies the normalized production-angle threshold of 0.6 and the 80 GeV mass threshold independently to each curve. Mean TV fell from 5.427 to 3.482 percentage points (35.83% reduction, 95% MC interval 33.90–36.68%).
- `no-cuts` includes all preselected events.

We bin each leg in ten equal bins from −1 to 1 and reflect the bin index for negative analyzing power. Each decay group is normalized separately. TV is half the sum of absolute bin-fraction differences, expressed in percentage points. The mean weights the hadronic and leptonic groups equally in each polarized sample.

## Forward fits

All 45 marginal DGPO fits converged using the step 7,500 frozen nominal response. Half-sample B_An required one L-BFGS-B retry with `eps=1e-6`. The fit table retains the original fiducial MC moments from the full generated samples. The preselected and overlap moments in [the cross-check](../polarized-bias/truth-reference-preselected.json) serve a different purpose. The fit values remain unconstrained by physical bounds. For example, minus C_kk is 1.301 ± 0.088 against an MC reference of 1.014. Better direct shapes alone do not establish unbiased forward fits. Legacy concurrence is diagnostic only.

## Reproduction

From `paper_plots`, run `python plot.py --only ztautau_polarization_shapes ztautau_polarized_bias --formats png pdf`. The direct shapes and ratios use `shapes.csv` and `ratios.csv`. The per-sample TV values, averages and common-sample intervals are in `shape-tv.csv`, `shape-tv-summary.json` and `overlap-bootstrap.json`. See [fit results](fit-results.csv), [paper table inputs](../polarized-bias/fit-summary.json) and [provenance](provenance.json). The earlier step 17,000 version is preserved in Git at `8597d38`.
