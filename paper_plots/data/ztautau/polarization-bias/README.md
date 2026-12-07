# Z → ττ polarization bias test

Frozen simulation results for nominal SM, plus, minus and half-polarized samples. The comparison uses Pretrain (epoch 287) and Nominal (PhyPO, combined DGPO step 17000). SM denotes the reference dataset. The archived ratio and fit tables also include truth-only step 3000.

| File | Contents |
| --- | --- |
| `shapes.csv` | Direct signed helicity-angle distributions for MC truth, Pretrain and Nominal. Contains the bin edges, leg counts, total selected legs, fractions and pointwise standard errors. |
| `ratios.csv` | Polarized-to-SM shape ratios for each method, with numerator and denominator counts and statistical errors. |
| `shape-tv.csv` | Reconstructed shape distance from MC truth and error in the change from SM, by polarization, decay group and selection. Units are percentage points. |
| `shape-tv-summary.json` | Means over the six polarized shapes, relative improvement, and paired event-bootstrap intervals for the individual-cut comparison. |
| `fit-results.csv` | Separate forward fits for six B coefficients, nine C coefficients and concurrence in each polarized sample, using each checkpoint’s frozen nominal response. Includes fitted centers, uncertainties and MC reference values. |
| `provenance.json` | Source paths, full SHA-256 digests and checkpoint identities. |

### Reading the shapes

All curves start from the same preselected input events within a sample. There are 595,012 SM, 219,006 plus, 267,709 minus and 241,392 half-polarized events. Each decay-group histogram is normalized separately over ten equal bins from −1 to 1. Raw bin indices are reflected for negative analyzing power. Statistical errors keep both legs of an event together.

- `no-cuts` uses every preselected event before the analysis cuts.
- `individual-cuts` applies the normalized production-angle threshold of 0.6 and the 80 GeV mass threshold to the truth or model variables for each curve.
- `overlap` retains the event intersection of MC truth and all three checkpoints, including the truth-only model.

### Quantitative result

For individual cuts, the mean total variation distance from MC truth was 5.43 percentage points for Pretrain and 3.67 for PhyPO, a relative reduction of 32.4% (95% MC interval 30.7–33.3%). The mean error in the polarization-induced change from SM was 2.63 versus 2.65 percentage points. These means give equal weight to the hadronic and leptonic shapes in each of the three polarized samples. Intervals use 2,000 paired event-bootstrap replicates. The angular comparison uses reconstructed distributions before forward fitting.
