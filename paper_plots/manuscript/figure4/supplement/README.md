# Supplement · Archived tau directions and spin measurements

[Combined figure](Figure4_ztautau.pdf) · [600 dpi preview](Figure4_ztautau.png) · [Caption](Figure4_ztautau_caption.tex) · [REVTeX example](Figure4_ztautau_revtex.tex)

## Reproduction

From `paper_plots`, use the dependencies in `requirements.txt` and run

```sh
python3 Figure4_ztautau_supplement.py --output output/figure4/supplement
```

The script reads the existing evaluation files and writes vector PDFs, 600 dpi PNGs and the tables underlying the panels. `figure4_supplement_config.py` controls the print layout, axes, checkpoints and sample choices. `figures/ztautau_supplement_data.py` validates the input tables. The visual settings come from Figures 2 and 3.

Run pdfLaTeX on `Figure4_ztautau_revtex.tex` in the output directory to proof the figure at 510 TeX points. Set `\parts` to 1 to assemble the [legend](Figure4_ztautau_legend.pdf) and panels [(a)](Figure4_ztautau_a.pdf), [(b)](Figure4_ztautau_b.pdf) and [(c)](Figure4_ztautau_c.pdf) separately. The model legend spans the top. The left column stacks (a) and (b). The nine histories in (c) span the right column. All six histograms in (b) and all nine histories in (c) have square frames.

| REVTeX `\layoutchoice` | Figure 4 | Panel (b) | Scope |
| --- | --- | --- | --- |
| 0 (historical) | [TV](Figure4_ztautau.pdf) | [Both channels](Figure4_ztautau_b.pdf) | Hadronic (π, ρ) above leptonic (e, μ), with the decays below each row |
| 1 (A) | [Full](Figure4_ztautau_full.pdf) | [Side labels](Figure4_ztautau_b_full.pdf) | Same six distributions, with a shared horizontal axis label |
| 2 (B) | [Compact](Figure4_ztautau_compact.pdf) | [Two columns](Figure4_ztautau_b_compact.pdf) | Both decay groups, fixed P = +1 |
| 3 | [Binned W₁](Figure4_ztautau_w1.pdf) | [Both channels](Figure4_ztautau_b_w1.pdf) | Same histograms as the main text, with bin-center distances |

Each column in the main layout uses one polarization (−1, +0.5 or +1). The two rows share the same bin edges and density scale. The [standalone appendix](Figure4_polarization_appendix.pdf) shows the six distributions at full text width. Use its [caption](Figure4_polarization_appendix_caption.tex) with the full-width PDF. The P = +1 alternative follows the predefined sample choice.

## Measurement checks

### (a) Spin precision during training

[Precision overview](precision-overview.csv) retains all 35 checkpoints, including update zero (EveNet f.t., epoch 287). The uncertainty reduction for each observable is 100 times one minus the ratio to its own initial fitted uncertainty. The lines summarize the components at each update. The bands cover the full minimum to maximum across the components at that update. They have no statistical confidence level.

The [selection table](../../../data/ztautau/selection/selection.csv) covers 34 positive checkpoints. The sum of the ranks for lower four-dimensional angular FPD and higher median spin-correlation uncertainty reduction is lowest at 7,500 updates. The validation median there is 5.498%. The selection rule was adopted after viewing an earlier holdout result at 17,000 updates. Only validation quantities enter the ranks.

Open diamonds and label percentages in (a) and (c) show [holdout results](holdout.csv) at step 7,500 on 625,055 events. Both arms use the matched holdout sample with its own epoch-287 reference. The [manifest](../../../data/ztautau/final_improvement/provenance.json) records zero overlap with training, monitoring and historical validation. The holdout measurements do not enter the curves or bands.

| Observable | Validation at 7,500 | Holdout at 7,500 |
| --- | ---: | ---: |
| Median of six polarization reductions | +0.85% | +1.00% |
| Median of nine spin-correlation reductions | +5.50% | +3.41% |
| Legacy concurrence uncertainty reduction | +5.46% | +4.45% |

The loader checks the selection and fit table hashes, reconstructs the ranks and verifies the [endpoint ratios](../../../data/ztautau/final_improvement/source-table.csv). Each coefficient uses the mean absolute upward and downward error. The legacy concurrence uses rounded processor output. Both holdout density matrices have negative minimum eigenvalues and the joint covariance is unavailable. The concurrence result is a diagnostic only.

The [two matched angular evaluations](concurrence.csv) are retained for reference. The loader still checks the unbinned W₁ of the polar-angle offset against the source table and verifies the histogram counts including tails. Only updates 0 and 17,000 have this matched angular evaluation.

### (b) Robustness under variations in tau polarization

The original shape loader reads the `overlap` rows of `polarization-bias/shapes.csv`. MC truth, EveNet f.t. (epoch 287) and hybrid DGPO (update 17,000) share the same events within each independently simulated sample. The overlap is the intersection of truth and all checkpoint selections, including the truth-only checkpoint. The counts are 434,824 (SM), 196,834 (−1), 177,143 (+0.5) and 160,912 (+1).

[Bin probabilities](polarization-bins.csv) divide each leg count by the selected legs for its sample and decay group. The stored bins already reflect negative analyzing power. All ten original bins are retained without smoothing. Only plotted densities divide by the bin width. The gray fill shows MC truth. Colored labels in each frame give the distances to MC, with EveNet f.t. above DGPO.

[Distances](polarization-metrics.csv) use the source prefixes `pretrain` and `phypo` for EveNet f.t. and hybrid DGPO. TV is half the sum of absolute probability differences. The displayed percentages give the fraction of probability mass that must move to match MC. For the shift test, subtract the SM probability from the corresponding polarized bin for each curve. The signed model shift minus the truth shift is stored in percentage points. Half the sum of its absolute values gives the shift discrepancy D. The histograms share events and the archive lacks paired bin-level uncertainties, so the plots omit error bars.

| Decay group | P | TV, EveNet f.t. | TV, DGPO | Binned W₁, EveNet f.t. | Binned W₁, DGPO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hadronic | −1 | 5.49% | 2.17% | 0.043 | 0.017 |
| Hadronic | +0.5 | 6.82% | 3.48% | 0.042 | 0.045 |
| Hadronic | +1 | 7.64% | 4.38% | 0.047 | 0.055 |
| Leptonic | −1 | 4.74% | 3.60% | 0.031 | 0.040 |
| Leptonic | +0.5 | 3.13% | 3.09% | 0.015 | 0.034 |
| Leptonic | +1 | 3.24% | 3.57% | 0.013 | 0.029 |

The dimensionless binned W₁ places each bin's mass at its center and sums the absolute CDF gap times the distance between adjacent centers. The archive provides no event-level signed angles for an unbinned distance. TV counts displaced mass, while W₁ also weights the distance it moves. At +0.5 and +1 hadronic TV decreases and binned W₁ increases. The paired confidence intervals below apply only to the archived TV and D comparisons.

[Validation](polarization-summary.json) checks the six sample and decay pairs against `shape-tv.csv` and the equally weighted means against the overlap section of `shape-tv-summary.json`. The archived `overlap-bootstrap.json` supplies the 95% intervals from 2,000 paired event resamples. Both legs and all curves share each draw. The six-shape mean TV falls from 5.176% to 3.382% (relative reduction 34.7%, interval 32.7–35.8%). Mean D changes from 2.484 to 2.548 percentage points (DGPO minus EveNet f.t. +0.064, interval −0.058 to +0.158). This interval includes zero. These results concern reconstruction on the common selection and cannot establish unbiased fitted parameters or coverage.

### Supplementary forward-folding study

[Fit residual figure](Figure4_fit_bias_supplement.pdf) · [Caption](Figure4_fit_bias_supplement_caption.tex)

[Residuals and fit errors](injections.csv) use `polarization-bias/fit-results.csv` and each model's frozen nominal response. Each of the three groups represents a separately simulated sample. Horizontal offsets separate the models. The residual subtracts the fiducial MC coefficient for that sample, independently of the injected polarization parameter. The vertical bars use the downward and upward fit errors. The MC standard error is listed separately in the CSV.

The loader verifies the SHA-256 of the fit CSV against its provenance and checks all 18 fits, MC coefficients and both errors against `polarized-bias/fit-summary.json`. The older `data/SOURCES.md` entries for `polarized-bias/fit-summary.json` and `polarized-bias/ratios.csv` have their hash prefixes interchanged. The respective file prefixes are `50a03da8942dbbe8` and `c9d5f613c07a3ada`. The primary CSV has the documented prefix `31dcf2e2edec316e`.

### (c) Individual spin-correlation fits

[Uncertainty reductions](spin-reductions.csv) include all 35 evaluations at intervals of 500 updates. Each value is 100 times one minus the ratio of that coefficient's fitted uncertainty to its own step-zero uncertainty. All nine panels use the same scales. Each annotation gives the corresponding reduction at step 7,500 on the holdout. The nine values range from +2.23% (Crk) to +7.48% (Crn). The lines describe separate signal-only Asimov fits on the validation sample. Errors use fixed responses without a response MC nuisance. The previous 17,000-update numbers in the manuscript describe the validation endpoint.

The individual polarization histories remain available through the existing `tau_history` plotting module.
