# Angular fidelity and calibrated spin precision

Run `python plot.py --only tau_ablation --formats png pdf` from paper_plots. The two checkpoints use different training lengths. The comparison describes their performance on the same 625,055 held-out events. It cannot isolate the causal effect of the classifier.

- `offsets.csv` uses unbinned full-range W1 in mrad for four angular offsets. Both predictions and MC targets were matched by four event identifiers. The phi seam is at −π/2. Errors on reductions use 20 paired bootstrap draws of events. Positive values indicate better agreement. The prediction manifest digests and seed are in `provenance.json`.
- `precision.csv` uses the same [validation study](../validation/README.md) and event draws for fine-tuned EveNet epoch 287, combined step 7500 and oracle-only step 3000. The plotted values are means of individual percentage reductions in the spread of the calibrated estimates. Errors combine a paired bootstrap over nominal toys and a finite-source MC jackknife over the calibration slopes. Responses and templates are fixed. Counts in `positive_95` use pointwise intervals.
## Reproduce the three figures

From `paper_plots`, run `python plot.py --only tau_ablation --formats pdf png`. The [captions](CAPTION.md) describe the estimates and error bars.

| Figure | Frozen inputs |
|---|---|
| [Fidelity and precision](../../../output/Ztautau/Spin_Correlation/ablation/ztautau-fidelity-precision.pdf) | `offsets.csv` and `precision.csv` |
| [Angular distributions and ratios to MC](../../../output/Ztautau/Spin_Correlation/ablation/ztautau-reward-offsets.pdf) | `offset_histograms.npz` contains counts for MC, epoch287, step3000 (oracle only) and step7500 (combined). W₁ uses the original unbinned samples. |
| [Spin validation for 15 coefficients](../../../output/Ztautau/Spin_Correlation/ablation/ztautau-reward-validation.pdf) | `linearity.csv`, `validation.csv`, `calibration.csv`, `uncertainty.csv` and `coefficient-precision.csv` |

The local spin study uses the same event draws for all three reconstructions. The calibration in `calibration.csv` comes from fits to noise-free expectations at requested shifts of 0, ±1 and ±2 in units of the fine-tuned EveNet Asimov uncertainty. Each estimate and its scan limits are transformed by the same fitted intercept and slope. The lines in panel (a) fit the validation points, with parameters in `validation.csv`. These points use 5,000 nominal draws and 200 draws at each nonzero requested shift (±1.5 and ±3). The horizontal axis uses the achieved truth shift after the physicality correction. Only negative nonzero shifts are available for C_kk. The 58 nonzero test shifts use approximate angular reweighting and share the underlying MC with the calibration.

The plotted reductions compare `toy_sd` in `uncertainty.csv` with the same column for EveNet287 at the same calibration stage. The scan errors enter the pull and coverage tests. The separate Asimov column is for reference. The plot uses the EveNet287 reference rows of `coefficient-precision.csv`, which also includes the paired oracle versus combined comparison. The 95% coverage band bounds are the binomial count quantiles for 5,000 trials at 0.6827. The study holds the response and central templates fixed and does not include model retraining or detector systematics.
