# Z → ττ pull and linearity tests

Pseudo-experiments drawn from the 625,055 held-out events for EveNet f.t. (epoch 287) and DGPO with the combined reward (7,500 updates). Each of the 15 spin coefficients is fitted separately with each model's fixed nominal response and templates. Both models use the same draws of events.

## Main figure

Run `python plot.py --only tau_validation --formats pdf png` to render `ztautau-validation` and the supplementary before/after diagnostics.

- **(a) Calibrated bias and linearity.** Regress the calibrated mean shift on the achieved truth shift at the test points including zero. Slope and intercept errors use the known toy standard errors, conditional on the calibration and source events. For each coefficient, take the median of the absolute differences between mean calibrated and true shifts over the nonzero test points. There are four per coefficient except for the two negative shifts of C_kk. The text pools all 58 absolute differences before taking the median.
- **(b) Calibrated pulls and coverage.** At the nominal spin configuration, the dashed lines indicate zero mean, unit width and 68.27% coverage. The standard error of the coverage fraction is sqrt(p(1−p)/5000).
- **(c) Precision.** Compare the sample standard deviations of the estimates across the same 5,000 paired toys, first before calibration and then with each model calibrated separately. The raw SE rescales the paired bootstrap term by the ratio of the raw to calibrated SD ratios. The calibrated SE also includes the 64-group source MC jackknife. The likelihood-scan errors enter the pull and coverage checks. Both reductions use the observed spread of estimates.

| File | Content |
|---|---|
| `pulls.csv` | Pull mean, width and coverage at the nominal coefficients, 5,000 pseudo-experiments |
| `pull-histograms.csv` | The same pulls in 32 bins on [−4, 4], with counts outside this range |
| `linearity-points.csv` | Mean fitted shift against true shift. `expected_shift` comes from the fit without statistical fluctuations |
| `calibration.csv` | Offset and slope per coefficient and model |
| `precision.csv` | Standard deviation of the 5,000 estimates and its reduction with DGPO, before and after calibration (%) |
| `provenance.json` | Checkpoints, sample sizes, seed and file digests |

Shifts are in units of `sigma_ref`, the EveNet f.t. Asimov uncertainty of the coefficient.

- **Pull.** Fitted minus true value, divided by the uncertainty on the side of the true value. The uncertainties are the points where −2 ln L rises by one, with the fit restricted to positive expected yields. The Asimov comparison in `final_improvement` uses curvature errors instead. For C_nn with DGPO these are unreliable near the edge of the allowed range and give a pull width of 1.64 instead of 1.05.
- **Calibration.** The line uses `expected_shift` at requested shifts of 0, ±1 and ±2, weighted by 1/`toy_se`². The figure shows the `test` rows at 0, ±1.5 and ±3. Calibration and test share the same simulated events, so calibrated pull means near zero do not demonstrate an absence of bias.
- **Uncertainties.** `mean_se_mc`, `slope_mc_se` and `se_mc` cover the held-out simulated events only. Resampling the response and template events as well raises the uncertainty on the uncalibrated pull means from about 0.14 to about 0.25.
- **Shifted samples.** Events are reweighted with an approximate decay-angle distribution that keeps the spin density matrix positive semidefinite. Achieved shifts can be smaller than requested, and C_kk can only be lowered.
- **C_nr and C_rn.** Shifting one moves the fitted value of the other by about 0.9 of the shift in both models, so they are not independent tests.

`python plot.py --only tau_validation --formats pdf png` re-derives the calibration, the calibrated points and the reductions before drawing. `prepare/export_tau_validation.py` wrote the tables from the original study without refitting.
