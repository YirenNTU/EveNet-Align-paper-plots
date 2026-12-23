# Figure 4 · Calibrated spin measurements in Z → ττ

[Vector PDF](Figure4_ztautau.pdf) · [600 dpi PNG](Figure4_ztautau.png) · [Caption](Figure4_ztautau_caption.tex) · [REVTeX example](Figure4_ztautau_revtex.tex)

From `paper_plots`, install the packages in `requirements.txt` and run

```sh
python3 Figure4_ztautau.py --output output/figure4
cd output/figure4
pdflatex Figure4_ztautau_revtex.tex
```

The artwork is 510 TeX points wide. In the example, set `\parts` to 1 to stack the [legend](Figure4_ztautau_legend.pdf), [(a)](Figure4_ztautau_a.pdf), [(b)](Figure4_ztautau_b.pdf), [(c)](Figure4_ztautau_c.pdf) and [(d)](Figure4_ztautau_d.pdf) at their native widths with no gaps. The plotting areas in (b) through (d) have the same height and share the coefficient labels in (d). Only the last PDF includes the bottom margin for these labels. The [layout settings](../../figure4_config.py) use the typography and print dimensions of Figures 2 and 3.

## Frozen inputs

The [validation study](../../data/ztautau/validation/README.md) compares epoch 287 and DGPO with the combined reward at 7,500 updates on 625,055 held-out events. The tables and [upstream loader](../../figures/tau_validation.py) come from [YirenNTU commit a9b923f](https://github.com/YirenNTU/EveNet-Align-paper-plots/commit/a9b923f227d1115a8ae605cb0e8184bed98734ab). The [Figure 4 loader](../../figures/ztautau_figure4_data.py) checks the [manifest](../../data/ztautau/validation/provenance.json) and the upstream loader checks the five table digests, all calibration fits, the nominal pull histograms and both precision ratios. The manifest also records digests for four original study inputs held outside this repository.

### (a) [Calibrated response and residuals](calibrated-response.csv)

For each method and coefficient, the calibration uses `expected_shift` against `true_shift` on calibration rows with weights 1/`toy_se`². The plotted rows are all 146 test measurements. The nominal calibration and test rows use 1,000 and 5,000 toys respectively. Each nonzero shift uses 200 toys. The two sets share underlying simulated events.

The measured shift is (`toy_shift` − offset)/slope with standard error `toy_se`/|slope|. Subtracting the achieved shift gives the bias. The exported `fit_intercept` and `fit_slope` describe the weighted residual line. Add one to this slope for the fitted-shift line. Both lines stop at the achieved limits. Both models' markers and symmetric error bars are centered at the achieved shift, so they can overlap. Only downward injections and zero are available for C_kk.

### (b) [Pull means and whisker endpoints](pull-whiskers.csv)

The pull uses the likelihood-interval uncertainty toward the truth. Each coefficient has two EveNet f.t. entries followed by two DGPO entries. Within each pair in (b) and (c), the open marker on the left shows the uncalibrated result and the filled marker on the right the calibrated result. Whiskers in (b) are dashed before calibration and solid after. The marker is the mean pull. Each whisker extends one standard deviation of the pull distribution on either side of the mean. The light gray band spans −1 to +1. The [calibrated summary](calibrated-pulls.csv) retains the standard errors of the mean and width for reference. Neither error sets a whisker length.

### (c) [Coverage before and after calibration](coverage.csv)

The dashed line marks the nominal 68.27%. The light gray band spans the 2.5th to 97.5th percentiles of the binomial count divided by the number of nominal pseudo-experiments in the manifest. With 5,000 trials the inclusive range is 3,349–3,478 successes (66.98–69.56%). The axis is centered on the binomial median of 3,414 successes (68.28%). Discreteness makes the enclosed probability about 95.18%. The CSV records the endpoints, median and inclusion flag. The empirical standard error remains in the table for reference only.

The band describes pointwise toy fluctuations for independent trials conditional on fixed calibration, response matrices and templates. The coefficients and models share draws, so the band does not give simultaneous coverage. Calibration and validation also share underlying simulated events.

### (d) [Uncertainty reduction](precision.csv)

The dashed curve uses 100(1 − SD_DGPO/SD_EveNet). The solid curve divides each SD by the corresponding calibration slope before forming the ratio. Only the calibrated reduction has a tabulated standard error, combining the toy and finite held-out MC components in quadrature. Lines connect categorical measurements as a visual guide. The response matrices and templates remain fixed. The C_nr and C_rn injections are coupled.

## Supplementary studies

Run these commands from `paper_plots` to recreate the [previous figure and polarization tests](supplement/README.md), full pull distributions, angular reconstruction and training histories separately.

```sh
python3 Figure4_ztautau_supplement.py --output output/figure4/supplement
python3 plot.py --only tau_validation tau_offsets tau_history --formats pdf --output output/figure4/supplement
```

The archived polarization tests and training histories include the older 17,000-update study. The main figure reads only the frozen validation tables.
