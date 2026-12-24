# Figure 4 · Calibrated spin measurements in Z → ττ

[15-coefficient comparison](Figure4_ztautau.pdf) · [Group means](Figure4_ztautau_rewards.pdf) · [600 dpi PNG](Figure4_ztautau.png) · [Caption](Figure4_ztautau_caption.tex) · [REVTeX example](Figure4_ztautau_revtex.tex)

From `paper_plots`, install the packages in `requirements.txt` and run

```sh
python3 Figure4_ztautau.py --output output/figure4
cd output/figure4
pdflatex Figure4_ztautau_revtex.tex
pdflatex -jobname=rewards '\def\showoracle{}\input{Figure4_ztautau_revtex.tex}'
```

The artwork is 510 TeX points wide. Set `\parts` to 1 to stack the [legend](Figure4_ztautau_legend.pdf), [(a)](Figure4_ztautau_a.pdf), [(b)](Figure4_ztautau_b.pdf), [(c)](Figure4_ztautau_c.pdf) and [(d)](Figure4_ztautau_d.pdf) at their native widths with no gaps. All panels compare fine-tuned EveNet (epoch 287), oracle only (3,000 steps) and combined reward (7,500 steps). The existing `\showoracle` switch selects the alternative layout with [labeled coverage](Figure4_ztautau_rewards_c.pdf) and [group means](Figure4_ztautau_rewards_d.pdf). Both layouts keep the three lower plotting areas equally tall. The [layout settings](../../figure4_config.py) use the typography and print dimensions of Figures 2 and 3.

## Frozen inputs

The [three-model study](../../data/ztautau/ablation/README.md) from [YirenNTU 2bae116](https://github.com/YirenNTU/EveNet-Align-paper-plots/commit/2bae116c52b493f5e1649a0bb0318dfe554d8b6c) uses the same draws from 625,055 held-out events. [Figure 4](../../figures/ztautau_figure4_data.py) checks the [manifest](../../data/ztautau/ablation/provenance.json), table hashes, checkpoints, sample sizes and weighted validation fits. The [shared loader](../../figures/tau_reward_validation.py) verifies the calibration transformations and recomputes both sets of reductions from the toy standard deviations. The original [two-model study](../../data/ztautau/validation/README.md) provides an additional check on EveNet and combined-reward results. The different training lengths limit the interpretation of differences between rewards.

### (a) [Calibrated response and residuals](calibrated-response.csv)

For each method and coefficient, the calibration uses `expected_shift` against `true_shift` on calibration rows with weights 1/`toy_se`². The requested shifts are 0, ±1 and ±2 for calibration and 0, ±1.5 and ±3 for testing. Fits use the achieved shifts. There are 73 test measurements per model, 219 in total. The nominal calibration and test rows use 1,000 and 5,000 toys respectively. Each nonzero shift uses 200 toys. The two sets share underlying simulated events.

The measured shift is (`toy_shift` − offset)/slope with standard error `toy_se`/|slope|. Subtracting the achieved shift gives the bias. The exported `fit_intercept` and `fit_slope` describe the weighted residual line. Add one to this slope for the fitted-shift line. Both lines stop at the achieved limits. All three models’ markers and symmetric error bars are centered at the achieved shift, so they can overlap. Only downward injections and zero are available for C_kk.

### (b) [Pull means and whisker endpoints](pull-whiskers.csv)

The pull uses the likelihood-interval uncertainty toward the truth. Each coefficient has three pairs in order from left to right. They show EveNet f.t., oracle only and combined reward. Within each pair in (b) and (c), the open marker on the left shows the uncalibrated result and the filled marker on the right the calibrated result. Whiskers in (b) are dashed before calibration and solid after. The marker is the mean pull. Each whisker extends one standard deviation of the pull distribution on either side of the mean. The light gray band spans −1 to +1. The [calibrated summary](calibrated-pulls.csv) retains the standard errors of the mean and width for reference. The Oracle3000 export supplies only the total standard error of the mean, so the two component columns are empty for those rows. Neither error sets a whisker length.

### (c) [Coverage before and after calibration](coverage.csv)

The dashed line marks the nominal 68.27%. The light gray band spans the 2.5th to 97.5th percentiles of the binomial count divided by the number of nominal pseudo-experiments in the manifest. With 5,000 trials the inclusive range is 3,349–3,478 successes (66.98–69.56%). The axis is centered on the binomial median of 3,414 successes (68.28%). Discreteness makes the enclosed probability about 95.18%. The CSV records the endpoints, median and inclusion flag. The empirical standard error remains in the table for reference only.

The band describes pointwise toy fluctuations for independent trials conditional on fixed calibration, response matrices and templates. The coefficients and models share draws, so the band does not give simultaneous coverage. Calibration and validation also share underlying simulated events.

### (d) [Uncertainty reduction](precision.csv)

For each coefficient, the left pair of overlaid bars shows oracle only and the right pair shows combined reward. The [input table](../../data/ztautau/ablation/coefficient-precision.csv) has three contrasts. Only the 30 rows with `reference=EveNet287` enter this figure. Hatched bars show 100(1 − SD_DGPO/SD_EveNet) before calibration. The narrower solid bars use each model's SD after dividing by its fitted calibration slope. The output fields `sd_evenet` and `sd_dgpo` are uncalibrated. All bars start at zero, including the negative calibrated combined-reward result for C_nk.

Whiskers on the solid bars show one standard error. They combine a paired bootstrap of the nominal toys and a finite-source MC jackknife in quadrature. The response matrices and templates remain fixed. The C_nr and C_rn injections are coupled.

The [alternative layout](Figure4_ztautau_rewards.pdf) uses [group means](reward-summary.csv) over six polarizations, nine correlations and all 15 coefficients. These are arithmetic means of the individual percentage reductions at each calibration stage. Group uncertainties come from the paired study and account for shared draws.

## Supplementary studies

Run these commands from `paper_plots` to recreate the [previous figure and polarization tests](supplement/README.md), full pull distributions, angular reconstruction and training histories separately.

```sh
python3 Figure4_ztautau_supplement.py --output output/figure4/supplement
python3 plot.py --only tau_validation tau_ablation tau_offsets tau_history --formats pdf --output output/figure4/supplement
```

The archived polarization tests and training histories include the older 17,000-update study. The main figure uses the paired three-model study.
