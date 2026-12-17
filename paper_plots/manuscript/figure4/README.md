# Figure 4 · Tau directions and spin measurements

[Combined figure](Figure4_ztautau.pdf) · [600 dpi preview](Figure4_ztautau.png) · [Caption](Figure4_ztautau_caption.tex) · [REVTeX example](Figure4_ztautau_revtex.tex)

## Reproduction

From `paper_plots`, use the dependencies in `requirements.txt` and run

```sh
python3 Figure4_ztautau.py --output output/figure4
```

The script reads the existing evaluation files and writes vector PDFs, 600 dpi PNGs and three CSV tables. `figure4_config.py` controls the print layout, axes, checkpoints and sample choices. `figures/ztautau_figure4_data.py` validates the input tables. The visual settings come from Figures 2 and 3.

Run pdfLaTeX on `Figure4_ztautau_revtex.tex` in the output directory to proof the figure at 510 TeX points. Set `\parts` to 1 to assemble the [legend](Figure4_ztautau_legend.pdf) and panels [(a)](Figure4_ztautau_a.pdf), [(b)](Figure4_ztautau_b.pdf) and [(c)](Figure4_ztautau_c.pdf) separately.

## Measurement checks

### (a) Two matched evaluations

| Model | Evaluation | W₁(Δθ_A) in mrad | Expected σ_C |
|---|---|---:|---:|
| EveNet f.t. | Epoch 287, update 0 | 1.327493 | 0.13830 |
| DGPO (hybrid reward) | Update 17,000 | 0.329466 | 0.13055 |

[Endpoint values](concurrence.csv) combine the unbinned distance to MC from `offsets/w1-metrics.json` with the nominal fit at each matching update. The loader converts radians to milliradians, checks `offsets/source-table.csv` and counts the entries including the tails in `offsets/histograms.npz`. It checks σ_C against the mean of the two fitted errors. The archived histograms do not contain the event-level offsets needed to repeat the unbinned calculation. No matched W₁ series was available between the two endpoints. The arrow shows the net change. The fit uncertainty describes expected precision only.

### (b) Independent polarization injections

[Residuals and fit errors](injections.csv) use `polarization-bias/fit-results.csv` and each model's frozen nominal response. Each of the three groups represents a separately simulated sample. Horizontal offsets separate the models. The residual subtracts the fiducial MC coefficient for that sample, independently of the injected polarization parameter. The vertical bars use the downward and upward fit errors. The MC standard error is listed separately in the CSV.

The loader verifies the SHA-256 of the fit CSV against its provenance and checks all 18 fits, MC coefficients and both errors against `polarized-bias/fit-summary.json`. The older `data/SOURCES.md` entries for `polarized-bias/fit-summary.json` and `polarized-bias/ratios.csv` have their hash prefixes interchanged. The respective file prefixes are `50a03da8942dbbe8` and `c9d5f613c07a3ada`. The primary CSV has the documented prefix `31dcf2e2edec316e`.

### (c) Individual spin-correlation fits

[Uncertainty reductions](spin-reductions.csv) include all 35 evaluations at intervals of 500 updates. Each value is 100 times one minus the ratio of that coefficient's fitted uncertainty to its own step-zero uncertainty. All nine panels use the same scales. Each annotation gives the final reduction. The curves describe separate signal-only Asimov fits on the 595,012-event nominal validation sample. They provide no estimate of the joint covariance.

The displayed final reductions and polarization fits agree with the rounded manuscript tables `tab:ztautau` and `tab:ztautau_bias`. The individual polarization histories remain available through the existing `tau_history` plotting module.
