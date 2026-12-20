# Figure 3 · Dileptonic top-quark pairs

[Combined PDF](Figure3_ttbar.pdf) · [PNG](Figure3_ttbar.png) · [Caption](Figure3_ttbar_caption.tex) · [REVTeX example](Figure3_ttbar_revtex.tex)

Run from `paper_plots` with the packages in `requirements.txt`.

```sh
python3 Figure3_ttbar.py --output output/figure3
python3 Figure3_ttbar.py --manuscript /path/to/main.tex --output output/figure3
```

The second command checks the 60 DGPO and PIDM entries against the manuscript's `tab:ttbar_methods` table. The snapshot in `data/ttbar/figure3/table-v.csv` comes from manuscript revision `1236eeee0fcdc0e19d448a0ba9f8814fce246b19`. The ten Scratch entries come from the [supervised evaluation](../../data/ttbar/ablation/scratch-epoch271/). Both commands leave the manuscript and input files unchanged.

Compile `Figure3_ttbar_revtex.tex` with pdfLaTeX to see the combined figure at the full 510 TeX points. Set `\parts` to 1 to assemble the [legend](Figure3_ttbar_legend.pdf) and panels [(a)](Figure3_ttbar_a.pdf), [(b)](Figure3_ttbar_b.pdf) and [(c)](Figure3_ttbar_c.pdf) at the same size. The palette, markers and typography come from Figure 2. Layout, checkpoint choices and axis settings live in `figure3_config.py`.

## Shared measurements

| Reward | DGPO updates | PIDM updates | Relative FPD | Median reduction | Bins improved |
|---|---:|---:|---:|---:|---:|
| Population | 3,000 | 60 | 0.138 | 1.4% | 14/16 |
| Oracle | 3,750 | 3,182 | 7.105 | 6.2% | 16/16 |
| Hybrid | 7,300 | 60 | 0.543 | 4.5% | 16/16 |

The final three columns refer to DGPO. The median is taken over the 16 binwise percentage reductions of the joint leading-top transverse momentum and top-pair mass measurement.

Scratch appears in (b) and (c). This supervised diffusion model was trained from random initialization without preference guidance. Epoch 271 had the lowest validation loss and was evaluated on the same MG5 sample. The [checkpoint record](../../data/ttbar/ablation/scratch-epoch271/provenance.json) identifies the same epoch-115 prediction as the DGPO baseline (`native/dgpo0`, 4,096-event chunks). The loader checks its hash, full-sample FPD, four W1 distances and 80 bin uncertainties. It recomputes each median from the 16 binwise reductions. The leading-top median is −15.6%, indicating larger uncertainties than EveNet f.t.

* [Trajectories](trajectories.csv) start at EveNet f.t. (1, 0). The log horizontal axis shows FPD divided by the shared step-zero FPD. The [FPD history](../../data/ttbar/fpd_history/fpd-every500.csv) uses the squared Gaussian Fréchet distance on all 56,343 validation events before selection. The six Cartesian neutrino momentum components are standardized using MC means and sample standard deviations. The vertical axis uses the 38,385 selected events.
* Solid lines connect measured checkpoints in training order, every 500 updates through 3,500 for all three runs. The population report lies on its trajectory at 3,000. The oracle and hybrid lines extend directly from 3,500 to their reported checkpoints at 3,750 and 7,300. The loader checks prediction hashes for each FPD and unfolding pair, including the hybrid run called `nominal` in the unfolding archive. It recomputes all common medians from per-bin errors. Checkpoints with only FPD measurements are omitted.
* [Leading-top bins](leading-top-bins.csv) use `4 * mtt_bin + observable_bin`. All five upper curves share the MC-neutrino denominator in `unfolding_bins/source-table.csv`. The four lower curves use the EveNet f.t. uncertainty in each bin. The grey Scratch steps use [the supervised bin errors](../../data/ttbar/ablation/scratch-epoch271/joint-svd-by-bin.csv). Population uses the classifier history at 3,000 and step zero. Oracle and hybrid use the native comparisons in `ablation/unfolded-by-bin.csv`. The population reduction is negative in the last pT bin of each of the two highest mass regions.
* The loader checks the common baseline draw hash, the hybrid input hash, the sample sizes (56,343 input and 38,385 selected), the sampling and SVD settings, bin order, truth counts and MC errors in the history files, and all native baseline errors. The hybrid result also agrees with the original per-bin table. The CSV files support aggregate checks only. They do not include individual event identifiers.
* [Table V checks](validation.csv) reproduce all 60 values to one decimal place. DGPO FPD uses each reported checkpoint from the FPD history, including population at 3,000 updates. PIDM FPD uses the native full-validation comparison with its own pretrained draw.
* The [heatmap](heatmap.csv) lists all 70 displayed values in panel order. The dash under Guidance means no preference guidance. DGPO and PIDM share the labels Population (classifier), Oracle (matched top-quark four-momentum) and Hybrid (both). Lavender indicates improvement, ochre indicates deterioration and off-white marks zero. The left scale saturates at ±90%. The right scale is linear on each side of zero, spanning −18% to +7% to resolve the five Scratch medians and the DGPO gains. All labels retain the numerical values to one decimal place. Unrounded values are in `validation.csv` and the [Scratch metrics](../../data/ttbar/ablation/scratch-epoch271/metrics.csv).

The three legacy files with `_flat` in their names are retained from revision `c6f4fee`. They show the earlier hybrid-only comparison and heatmap. Use the unsuffixed PDF and the linked panels above for the current figure.
