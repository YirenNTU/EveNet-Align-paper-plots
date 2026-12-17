# Figure 3 · Dileptonic top-quark pairs

[Combined PDF](Figure3_ttbar.pdf) · [PNG](Figure3_ttbar.png) · [Caption](Figure3_ttbar_caption.tex) · [REVTeX example](Figure3_ttbar_revtex.tex)

Run from `paper_plots` with the packages in `requirements.txt`.

```sh
python3 Figure3_ttbar.py --output output/figure3
python3 Figure3_ttbar.py --manuscript /path/to/main.tex --output output/figure3
```

The second command also checks all 60 entries against the manuscript's `tab:ttbar_methods` table. Both commands leave the manuscript and input files unchanged. The snapshot in `data/ttbar/figure3/table-v.csv` comes from manuscript revision `1236eeee0fcdc0e19d448a0ba9f8814fce246b19`.

Compile `Figure3_ttbar_revtex.tex` with pdfLaTeX to see the combined figure at the full 510 TeX points. Set `\parts` to 1 to assemble the [legend](Figure3_ttbar_legend.pdf) and panels [(a)](Figure3_ttbar_a.pdf), [(b)](Figure3_ttbar_b.pdf) and [(c)](Figure3_ttbar_c.pdf) at the same size. The palette, markers and typography come from Figure 2. Layout, checkpoint choices and axis settings live in `figure3_config.py`.

## Shared measurements

| Reward | DGPO updates | PIDM updates | Relative neutrino pT W₁ | Median reduction | Bins improved |
|---|---:|---:|---:|---:|---:|
| Population | 3,000 | 60 | 0.377 | 1.4% | 14/16 |
| Oracle | 3,750 | 3,182 | 3.632 | 6.2% | 16/16 |
| Hybrid | 7,300 | 60 | 0.946 | 4.5% | 16/16 |

The final three columns refer to DGPO. The median is taken over the 16 binwise percentage reductions of the joint leading-top transverse momentum and top-pair mass measurement.

* [Trajectories](trajectories.csv) start at EveNet f.t. (1, 0). Solid lines connect the measured checkpoints in training order, every 500 updates through 3,500 for all three runs. The population report lies on its trajectory at 3,000. The oracle and hybrid lines extend directly from 3,500 to their reported checkpoints at 3,750 and 7,300, respectively. The loader recomputes all common medians from per-bin errors. To change the horizontal axis, supply the measured checkpoint reductions to `history()` and select the metric, ratio column, label, ticks and limits in `X_METRIC`. Missing evaluations are never interpolated.
* [Leading-top bins](leading-top-bins.csv) use `4 * mtt_bin + observable_bin`. Solid steps use the same colours as the trajectory markers. All upper curves share the MC-neutrino denominator in `unfolding_bins/source-table.csv`. The three lower curves use the EveNet f.t. uncertainty in each bin. Population uses the classifier history at 3,000 and step zero. Oracle and hybrid use the native comparisons in `ablation/unfolded-by-bin.csv`. The population reduction is negative in the last pT bin of each of the two highest mass regions.
* The loader checks the common baseline draw hash, the hybrid input hash, the sample sizes (56,343 input and 38,385 selected), the sampling and SVD settings, bin order, truth counts and MC errors in the history files, and all native baseline errors. The hybrid result also agrees with the original per-bin table. The CSV files support aggregate checks only. They do not include individual event identifiers.
* [Table V checks](validation.csv) record all 60 values and the numerical source for each. Fifty-nine reproduce to one decimal place from matched evaluations. Population DGPO FPD at 3,000 updates uses the table's 86.2% directly. The available native FPD file measures 3,050 updates. Each run uses its own pretrained draw. The two broken oracle DGPO bars keep the full signed values in the plotting data. Only the visible rectangles are clipped.

The three legacy files with `_flat` in their names are retained from revision `c6f4fee`. They show the earlier hybrid-only comparison and heatmap. Use the unsuffixed PDF and the linked panels above for the current figure.
