# Figure 3 · Dileptonic top-quark pairs

[Combined PDF](Figure3_ttbar.pdf) · [PNG](Figure3_ttbar.png) · [Caption](Figure3_ttbar_caption.tex) · [REVTeX example](Figure3_ttbar_revtex.tex)

Run from `paper_plots` with the packages in `requirements.txt`.

```sh
python3 Figure3_ttbar.py --output output/figure3
python3 Figure3_ttbar.py --manuscript /path/to/main.tex --output output/figure3
```

The second command also writes a manuscript-comparison.csv for the 60 DGPO and PIDM cells in the supplied manuscript. The frozen split data determine the figure. The previous full-sample Table V snapshot in data/ttbar/figure3 is historical.

Compile `Figure3_ttbar_revtex.tex` with pdfLaTeX to see the combined figure at the full 510 TeX points. Set `\parts` to 1 to assemble the [legend](Figure3_ttbar_legend.pdf) and panels [(a)](Figure3_ttbar_a.pdf), [(b)](Figure3_ttbar_b.pdf) and [(c)](Figure3_ttbar_c.pdf) at the same size. The palette, markers and typography come from Figure 2. Layout, checkpoint choices and axis settings live in `figure3_config.py`.

## Retrospective split

[Selection trajectories](trajectories.csv) in (a) use 16,903 MG5 events for FPD and 11,596 after TT2L cuts for unfolding. The reference is the shared epoch-115 prediction at (1, 0). Relative FPD uses the empirical squared Gaussian Fréchet distance in six neutrino Cartesian components, scaled by the MC coordinate sample standard deviations. The vertical axis is the median reduction over 16 joint leading-top transverse momentum and pair-mass bins.

Each DGPO run was scanned every 100 updates. The loaders match prediction hashes, recompute all five medians and check the two ranks. The plot connects every 500th update plus the selected and last measurements. Lighter lines follow the selected point. The displayed column identifies every plotted checkpoint.

The [DGPO](../../data/ttbar/ablation/reward-split-30-70/locked-selection.json) and [PIDM](../../data/ttbar/ablation/pidm-split-30-70/locked-selection.json) choices minimize the mean rank of lower FPD and higher mean uncertainty reduction across leading-top pT, pair pT, pair rapidity and absolute dilepton Δφ/π. Ties go to the earliest checkpoint. The [Scratch selection](../../data/ttbar/ablation/scratch-val30-loss/selection-loss.csv) minimizes diffusion loss over five retained epochs. The full sample had already been monitored, including for selection of the epoch-115 model and retention of candidate checkpoints.

| Guidance | DGPO step | PIDM checkpoint | Selection FPD ratio | Selection median | Evaluation median | Bins improved on evaluation |
|---|---:|---|---:|---:|---:|---:|
| Population | 1,300 | Step 50 | 0.361 | 0.16% | 1.92% | 14/16 |
| Oracle | 2,900 | Epoch 21 | 5.468 | 4.57% | 4.89% | 16/16 |
| Combined | 4,800 | Step 20 | 0.609 | 2.91% | 4.45% | 16/16 |

The last four columns refer to DGPO. The two medians use different samples and the same leading-top observable.

## Evaluation

[Leading-top bins](leading-top-bins.csv) in (b) use the 26,789 selected evaluation events. The upper curves share the MC-neutrino denominator. The lower curves use the matched EveNet f.t. uncertainty in each bin. The curve for the combined reward is also checked against the independent per-bin export for step 4,800. The trajectory and bin tables retain the source key `hybrid` for this curve.

The [heatmap](heatmap.csv) in (c) shows all seven methods. [Unrounded checks](validation.csv) compare every recomputed value to the upstream evaluation table. FPD uses the 39,440 events before cuts. W₁ and unfolding use the selected events. The epoch-115 reference uses 4,096-event chunks for DGPO and Scratch and 2,048 for PIDM. Scratch appears only in (c), with a dash for no preference guidance.

Lavender indicates improvement, ochre indicates deterioration and off-white marks zero. The left scale saturates at ±90%. The right scale spans −18% to +7%, with a separate linear scale on each side of zero. Values are printed to one decimal place, including those outside the color range.

The three legacy files with `_flat` in their names are retained from revision `c6f4fee`. They show the earlier hybrid-only comparison and heatmap. Use the unsuffixed PDF and the linked panels above for the current figure.
