# Figure 3 · Dileptonic top-quark pairs

[Figure 3](Figure3_ttbar.pdf) · [PNG](Figure3_ttbar.png) · [Alternative with flattened bins](Figure3_ttbar_flat.pdf) · [Caption](Figure3_ttbar_caption.tex)

The main version compares the four mass regions within each leading-top transverse-momentum bin. The small horizontal offsets separate the mass regions within a category. In the [alternative](Figure3_ttbar_b_flat.pdf), the repeated ticks mark the three interior bin edges. Both versions use the same 16 measurements.

## Reproduction

Run these commands from paper_plots with the packages in requirements.txt.

```sh
python3 Figure3_ttbar.py --output output/figure3
python3 Figure3_ttbar.py --manuscript /path/to/main.tex --output output/figure3
```

The second form also parses the live table and checks all 60 cells against the archived table. The manuscript is read only. The source snapshot in data/ttbar/figure3/table-v.csv comes from tab:ttbar_methods at manuscript revision 1236eeee0fcdc0e19d448a0ba9f8814fce246b19. Figure 2 supplies the shared print width, font settings, palette and model markers. Edit figure3_config.py to change layout, checkpoints or scales.

Compile Figure3_ttbar_revtex.tex in this directory for an example at 510 TeX points. Set the parts switch to 1 in that example to place the [legend](Figure3_ttbar_legend.pdf) and panels [(a)](Figure3_ttbar_a.pdf), [(b)](Figure3_ttbar_b.pdf) and [(c)](Figure3_ttbar_c.pdf) separately at the same size. The assembled files already include the legend. The alternative panel (b) has the same physical size.

## Numerical checks

* [Trajectories](trajectories.csv) use the common epoch-115 draw and seven evaluations per arm from reward_history_every500. The loader checks the candidate hashes and recalculates the medians from the 16 individual SVD errors at each evaluation. The diffusion point appears once per arm in the CSV and once on the plot. The population points at 2,500 and 3,500 updates nearly coincide. The 3,000 point belongs to the connected series. The oracle and hybrid reports at 3,750 and 7,300 lie outside the shared budget and appear as isolated markers.
* [Leading-top bins](leading-top-bins.csv) come from unfolding_bins/source-table.csv. The baseline and hybrid uncertainties agree bin by bin with the native 7,300 comparison in ablation/unfolded-by-bin.csv. All 16 reductions are positive. Horizontal offsets within a category have no physical meaning.
* [Cell checks](validation.csv) use the table value for each printed entry. Fifty-nine cells also reproduce to one decimal from matched numerical evaluations. The sole blank in recomputed_pct is the population DGPO FPD at step 3,000. Its 86.2% value comes directly from the manuscript. The older FPD summary uses 3,050 updates for that arm. The four distances and five uncertainty reductions for this row are checked against the 3,000 history. The full-sample FPD definition is used throughout.
* Each method uses its own pretrained draw. DGPO uses 3,000, 3,750 and 7,300 updates in population, oracle and hybrid order. The corresponding PIDM steps are 60, 3,182 and 60. Positive entries are reductions. The diverging scales clip only the colours, at ±90% and ±7%. Every printed number retains its sign and one decimal place. No intervals or coverage estimates are inferred from these measurements.
