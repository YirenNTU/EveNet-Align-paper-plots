# paper_plots — figures for the DGPO ttbar / Z→ττ paper

Same layout idea as [EveNet_Result_Plot](https://github.com/EveNet-HEP/EveNet_Result_Plot): frozen result tables in
`data/`, one shared style file, per-figure settings in one config, and a single `plot.py` that redraws everything.
Restyling a figure never needs NERSC, a GPU or ROOT.

```
python plot.py                                   # all figures -> output/
python plot.py --only ttbar_history tau_history  # a subset
python plot.py --formats png pdf
python plot.py --output ../Paper_Figures         # write straight into EveNet-Align/Paper_Figures
```

Requirements: `numpy pandas matplotlib` (see `requirements.txt`).

## Where to change things

| To change | Edit |
|---|---|
| a method's color, display name, line style | `styles/style.py` |
| font sizes, line width, dpi | `BASE_STYLE` in `config.py` (`styles/theme.py` holds the class) |
| figure size, steps shown, observables, arms, y limits, which C2 step | that figure's entry in `config.py` |
| drawing code | `figures/<figure>.py` |

Every figure folder in `output/` also gets `source-table.csv` (the plotted numbers), `CAPTION.md` (question +
caption with population, reference, uncertainty definition) and `provenance.json` (input hashes). Run details
(steps, event counts, sampler) live in the caption, not on the figure.

**As few words on the plot as possible** (user rule, 2026-12-10). The plot keeps only what a reader needs to
decode it: axis labels with units, tick labels, and a short legend. Everything descriptive goes in `CAPTION.md`:
no figure or panel titles, no in-panel labels that say what a panel shows (e.g. "More probable solution": write
"left: ..., right: ..." in the caption), no settings or numbers boxes. Shorten legend entries to the distinguishing
word ("Classifier only", not "DGPO classifier only") and name the shared part once in the caption. Panels that
share an axis quantity share one axis label (`fig.supxlabel`). When a caption gains a word the plot lost, check
the caption still says it.

## Figures

| key | output folder | shows |
|---|---|---|
| `ttbar_history` | `ttbar/Unfolded_Uncertainty/training_history_every500` | median per-bin unfolded-uncertainty reduction vs policy step, DGPO 30/70 hybrid, every 500 steps + latest (8150); one PNG per observable |
| `ttbar_distributions` | `ttbar/distribution/pretrained_vs_dgpo_step7300` | neutrino pT, η, φ and top mass, pretrained vs DGPO 30/70 hybrid step 7300, native nu2flow bins |
| `ttbar_ablation` | `ttbar/Unfolded_Uncertainty/method_comparison_scorecard` | seven methods including supervised diffusion from scratch, with FPD, W1 and five unfolded uncertainties relative to each matched epoch-115 draw |
| `ttbar_reward_history` | `ttbar/Unfolded_Uncertainty/reward_ablation_history` | DGPO hybrid vs classifier-only vs truth-only, every 500 policy updates to 3500: median unfolded-uncertainty reduction (top) and marginal W1 improvement to MC (bottom) |
| `ttbar_group_size` | `ttbar/Unfolded_Uncertainty/group_size_k3_vs_k6` | median unfolded-uncertainty reduction vs policy updates, DGPO hybrid with group size K = 3 vs K = 6, every 500 updates to 6000, shared step-0 draw |
| `ttbar_fpd_history` | `ttbar/fpd_history` | FPD / FPD(pretrained), log axis, every 500 updates for DGPO classifier only, 30/70 hybrid and truth only; reported checkpoints starred; data from `prepare/export_ttbar_fpd_history.py` |
| `ttbar_unfolding_stress` | `ttbar/Unfolded_Uncertainty/mtt_stress_bias_step7300` | per-bin unfolding bias, DGPO step 7300 vs pretrained, and median uncertainty reduction, under unstressed and m_tt-stressed sampling pseudo-data |
| `ttbar_unfolding_tilts` | `ttbar/Unfolded_Uncertainty/mtt_tilt_stress_step7300` | median unfolded-uncertainty reduction, DGPO step 7300 vs pretrained, for unstressed and five m_tt-tilted pseudo-data |
| `tau_offsets` | `Ztautau/distribution/angular_offsets_pretrained_vs_dgpo` | Δθ, Δφ offsets for both τ, pretrained vs DGPO step 17000 vs MC, with ratio panels |
| `tau_history` | `Ztautau/Spin_Correlation/training_history_every500` | uncertainty reduction of B (6), C_ij (9) and legacy concurrence every 500 steps to 17000; grids + one PNG per coefficient in `single/` |
| `toy_normalized_conditional` | `toy/normalized_conditional` | **paper Fig. `fig:toy_conditional`**: toy v9, generated solutions around both solutions on one axis (solutions at ±4 w), target vs pretrained vs distribution-level / event-level / combined preference, policy step 15,000 |
| `toy_preferences` | `toy/preferences` | [Proposed Figure 2](manuscript/toy/preferences/toy-preferences.pdf) with conditional shapes, expected and empirical precision, bias, pull and coverage |
| `toy_conditional_width` | `toy/conditional_width` | same toy v9 histograms as two panels (less / more probable solution), offset from the nearest solution in units of the peak width w |
| `toy_unfolded_per_bin` | `toy/unfolded_uncertainty_per_bin` | toy v9 relative unfolded uncertainty per cos ω bin (top) and reduction vs pretrained (bottom), mean of 5 replicas |
| `toy_coverage` | `toy/coverage` | toy v9 coverage of the true ξ by the 68.27% intervals (Poisson + response statistics), 500 fresh pseudo-experiments per model and true ξ, grey band = predeclared acceptance |
| `ztautau_polarization_shapes` | `ztautau/polarization_shapes` | **paper Fig. `fig:ztautau_bias`** (bias test): signed cos θ_k per τ leg, nominal and P = +1 / −1 / 0.5 samples, hadronic and leptonic rows, truth vs pretrained (epoch 287) vs DGPO (step 17000), `overlap` selection (same events for every curve) |
| `ztautau_polarized_bias` | `ztautau/polarized_bias` | bias test as ratios: polarized / nominal shape per sample (not in the paper; the fitted B_k, C_kk are the paper table `tab:ztautau_bias`, from `data/ztautau/polarized-bias/fit-summary.json`) |

Every module re-derives what it plots from the saved inputs and asserts agreement with the saved summaries
(per-bin → median, sigma → reduction, histogram counts), so a wrong input fails loudly instead of plotting.

### Toy and bias-test figures (added 2026-12-12)

```
python plot.py --only toy_normalized_conditional toy_conditional_width toy_unfolded_per_bin toy_coverage \
                      ztautau_polarization_shapes ztautau_polarized_bias --formats pdf png
```

The two figures marked **paper** above reproduce the PDFs in the Overleaf project pixel for pixel. The toy figures share
`_TOY_COMMON` in `config.py` (legend names, Okabe-Ito colours, line widths); check a new palette with
`python styles/cvd_check.py` (edit its `sets`; needs `pip install colorspacious`). Axes follow EveNet_Result_Plot (`styles/result_plot.py`). The toy figures are drawn on
a large canvas (`fig_in`) and scaled down in LaTeX, so change font sizes and widths together with `fig_in`.
The toy conditional figures read per-event offsets (`data/toy/v9/conditional-events.npz`), so `range` and `bin_width` in
their config entry can be anything (keep `gap` >= the range end for `toy_normalized_conditional`); the paper uses
(-4, 4) and 0.2 w. The Z->tautau shapes and the toy per-bin uncertainty are saved binned (10 and 4 bins), so only their
style can change. `ztautau_polarization_shapes` takes `"selection"`: `overlap` (paper), `no-cuts` or `individual-cuts`.

### Figure 2 · Statistical validation

Run from `paper_plots/` with the existing requirements.

```bash
python plot.py --only toy_preferences --formats pdf png
```

The new figure goes to `output/toy/preferences/`. The [manuscript version](manuscript/toy/preferences/toy-preferences.png)
uses layout C. Each row pairs a normalized conditional histogram with the precision of the same model.
The four diagnostics below follow the same order. [Layout A](manuscript/toy/preferences/toy-preferences-layout-a.png)
uses a two-by-two grid to give the peaks more height. [Layout B](manuscript/toy/preferences/toy-preferences-layout-b.png)
overlays all five distributions above two full-width panels. The existing figure is unchanged.
See the [LaTeX caption](figures/toy_preferences.tex) and [diagnostics CSV](manuscript/toy/preferences/source-table.csv).

* Panel (a) uses the original event offsets and shared normalization over all 200,000 events. At the paper binning
  the script reconciles the counts against the saved histograms. The two displayed origins are separated for clarity.
* Panel (b) uses the five-replica mean of `sigma_asimov` in `poi-toys-summary.json` at injected ξ = 0.5.
  The separate single-panel `sigma_xi` in `eval-step15000.json` comes from a different evaluation.
  The empirical value is the sample SD across 500 fresh pseudo-experiments at fixed response.
  As a check, weights fitted to the four bin counts at the first injection reproduce the saved estimates
  and propagated counting errors at all three injections. These weights never enter the plotted results.
* Panel (c) uses the injected ξ for every residual. Pulls and coverage include the quadrature sum of the
  per-experiment counting and response errors. The grey band uses the nominal binomial error from `toy_coverage`.
  A point inside it can still have nonzero bias. Errors on means are sample SD divided by √500.
  Errors on the empirical SD and pull width come from resampling complete pseudo-experiments within each cell.
  All SDs use `ddof=1`. The 5,000 bootstrap draws and seed are configurable in `config.py`.

The CSV uses unscaled units and coverage fractions. Asimov values are left blank away from ξ = 0.5.
The plotted DGPO variants use the population density ratio alone, the simulation-truth oracle alone or
both with oracle weight 0.3. Each is a single run at 15,000 updates. The error bars describe finite
pseudo-experiment samples and do not measure variation across training runs.

## Data

`data/SOURCES.md` lists where every file came from and its sha256. To add results (a later checkpoint, a new arm),
copy the new table into `data/`, update `SOURCES.md`, rerun `plot.py`.

### TTbar diffusion from scratch

Run `python plot.py --only ttbar_ablation --formats png pdf` to redraw the seven-row comparison.
The scratch row uses the checkpoint with minimum validation loss (epoch 271) and the epoch-115
DGPO reference with the same 4,096-event chunks. The same MG5 validation sample was used to select
the checkpoint and evaluate it. The three-row reward comparison remains separate.

The frozen tables in `data/ttbar/ablation/scratch-epoch271/` include the 80 joint-bin uncertainties,
full-sample and JetNet FPD, W1, optional MAE and checkpoint provenance. To rebuild these tables on
the analysis workstation with the original JetNet 0.2.5 wheel and the downloaded validation cache, run

```bash
/opt/miniconda3/envs/MyEve/bin/python prepare/export_ttbar_scratch.py \
    --cache ~/EveNet-private/artifacts/ttbar-scratch-validation-run-01 \
    --jetnet-wheel /path/to/jetnet-0.2.5-py3-none-any.whl
```

The exporter uses the original `build_fpd.py` in `EveNet-Align/Paper_Figures/ttbar/Unfolded_Uncertainty/ttbar-jetnet-fpd-step7300`.
It checks the validation IDs, targets, visible inputs, selection and all epoch-115 reference values before export.

### ttbar scorecard: full-sample FPD with intervals

The FPD column uses the full-sample FPD in `data/ttbar/ablation/fpd-full-validation.csv` (`"fpd": "full"`);
`"fpd": "jetnet"` switches to the JetNet-extrapolated values. To add 95% paired event-bootstrap intervals and the
MC half-split floor, download the arm caches once and run:

```
bash prepare/fetch_ttbar_caches.sh ~/ttbar-caches
python prepare/compute_fpd.py --bundle /Users/yirenwu/Ztautau/ml_pipeline/artifacts/ttbar_full_validation_frechet/run-01/matched-mg5-k1.npz \
    --scratch ~/EveNet-private/artifacts/ttbar-scratch-validation-run-01 \
    --download ~/ttbar-caches          # NumPy + SciPy only; writes data/ttbar/ablation/fpd-full-bootstrap.csv
```

then point `fpd_full` in `config.py` to `data/ttbar/ablation/fpd-full-bootstrap.csv`. The script checks every arm against the recorded prediction hashes and
that each full-sample value reproduces the saved one.

### ttbar scorecard: optional MAE columns

The paper scorecard uses unbinned W1 (`distribution_metric: "w1"`), which compares marginal shapes to MC.
Event-wise MAE is kept as an option: it measures per-event accuracy and has an irreducible floor from the
underconstrained neutrinos. To compute it, download the other arms' caches once (≈20 MB each, read-only):

```
bash prepare/fetch_ttbar_caches.sh ~/ttbar-mae-caches
/opt/miniconda3/envs/MyEve/bin/python prepare/export_ttbar_mae.py \
    --ml-pipeline /Users/yirenwu/Ztautau/ml_pipeline --evenet /Users/yirenwu/EveNet-private \
    --download ~/ttbar-mae-caches
python plot.py --only ttbar_ablation
```

Then set `distribution_metric: "mae"` (and a smaller `color_cap`, about 15). The export checks every arm's
predictions against the `candidates_sha256` recorded in the method comparison.

`prepare/export_ttbar_distributions.py` is the one-time export that produced
`data/ttbar/distributions/ttbar-distribution-events.npz` from the K1/DDIM20 caches (needs torch/vector/awkward).
