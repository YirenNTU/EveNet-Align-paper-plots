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

Run `python3 Figure4_ztautau.py --output output/figure4` to build [Figure 4](manuscript/figure4/README.md) with calibrated response, empirical coverage and precision, its group-mean alternative, and the [standalone pull appendix](manuscript/figure4/Figure4_pull_appendix.pdf). The `tau_validation` target below produces supplementary diagnostics.

## Where to change things

| To change | Edit |
|---|---|
| a method's color, display name, line style | `styles/style.py` |
| font sizes, line width, dpi | `BASE_STYLE` in `config.py` (`styles/theme.py` holds the class) |
| figure size, steps shown, observables, arms, y limits | that figure's entry in `config.py` |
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
| `ttbar_ablation` | `ttbar/Unfolded_Uncertainty/method_comparison_scorecard` | Seven selected methods evaluated on 70%, including scratch epoch 296 |
| `ttbar_method_split` | `ttbar/Unfolded_Uncertainty/methods_split_30_70` | Same seven rows and PIDM selection curves under the split filenames |
| `ttbar_reward_ablation` | `ttbar/Unfolded_Uncertainty/reward_ablation_split_30_70` | Three DGPO rewards on 70% and the corresponding selection curves on 30% |
| `ttbar_reward_ablation_full` | `ttbar/Unfolded_Uncertainty/reward_ablation_scorecard` | Original filename for the same three-row 70% scorecard |
| `ttbar_distributions` | `ttbar/distribution/pretrained_vs_dgpo_step4800` | Epoch 115 and hybrid step 4,800 on the evaluation subset with native TT2L bins |
| `ttbar_unfolding_bins` | `ttbar/Unfolded_Uncertainty/unfolding_bins_step4800` | Hybrid step 4,800 on 70% with a published external reference |
| `ttbar_unfolding_stress` | `ttbar/Unfolded_Uncertainty/mtt_stress_bias_step4800` | Hybrid step 4,800 on 70% with 1,000 replicas per mass-spectrum scenario |
| `ttbar_unfolding_tilts` | `ttbar/Unfolded_Uncertainty/mtt_tilt_stress_step4800` | Hybrid step 4,800 on 70% with five shape shifts and 200 replicas each |
| `ttbar_history` | `ttbar/Unfolded_Uncertainty/training_history_every100` | Hybrid unfolding on 30%, every 100 steps through 8,400. Stars mark 4,800 |
| `ttbar_reward_history` | `ttbar/Unfolded_Uncertainty/reward_ablation_history` | Selection-set W₁ and unfolded uncertainties for each DGPO reward |
| `ttbar_group_size` | `ttbar/Unfolded_Uncertainty/group_size_k3_vs_k6` | K3 and K6 training histories on 30% and a paired event bootstrap at 6,000 |
| `ttbar_fpd_history` | `ttbar/fpd_history` | FPD on 30% before TT2L cuts, marking the three selected DGPO checkpoints |
| `tau_offsets` | `Ztautau/distribution/angular_offsets_pretrained_vs_dgpo` | Δθ, Δφ offsets for both τ, pretrained vs DGPO step 17000 vs MC, with ratio panels |
| `tau_final` | `Ztautau/Spin_Correlation/final_improvement` | [Epoch 287 vs selected step 7,500](data/ztautau/final_improvement/README.md) on 625,055 held-out events. Cij, polarization and legacy concurrence diagnostics. |
| `tau_validation` | `Ztautau/Spin_Correlation/validation` | **paper Figs. `fig:ztautau_validation`, `fig:ztautau_linearity`**: [pull and linearity tests](data/ztautau/validation/README.md) of the 15 spin coefficients before and after calibration, epoch 287 vs step 7,500 on held-out events |
| `tau_ablation` | `Ztautau/Spin_Correlation/ablation` | [Three-model comparison](data/ztautau/ablation/README.md) of fine-tuned EveNet, oracle only (3,000) and combined reward (7,500). Includes W₁, angular offsets, local bias, pulls, coverage and raw/calibrated precision for all 15 spin coefficients. |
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

## TTbar DGPO checkpoint selection on 30% of validation

Run `python plot.py --only ttbar_reward_ablation --formats png pdf` for the retrospective split.
The selection curves and evaluation scorecard share one locked list of checkpoints.
The default and original scorecard filenames use the same locked results. The supervised epoch-115
reference was selected by diffusion loss on the full validation sample. Histories show the 30%
selection subset. Only the selected policies enter the evaluation tables and stress figures.

All 11,236 events from the classifier early-stopping partition enter selection. Sorting the other event IDs
by SHA256 of `ttbar-holdout-v1:42:<id>` fills the selection set to 16,903 events. This leaves 39,440
for evaluation. TT2L cuts retain 11,596 and 26,789, respectively. This split is retrospective because
earlier analyses used the full validation sample.

For each DGPO and PIDM run, rank positive checkpoints separately on two criteria.
Lower empirical FPD ranks first on the 16,903 selection events. Higher uncertainty reduction
ranks first on the 11,596 events after cuts. We average the two ranks with equal weight and
choose the lowest mean rank. Equal component values receive their average rank. The earliest
checkpoint breaks a tie in the mean. Step zero serves as the matched reference.

The uncertainty score averages the medians of the 16 per-bin reductions for leading-top pT,
pair pT, pair rapidity and absolute dilepton Δφ/π. We report second-top pT and W₁ separately.
In the selection tables, `score_pct` is this uncertainty score and `mean_rank` determines the choice.
The method was developed retrospectively after examining earlier results. We evaluated the six
locked choices on the remaining 70% without further selection.

| DGPO method | Policy updates, stride 100 | Choice | 30% mean rank | 30% uncertainty reduction | 70% uncertainty reduction |
| --- | --- | --- | ---: | ---: | ---: |
| Hybrid | 100–8,400 | 4,800 | 8.0 | +2.428% | +2.660% |
| Oracle only | 100–4,600 | 2,900 | 21.5 | +3.496% | +3.415% |
| Classifier only | 100–3,800 | 1,300 | 5.5 | +0.363% | +0.641% |

### Training endpoints and checkpoint selection

During training, we monitored distribution fidelity and unfolded statistical uncertainties.
We considered stopping a run when uncertainty reductions plateaued or distribution fidelity
deteriorated persistently. These were qualitative judgments without a fixed policy patience
for the joint metrics. The run-specific training limits and loss-based stopping settings
are listed below.

We applied the mean-rank rule retrospectively to the saved validation draws. The tables report
the last eligible validations and selected checkpoints. The runs had different training budgets
and different numbers of selection opportunities.

* DGPO validation ran every 50 policy updates. The retrospective search used every second
  validation. The hybrid run had a cap of 15,000 updates or 200 epochs, whichever came first.
  Its last cached validation was at 8,400. The oracle-only and classifier-only policies had
  open-ended schedules. Their last cached validations were at 4,600 and 3,800. The patience
  of 25 validation checks controlled classifier fitting within a refit. It did not stop the policy.
* The PIDM p4 configuration monitored `val/pidm_data_loss` on the original MG5 validation
  sample every epoch, with patience 20, minimum improvement 0 and a 500-epoch cap.
  It produced 37 completed validation draws. The earlier full-sample monitoring influenced
  the candidate set available to the retrospective analysis.
* The PIDM hybrid and classifier-only launch configurations disabled policy early stopping.
  Their last completed validation draws were at 70 and 60 updates, respectively.
  These counts describe available predictions. They do not establish convergence.

To regenerate the frozen tables in a fresh directory with MyEve and validation cache shards for every listed step including zero,
run `python prepare/export_ttbar_reward_split.py --output /tmp/ttbar-reward-split-reproduction`.
The exporter verifies the prediction hashes against the FPD history and checks the original hybrid split hash.
It writes the three choices before unfolding the evaluation set. The figure checks both ranks and reconstructs uncertainty scores from the 16-bin tables.

### TTbar scratch selection using 30% validation loss

The original supervised run used mg5_train for training and mg5_test for validation.
Full-sample validation loss determined which checkpoints survived. The new selection
uses only the same 16,903 MG5 event IDs as DGPO and PIDM, before TT2L cuts.
It minimizes the native neutrino diffusion velocity loss for epochs 222, 247, 271, 286
and 296, breaking ties at the earlier epoch. Each checkpoint sees the same source-row
order, batches of 1,024 and random draws seeded by 42 plus the zero-based batch index.
The final partial batch contributes in proportion to its event count.

From EveNet-private inside Podman with one GPU, run
`python scripts/select_ttbar_scratch_val30.py`. The five epochs run sequentially on the first
visible GPU. The script locks the minimum before generating
or reusing the selected DDIM20 cache. To prepare the tables locally with MyEve, use a
fresh output directory and the existing matched epoch-115 reference.

```bash
python prepare/fetch_ttbar_split.py --arms scratch_loss --dest ~/ttbar-caches/split-inputs
python prepare/export_ttbar_scratch_loss.py --inputs ~/ttbar-caches/split-inputs --output output/ttbar/scratch-val30-reproduction-01
```

The frozen tables live in `data/ttbar/ablation/scratch-val30-loss`. The plot checks the minimum against the locked
losses and records it under `selection_val_loss`. The 30% unfolding score is blank for scratch.
Only the 39,440 evaluation events enter FPD and the 26,789 passing TT2L cuts enter W₁ and SVD.

For PIDM, pass `--arms b1 velocity c2` to both `prepare/fetch_ttbar_split.py` and
`prepare/export_ttbar_method_split.py` using the same input directory.
The standalone `render_ttbar_method_split.py` renders the same seven locked rows.

### Frozen TTbar comparison on the 70% subset

Run `python plot.py --only ttbar_method_split --formats png pdf` from this directory.
The plot includes scratch, three DGPO methods and three PIDM methods. The previous full-validation
scorecard remains separate. Scratch selected epoch 296 with a 30% loss of 0.63752371, narrowly
below 0.63754931 at epoch 286. The 70% evaluation score was −11.658%, which indicates higher
unfolded uncertainty than the matched epoch-115 prediction. The scratch decision used only the loss.

| PIDM method | Selection grid | Choice | 30% mean rank | 30% uncertainty reduction | 70% uncertainty reduction |
| --- | --- | --- | ---: | ---: | ---: |
| p4 | Epochs 1–37 | Epoch 21 (1,806 updates) | 8.0 | +0.072% | −0.062% |
| Classifier | Steps 10–60 every 10 | Step 50 | 1.5 | −0.312% | −0.596% |
| Hybrid | Steps 10–70 every 10 | Step 20 | 2.5 | −0.345% | −0.978% |

The available PIDM draws use their original clocks. None falls on a positive multiple of 100 policy
updates. Hybrid steps 20, 30, 60 and 70 tie for first place. The earliest is 20.
Positive scores indicate lower unfolded uncertainty relative to the matched epoch-115 draw.
The score uses the same four observables as DGPO. Observations on the full sample during prior
development prevent a blind-test interpretation. The number of candidate checkpoints varies by method.

For independent exports using one method per folder, run
`python prepare/merge_ttbar_split.py b1-run-01 velocity-run-01 c2-run-01 --output pidm-split-30-70`
in a fresh workspace with the path to the script adjusted as needed. The merger verifies the common
reference, split and selection hashes and checks that the evaluation tables contain only the locked choices.

### Reproducing the TTbar panels

Run `python plot.py --only ttbar_ablation ttbar_reward_ablation --formats png pdf` for both
scorecards. All plots use the frozen data in this repository. The published ν²-Flows curve
is an external reference from a different evaluation sample.

To regenerate the tables, use MyEve with ROOT, both analysis checkouts and the matched
prediction caches. Supply the directory containing the PIDM manifests and scratch_loss.json.
Choose a new output directory for each reproduction.

```bash
python prepare/export_ttbar_comparison.py --inputs ~/ttbar-caches/split-inputs --output output/rebuild/ablation
python prepare/export_ttbar_panels.py --phase history --output output/rebuild
python prepare/export_ttbar_panels.py --phase group --output output/rebuild
python prepare/export_ttbar_panels.py --phase evaluation --output output/rebuild
python -m pytest -q prepare/test_ttbar_method_split.py prepare/test_ttbar_scratch_loss.py
```

The comparison exporter checks all nine draws against the frozen sources. In the original
`fpd-full-validation.csv` filename, “full” denotes all 39,440 evaluation events before cuts.
The two references are epoch 115 with 4,096-event chunks for DGPO and scratch, and 2,048
for PIDM. W₁ and unfolding use 26,789 evaluation events. The group-size comparison uses
the 11,596 selection events passing cuts, with 1,000 paired resamples at the common endpoint.
