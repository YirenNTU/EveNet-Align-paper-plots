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

## Figures

| key | output folder | shows |
|---|---|---|
| `ttbar_history` | `ttbar/Unfolded_Uncertainty/training_history_every500` | median per-bin unfolded-uncertainty reduction vs policy step, DGPO 30/70 hybrid, every 500 steps + latest (8150); one PNG per observable |
| `ttbar_distributions` | `ttbar/distribution/pretrained_vs_dgpo_step7300` | neutrino pT, η, φ and top mass, pretrained vs DGPO 30/70 hybrid step 7300, native nu2flow bins |
| `ttbar_ablation` | `ttbar/Unfolded_Uncertainty/method_comparison_scorecard` | six methods × (full-sample FPD, per-observable W1, five unfolded uncertainties), % vs matched pretrained; both PIDM classifier arms at step 60 |
| `ttbar_reward_history` | `ttbar/Unfolded_Uncertainty/reward_ablation_history` | DGPO hybrid vs classifier-only vs truth-only, every 500 policy updates to 3500: median unfolded-uncertainty reduction (top) and marginal W1 improvement to MC (bottom) |
| `ttbar_group_size` | `ttbar/Unfolded_Uncertainty/group_size_k3_vs_k6` | median unfolded-uncertainty reduction vs policy updates, DGPO hybrid with group size K = 3 vs K = 6, every 500 updates to 6000, shared step-0 draw |
| `ttbar_unfolding_stress` | `ttbar/Unfolded_Uncertainty/mtt_stress_bias_step7300` | per-bin unfolding bias, DGPO step 7300 vs pretrained, and median uncertainty reduction, under unstressed and m_tt-stressed sampling pseudo-data |
| `ttbar_unfolding_tilts` | `ttbar/Unfolded_Uncertainty/mtt_tilt_stress_step7300` | median unfolded-uncertainty reduction, DGPO step 7300 vs pretrained, for unstressed and five m_tt-tilted pseudo-data |
| `tau_offsets` | `Ztautau/distribution/angular_offsets_pretrained_vs_dgpo` | Δθ, Δφ offsets for both τ, pretrained vs DGPO step 17000 vs MC, with ratio panels |
| `tau_history` | `Ztautau/Spin_Correlation/training_history_every500` | uncertainty reduction of B (6), C_ij (9) and legacy concurrence every 500 steps to 17000; grids + one PNG per coefficient in `single/` |

Every module re-derives what it plots from the saved inputs and asserts agreement with the saved summaries
(per-bin → median, sigma → reduction, histogram counts), so a wrong input fails loudly instead of plotting.

## Data

`data/SOURCES.md` lists where every file came from and its sha256. To add results (a later checkpoint, a new arm),
copy the new table into `data/`, update `SOURCES.md`, rerun `plot.py`.

### ttbar scorecard: full-sample FPD with intervals

The FPD column uses the full-sample FPD in `data/ttbar/ablation/fpd-full-validation.csv` (`"fpd": "full"`);
`"fpd": "jetnet"` switches to the JetNet-extrapolated values. To add 95% paired event-bootstrap intervals and the
MC half-split floor, download the arm caches once and run:

```
bash prepare/fetch_ttbar_caches.sh ~/ttbar-caches
python prepare/compute_fpd.py --bundle /Users/yirenwu/Ztautau/ml_pipeline/artifacts/ttbar_full_validation_frechet/run-01/matched-mg5-k1.npz \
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
