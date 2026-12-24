# Data sources

| file | sha256 (first 16) | source |
|---|---|---|
| `data/ztautau/history/training-history-all.csv` | `31f4df7332cc9ef3` | Preferenced Optimization for Underconstrained Physics/Paper/Unfolding training history/ztautau-full-validation-history-through-step17000-run-01/training-history-all.csv — 595,012-event full-validation forward fits, 35 steps 0–17000 |
| `data/ztautau/selection/selection.csv` | `8dee6e9981e492b9` | Four-dimensional angular FPD and median Cij uncertainty reduction, 34 positive validation checkpoints. [Selection protocol](ztautau/selection/README.md) |
| `data/ztautau/selection/locked-selection.json` | `67f0bec94eaa3a2c` | Minimum rank sum selects step 7,500 relative to pretrained epoch 287. [Selection protocol](ztautau/selection/README.md) |
| `data/ztautau/selection/moments.jsonl` | `621bd66206715154` | Matched validation moments and 15 marginal fit errors at 35 steps, including epoch 287. [Selection protocol](ztautau/selection/README.md) |
| `data/ztautau/final_improvement/endpoints.csv` | `2835a9873a630436` | Matched epoch 287 and step 7,500 on 625,055 held-out events. [Final evaluation](ztautau/final_improvement/README.md) |
| `data/ztautau/final_improvement/fit-details.csv` | `8cd196b600412dfc` | Thirty successful marginal Asimov fits. [Final evaluation](ztautau/final_improvement/README.md) |
| `data/ztautau/final_improvement/source-table.csv` | `699d3322f60ec35c` | Relative reductions and legacy sensitivity gain. [Final evaluation](ztautau/final_improvement/README.md) |
| `data/ztautau/final_improvement/provenance.json` | `eec3c63f9204c2c0` | Holdout checks, fit settings and file digests. [Final evaluation](ztautau/final_improvement/README.md) |
| `data/ztautau/offsets/histograms.npz` | `93c5caef40b29876` | EveNet-Align/Paper_Figures/Ztautau/distribution/angular_offsets/histograms.npz — epoch287 vs step17000 vs MC, 80 bins ±0.2 rad |
| `data/ztautau/offsets/source-table.csv` | `5666bbf9436614b2` | same folder, source-table.csv (unbinned W1) |
| `data/ztautau/offsets/w1-metrics.json` | `4295166627232120` | same folder, w1-metrics.json |

## Z → ττ polarization bias test

Frozen on 2026-12-08. [Study guide](ztautau/polarization-bias/README.md).

| File | SHA-256 (first 16) | Source |
| --- | --- | --- |
| `data/ztautau/polarization-bias/shapes.csv` | `c0208fef9e3ff190` | `EveNet-Align_paper/figure/bias-test/polarization-over-sm-run-01/direct-shapes/shapes.csv` |
| `data/ztautau/polarization-bias/ratios.csv` | `c9d5f613c07a3ada` | `EveNet-Align_paper/figure/bias-test/polarization-over-sm-run-01/ratios.csv` |
| `data/ztautau/polarization-bias/shape-tv.csv` | `f27b3b5b713bf3ed` | `EveNet-Align_paper/figure/bias-test/polarization-over-sm-run-01/direct-shapes/shape-tv.csv` |
| `data/ztautau/polarization-bias/shape-tv-summary.json` | `e423890fd6b8bf64` | `EveNet-Align_paper/figure/bias-test/polarization-over-sm-run-01/direct-shapes/shape-tv-summary.json` |
| `data/ztautau/polarization-bias/fit-results.csv` | `31dcf2e2edec316e` | `EveNet-Align_paper/figure/bias-test/fit-results.csv` |
| `data/ztautau/polarization-bias/overlap-bootstrap.json` | `36614eccf285041c` | `Preferenced Optimization for Underconstrained Physics/Ztautau polarization over SM bias test run 01/overlap-bootstrap-run-01/bootstrap_overlap_tv.py` (2026-12-10): 2,000 paired event-bootstrap replicates of the TV and shift-error metric for the overlap selection (same events for every curve); point histograms asserted equal to shapes.csv overlap rows. Paper figure: ztautau_polarization_shapes (overlap). |

## Z → ττ pull and linearity tests

[Definitions and limits](ztautau/validation/README.md). Written by `prepare/export_tau_validation.py`.

| File | SHA-256 (first 16) | Source |
| --- | --- | --- |
| `data/ztautau/validation/pulls.csv` | `2cebe4ba22bbe387` | Pull mean, width and coverage, 5,000 nominal pseudo-experiments. |
| `data/ztautau/validation/pull-histograms.csv` | `9d50bf0025c90da1` | Binned pulls before and after calibration. |
| `data/ztautau/validation/linearity-points.csv` | `960409e456bf95bf` | Fitted against true shift, calibration and test points. |
| `data/ztautau/validation/calibration.csv` | `346b39ed8d7dc37a` | Offset and slope from fits without statistical fluctuations. |
| `data/ztautau/validation/precision.csv` | `026252fe69e531d4` | Spread of the estimates and its reduction with DGPO. |
| `data/ztautau/validation/provenance.json` | `36b7b846390d92d2` | Checkpoints, sample sizes, seed and digests. |

## Synthetic toy (toy v9)

Frozen on 2026-12-10. Protocol: `Ztautau/ml_pipeline/experiments/dgpo_toy/UNDERCONSTRAINED_PROTOCOL.md` (Toy v9 sections). Run: `Ztautau/ml_pipeline/artifacts/dgpo_toy/mirror_s3_v9_data16384_kin_plr5e-4_clr5e-5_s15000`, one seed, policy step 15,000.

| File | SHA-256 (first 16) | Source |
| --- | --- | --- |
| `data/toy/v9/conditional-width.npz` | `9fce29029345b0b4` | `experiments/dgpo_toy/v9_paper_figures.py sample` (2026-12-10): 200,000 events, seed 98001, aligned width-normalized histograms per model and per side, 80 bins on [−4, 4] |
| `data/toy/v9/conditional-events.npz` | `55b92a1d84027339` | `prepare/export_toy_v9_events.py` (2026-12-13, ml_pipeline + MyEve env): the same 200,000 events and seed 98001 as conditional-width.npz, one sample per event per model at policy step 15,000, saved per event (offset from the nearer solution in w, side, d/w); asserted to give conditional-width.npz exactly on its 80 bins. Paper figure: toy_normalized_conditional (now drawn from this file, pixel-identical to Overleaf). |
| `data/toy/v9/poi-toys-summary.json` | `91dae2da0dfd0618` | run folder `v5_poi_toys_step15000_summary.json` (`mirror_v5_poi_toys.py --toy v9`): per-bin relative unfolded uncertainty and Asimov sigma(xi), mean of 5 replicas |
| `data/toy/v9/eval-step15000.json` | `3e636192b9345fcf` | run folder `v5_eval_step15000.json` (`mirror_v5_eval.py --toy v9`, 400k panel): lambda, kappa, sigma(xi) for the text and table |
| `data/toy/v9/w1-cos-omega.json` | `dcc2aba1be3950fe` | `Preferenced Optimization for Underconstrained Physics/Underconstrained mirror toy v9 run 01 15k/w1-cos-omega-run-01/` (w1_cos_omega.py): W1 of the cos(omega) distribution to the exact posterior, 400k panel seed 95001; perfect = two-sample floor. Paper: Table (tab:toy) W1 column and toy text. |
| `data/toy/v9/preference-metrics.csv` | `703a7799db94ab29` | Rounded toy table values used to cross-check the original outputs for Figure 2. Pretrained is the zero-change baseline. The exact posterior has no empirical model distance. |
| `data/toy/v9/coverage/fresh-coverage-step15000-perfect.json` | `95bc4a04003e7b28` | run folder `v9_fresh_coverage_step15000_perfect.json` (`v9_fresh_coverage.py`, 2026-12-10; protocol 'Toy v9 coverage test with fresh events and response uncertainty'): exact posterior; per true xi (0.3, 0.5, 0.7) 500 fresh 50,000-event pseudo-experiments with xi_hat, sigma_stat, sigma_resp. Figure: toy_coverage |
| `data/toy/v9/coverage/fresh-coverage-step15000-S1.json` | `630550598fee8ace` | same, pretrained |
| `data/toy/v9/coverage/fresh-coverage-step15000-classifier_only.json` | `dac89a09375b8e28` | same, distribution-level (classifier only) |
| `data/toy/v9/coverage/fresh-coverage-step15000-oracle_only.json` | `6381668addea7c41` | same, event-level (truth only) |
| `data/toy/v9/coverage/fresh-coverage-step15000-oracle30.json` | `7f80231a153db551` | same, combined (a = 0.3) |

## Z->tautau polarized bias test

Frozen on 2026-12-10 (user: replaces the ttbar m_tt stress test in the paper).

| File | SHA-256 (first 16) | Source |
| --- | --- | --- |
| `data/ztautau/polarized-bias/ratios.csv` | `50a03da8942dbbe8` | `Preferenced Optimization for Underconstrained Physics/Ztautau polarization over SM bias test run 01/ratios.csv`: signed cos(theta_k) shape ratios polarized / nominal, 10 bins, MC truth, pretrain epoch 287, combined DGPO step 17000, truth-only step 3000 |
| `data/ztautau/polarized-bias/fit-summary.json` | `c9d5f613c07a3ada` | `.../Ztautau polarized fit epoch287 vs step17000 run 01/response-truth-reference-run-01/fit-summary.json`: forward-folding fit of the plus / minus / half samples with each model's nominal response; entries [fit, err down, fiducial MC truth moment, err up, sigma] |
| `data/ztautau/polarized-bias/truth-reference-preselected.json` | `1d81b3b1d4efb385` | `.../Ztautau polarized fit epoch287 vs step17000 run 01/truth-reference-preselected-run-01/` (compute_preselected_truth_reference.py, MyEve env): fiducial MC B_Ak, B_Bk, C_kk moments on the preselected events only and on the overlap events, [value, MC SE]. The fit target stays the all-event fiducial reference in fit-summary.json (the nominal response includes preselection efficiency; see "Ztautau four sample nominal response closure run 01") |
| `data/toy/v9/eval-pidm-100-dgpo.json` | `99fe3d0b1895cfd5` | `Preferenced Optimization for Underconstrained Physics/Paper/toy/mirror-v9-run-05-pidm-100/v5_eval_pidm_dgpo.json` (2026-12-10): toy v9 run 05, 400k panel, pretrained, PIDM and DGPO combined (oracle30) after 25/50/75/100 updates. Paper: Table (tab:toy), 100-update rows. |
| `data/toy/v9/eval-pidm-100-clf.json` | `45ab14329e655664` | same run, `v5_eval_pidm_clf.json`: PIDM + classifier after 25/50/75/100 updates. |
| `data/toy/v9/eval-pidm-100-clf-only.json` | `571842548173bc74` | same run (run 05b, 2026-12-10), `v5_eval_pidm_clf_only.json`: PIDM classifier only (data loss + classifier BCE, no physics term; the ttbar velocity + classifier control) after 25/50/75/100 updates. Not yet in the paper table. |

## TTbar DGPO retrospective 30/70 selection

The exporter `prepare/export_ttbar_reward_split.py` uses the same K1/DDIM20 prediction hashes as the FPD history. The locked JSON records the split digest, policy identities, grids and checkpoints. Each subset has its own SVD response.

The 168 positive DGPO checkpoints span hybrid steps 100–8,400, oracle-only steps 100–4,600 and
classifier-only steps 100–3,800 in increments of 100. Each method minimizes the mean of its
ascending FPD rank before cuts and descending four-observable uncertainty reduction rank after
cuts. Selection uses 16,903 events before cuts and 11,596 after cuts. Equal component values
receive their average rank and ties in the mean go to the earliest checkpoint. Step zero is the
reference. The three selected steps are 4,800, 2,900 and 1,300, respectively. W₁ is diagnostic.
This retrospective rule was developed after earlier analyses of this sample.

| File | SHA256 prefix |
| --- | --- |
| `data/ttbar/ablation/reward-split-30-70/evaluation-bins.csv` | `b41e2ed271cc6274` |
| `data/ttbar/ablation/reward-split-30-70/evaluation-distances.csv` | `a5a1223b16287027` |
| `data/ttbar/ablation/reward-split-30-70/locked-selection.json` | `e07c527da9a376b4` |
| `data/ttbar/ablation/reward-split-30-70/selection-bins.csv` | `e4b24e662ce0e84a` |
| `data/ttbar/ablation/reward-split-30-70/selection.csv` | `3569711de1df4bc6` |

## TTbar PIDM retrospective 30/70 selection

The 50 K1/DDIM20 candidate draws come from `prepare/fetch_ttbar_split.py` with `--arms b1 velocity c2`.
Each method was processed independently with `prepare/export_ttbar_method_split.py` and combined by
`prepare/merge_ttbar_split.py`. The lock records prediction hashes, policy identities, clocks and the
same split digest as the DGPO comparison. All PIDM arms share one epoch-115 draw with 2,048-event chunks.
The column `dgpo_sigma` gives the candidate uncertainty for each PIDM arm. The field `step` counts
completed epochs for b1 and policy updates for velocity and c2. The response is rebuilt on each subset.
The same within-method ranking uses the 37 saved epochs for b1 and the saved 10-update grid
for velocity and c2. The 70% evaluation includes epoch 21 for b1, step 50 for velocity and step 20
for c2. The c2 candidates at steps 20, 30, 60 and 70 tie for first place.

| Frozen input | SHA256 prefix |
| --- | --- |
| `data/ttbar/ablation/pidm-split-30-70/evaluation-bins.csv` | `1c238b7642445001` |
| `data/ttbar/ablation/pidm-split-30-70/evaluation-distances.csv` | `2e087f8dbaa1ee06` |
| `data/ttbar/ablation/pidm-split-30-70/locked-selection.json` | `c407e38410c20a01` |
| `data/ttbar/ablation/pidm-split-30-70/selection-bins.csv` | `83b983ccc342794b` |
| `data/ttbar/ablation/pidm-split-30-70/selection.csv` | `b0484818ad1538d7` |

## TTbar scratch selection by diffusion loss on 30% of MG5

`scripts/select_ttbar_scratch_val30.py` in EveNet-private scored the five retained checkpoints
using the same 16,903 selection IDs as DGPO and PIDM. The original retention procedure used
full-validation loss. The new decision used the minimum of `val_loss_30` with matched noise
and no TT2L cuts. The lock identifies epoch 296, step 63,855 and its K1/DDIM20 prediction.
`prepare/export_ttbar_scratch_loss.py` rebuilt the response on the evaluation subset and
checked the epoch-115 reference against the frozen DGPO evaluation. In these tables
`step` is the scratch epoch and `dgpo_sigma` is its unfolding uncertainty.

| Frozen input | SHA256 prefix |
| --- | --- |
| `data/ttbar/ablation/scratch-val30-loss/evaluation-bins.csv` | `4c6360711c1a3e2d` |
| `data/ttbar/ablation/scratch-val30-loss/evaluation-distances.csv` | `52c135f8b97a764a` |
| `data/ttbar/ablation/scratch-val30-loss/locked-selection.json` | `4d0d7f9a036f972e` |
| `data/ttbar/ablation/scratch-val30-loss/selection-loss.csv` | `981ef9a7aad725df` |


## TTbar derived figures and tables

All active TTbar results use the same retrospective split. The shared epoch-115 baseline
was originally selected on full validation loss. The new selection and evaluation IDs are
disjoint. The selection subset contains the original classifier early-stopping partition.
The source locks above identify the runs, checkpoints, reference draws and split hash.
Training budgets and validation endpoints are documented in the [training notes](../README.md#training-endpoints-and-checkpoint-selection).
The DGPO run contracts and compute logs distinguish validation endpoints from training limits.
PIDM p4 inherits the full-validation loss monitor in `reasoning_module/train_TT2L_top_mass_pidm.yaml`
through `train_TT2L_cartesian_p4_b1_single_gpu.yaml`. PIDM hybrid and classifier-only use
`train_TT2L_cartesian_p4_c2_dgpo_classifier_refit1.yaml` and `train_TT2L_velocity_classifier_only_refit1.yaml`.
The available validation caches determine the retrospective candidate sets.

* `prepare/export_ttbar_comparison.py` rebuilds the seven evaluation arms and both epoch-115
  draws. FPD uses 39,440 events. The other metrics use 26,789 after TT2L cuts.
* `prepare/export_ttbar_panels.py` rebuilds the selector histories on 16,903 events or
  11,596 after cuts. It builds distributions and joint-bin plots with hybrid step 4,800
  on the 70% evaluation subset. It checks all 80 epoch-115 and hybrid uncertainty pairs.
* `prepare/stress_split_ttbar.py` uses shared response and pseudo-data events, seed
  20261127 and the original 1,000 or 200 replicas. `prepare/bootstrap_ttbar_group.py`
  rebuilds both responses in each paired resample of the K3 and K6 selection data.
* `reference-identities.json` retains input hashes for cache validation. The archived
  scratch, b1 and c2 identities validate historical draws independently of the current choices. The current scratch selection is epoch 296.
* The published ν²-Flows Table V values are a separate external reference. Their PDF source
  and extraction details are in `data/ttbar/nu2flows_published/provenance.json`.

| Frozen input | SHA256 prefix |
| --- | --- |
| `data/ttbar/ablation/distribution-histograms.csv` | `3140d6bd724b6063` |
| `data/ttbar/ablation/fpd-full-validation.csv` | `202efdec70718c2b` |
| `data/ttbar/ablation/method-comparison-provenance.json` | `c8157e865098b736` |
| `data/ttbar/ablation/methods-comparison.csv` | `3c7ccdacf782ddb5` |
| `data/ttbar/ablation/reference-identities.json` | `85067322f09e8ae7` |
| `data/ttbar/ablation/unfolded-by-bin.csv` | `f90706ba64bce75d` |
| `data/ttbar/ablation/w1-marginals.csv` | `9dc577dc421a666d` |
| `data/ttbar/distributions/distribution-histograms.csv` | `6d4c2e90da6a936b` |
| `data/ttbar/distributions/provenance.json` | `ea625dc13196129b` |
| `data/ttbar/distributions/ttbar-distribution-events.npz` | `b3b791a7161a3300` |
| `data/ttbar/fpd_history/fpd-every100.csv` | `c98a1e0f1a208845` |
| `data/ttbar/fpd_history/provenance.json` | `a022926c0628ab3d` |
| `data/ttbar/group_size/bootstrap-k3-vs-k6-step6000.csv` | `4c95f08a72c2aac3` |
| `data/ttbar/group_size/per-bin.csv` | `1643cd81d63493be` |
| `data/ttbar/group_size/provenance.json` | `280f2090d4ffbb7e` |
| `data/ttbar/history/provenance.json` | `8cadf0832a53db07` |
| `data/ttbar/history/ttbar-history.csv` | `3a6ac793710d6703` |
| `data/ttbar/history/ttbar-per-bin-history.csv` | `82a1f1b7852bdf0e` |
| `data/ttbar/nu2flows_published/table-v-relative-uncertainty.csv` | `3286551fe8baf0cb` |
| `data/ttbar/reward_history_every100/distributions-w1.csv` | `495e3857ffb19fc2` |
| `data/ttbar/reward_history_every100/per-bin.csv` | `7f8318eda3902a7c` |
| `data/ttbar/reward_history_every100/provenance.json` | `1ced52483d014f16` |
| `data/ttbar/unfolding_bins/provenance.json` | `f25e4bb56b161a89` |
| `data/ttbar/unfolding_bins/source-table.csv` | `d7022ba9600a4a1f` |
| `data/ttbar/unfolding_stress/per-bin.csv` | `f49aa86d00db157f` |
| `data/ttbar/unfolding_stress/provenance.json` | `0d47526334d900d6` |
| `data/ttbar/unfolding_stress/summary.csv` | `6f6d65018f93bca3` |
| `data/ttbar/unfolding_tilts/per-bin.csv` | `40fbfa78cfa58038` |
| `data/ttbar/unfolding_tilts/provenance.json` | `5f5adc33f1b5255c` |
| `data/ttbar/unfolding_tilts/summary.csv` | `98638b2dc36d6547` |
| `data/ttbar/nu2flows_published/provenance.json` | `d8ecdb21afd8adfb` |

### Z → ττ reward comparison

[Angular offsets and calibrated precision](ztautau/ablation/README.md) share the 625,055 holdout events with the validation study. The extra checkpoint is oracle-only step 3000. See the [manifest](ztautau/ablation/provenance.json) for input hashes.

The three-model [ablation data](ztautau/ablation/) include offset histograms and per-coefficient validation tables exported from the paired oracle-only 3000 study. The export keeps the original fine-tuned and combined 7500 results. The [captions](ztautau/ablation/CAPTION.md) define the reported uncertainties. The [manifest](ztautau/ablation/provenance.json) records SHA-256 digests for all plotted inputs.
