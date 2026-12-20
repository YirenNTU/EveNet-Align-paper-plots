# Data sources

Copied 2026-11-25. Paths are on yirenwu's Mac. sha256 of the copy in this repo.

| file | sha256 (first 16) | source |
|---|---|---|
| `data/ttbar/history/ttbar-per-bin-history.csv` | `b9b5202761897af5` | ml_pipeline/artifacts/ttbar_p4_refit500_aligned/unfolding-latest-run-21/history/ttbar-per-bin-history.csv — per-bin SVD sigmas, DGPO 30/70 hybrid (K6, refit500, epoch115), 76 steps 0–8150, matched epoch115 step-0 draw |
| `data/ttbar/history/ttbar-history.csv` | `d9100e50da39faff` | same folder, ttbar-history.csv — saved medians (used only to reconcile) |
| `data/ttbar/distributions/ttbar-distribution-events.npz` | `67638c085ef056c3` | prepare/export_ttbar_distributions.py on unfolding-step650-run-01 pretrain cache + ttbar_full_validation_frechet/run-01/matched-mg5-k1.npz (step7300); 38,385 selected events x 2 legs; float64 |
| `data/ttbar/distributions/provenance.json` | `36f753a9abf71796` | written by the export (input hashes) |
| `data/ttbar/ablation/methods-comparison.csv` | `001c7f6a31b44548` | EveNet-Align/Paper_Figures/ttbar/Unfolded_Uncertainty/ttbar-dgpo-pidm-method-comparison-step7300/methods-comparison.csv |
| `data/ttbar/ablation/unfolded-by-bin.csv` | `649376947f375dd4` | same folder, unfolded-by-bin.csv |
| `data/ttbar/ablation/w1-marginals.csv` | `be02ebae1d380fa4` | same folder, w1-marginals.csv |
| `data/ttbar/ablation/distribution-histograms.csv` | `e8cc229bfa64fd18` | same folder, distribution-histograms.csv (native-bin counts; reconciles the distribution figure) |
| `data/ttbar/ablation/method-comparison-provenance.json` | `e6bb1054d9063a42` | same folder, provenance.json (per-arm cache sources and candidates_sha256) |
| `data/ztautau/history/training-history-all.csv` | `31f4df7332cc9ef3` | Preferenced Optimization for Underconstrained Physics/Paper/Unfolding training history/ztautau-full-validation-history-through-step17000-run-01/training-history-all.csv — 595,012-event full-validation forward fits, 35 steps 0–17000 |
| `data/ztautau/offsets/histograms.npz` | `93c5caef40b29876` | EveNet-Align/Paper_Figures/Ztautau/distribution/angular_offsets/histograms.npz — epoch287 vs step17000 vs MC, 80 bins ±0.2 rad |
| `data/ztautau/offsets/source-table.csv` | `5666bbf9436614b2` | same folder, source-table.csv (unbinned W1) |
| `data/ztautau/offsets/w1-metrics.json` | `4295166627232120` | same folder, w1-metrics.json |
| `data/ttbar/ablation/jetnet-fpd.csv` | `b93a3703d906875e` | EveNet-Align/Paper_Figures/ttbar/Unfolded_Uncertainty/ttbar-jetnet-fpd-step7300/ttbar-fpd.csv — JetNet-extrapolated FPD for every comparison arm (scorecard FPD column) |
| `data/ttbar/fpd_history/fpd-every500.csv` | `4da517540cb18d2d` | `prepare/export_ttbar_fpd_history.py` (2026-12-18): FPD (paper definition, prepare/compute_fpd.py) of the three DGPO runs every 500 updates (hybrid 0-8,000, classifier only 0-3,500, truth only 0-4,500) plus each reported checkpoint (7,300 / 3,000 / 3,750). Validation caches (ids, truth, candidates) from /pscratch/.../paper/ttbar/<run>/validation; all runs share the step-0 draw of matched-mg5-k1.npz; the reported checkpoints reproduce the paper table (45.7 / 86.2 / -610.5%). No bootstrap (optional --bootstrap N) |
| `data/ttbar/fpd_history/provenance.json` | `9f1b688ad78ca11b` | same script: run folders, definition, pretrained FPD, MC half-split floor |
| `data/ttbar/nu2flows_published/table-v-relative-uncertainty.csv` | `3286551fe8baf0cb` | `prepare/export_nu2flows_published.py` (2026-12-18): published nu2-Flows Table V (arXiv:2307.02405v3, App. A), unfolded uncertainty per bin relative to nu-Truth for nu-Weighting, Ellipse, nu2-Flows and nu2-Flows (Pythia8); 4 observables x 16 (m_tt, X) bins, SVD kreg 7, bin edges from Table IV. Parsed from the PDF; EveNet-private/downstreams/nu2flow/distributions.py::PAPER_RESULTS has two Delta-phi rows shifted by one bin and is not used |
| `data/ttbar/nu2flows_published/provenance.json` | `d8ecdb21afd8adfb` | same script: source, PDF hash, bin edges, method names, the two rows where the EveNet-private copy differs |
| `data/ttbar/ablation/jetnet-fpd-provenance.json` | `d40d389c937d9059` | same folder, provenance.json |
| `data/ttbar/ablation/scratch-epoch271/metrics.csv` | `29d7529c0c543afb` | `prepare/export_ttbar_scratch.py` on supervised scratch run 01, best validation epoch 271. Full and JetNet FPD use all 56,343 MG5 events. W1, MAE and median SVD reductions use 38,385 selected events. |
| `data/ttbar/ablation/scratch-epoch271/joint-svd-by-bin.csv` | `961ce513024cd4b4` | Same export, 5 observables × 16 matched bins using the native dgpo0 reference. |
| `data/ttbar/ablation/scratch-epoch271/provenance.json` | `c2b8d521e7c2c8f2` | Scratch checkpoint, cache source, prediction hashes, K1 DDIM20, 4,096-event chunks and estimator settings. |
| `data/ttbar/ablation/classifier-pidm-step60/metrics.csv` | `fa230aa2037c20be` | EveNet-Align/Paper_Figures/ttbar/Unfolded_Uncertainty/ttbar-classifier-pidm-step60/metrics.csv — velocity + classifier PIDM (no p4) at step 60: JetNet FPD, W1, SVD medians |
| `data/ttbar/ablation/classifier-pidm-step60/joint-svd-by-bin.csv` | `9cc8757edb287460` | same folder, joint-svd-by-bin.csv (epoch115 sigmas identical to pidm0) |
| `data/ttbar/ablation/classifier-pidm-step60/distribution-histograms.csv` | `db861c4b286142b4` | same folder, distribution-histograms.csv |
| `data/ttbar/ablation/classifier-pidm-step60/provenance.json` | `4f139a031c9a9d4c` | same folder, provenance.json |
| `data/ttbar/ablation/classifier-pidm-step60/README.md` | `d8688444437a115d` | same folder, README.md |
| `data/ttbar/ablation/fpd-full-validation.csv` | `4f861d7585ddb61a` | added by Yi-Ren 2026-11-25: full-sample FPD (fd_full definition) for every native arm incl. velocity60 (step 60); scorecard FPD column |

| `data/ttbar/unfolding_stress/per-bin.csv` | `521ed98d19b9278e` | Preferenced Optimization for Underconstrained Physics/Paper/ttbar/step7300-unfolding-mtt-stress-sampling-run-01/per-bin.csv — ml_pipeline/scripts/stress_ttbar_unfolding_bias.py, m_tt sampling-frequency stress, 1,000 replicas, epoch115 vs step7300 vs MC neutrino |
| `data/ttbar/unfolding_stress/summary.csv` | `951792934581183d` | same folder, summary.csv (medians; used to reconcile) |
| `data/ttbar/unfolding_stress/provenance.json` | `ab862919708b92da` | same folder, provenance.json |

| `data/ttbar/unfolding_tilts/per-bin.csv` | `bacd3622e86f5f94` | Preferenced Optimization for Underconstrained Physics/Paper/ttbar/step7300-unfolding-mtt-tilt-stress-run-02/per-bin.csv — ml_pipeline/scripts/stress_ttbar_unfolding_bias.py, five m_tt tilts + unstressed, Asimov + 200 replicas, epoch115 vs step7300 vs MC neutrino |
| `data/ttbar/unfolding_tilts/summary.csv` | `6ea1dba50834dc81` | same folder, summary.csv (reconciled by the figure) |
| `data/ttbar/unfolding_tilts/provenance.json` | `b1b0c533e95a9336` | same folder, provenance.json |

`data/ttbar/ablation/event-mae.csv` (not yet present) is written by `prepare/export_ttbar_mae.py`.
| `data/ttbar/reward_history_every500/distributions-w1.csv` | `e168daf5bba5c80c` | prepare/export_ttbar_reward_w1.py (2026-11-28) on the three runs' own NERSC validation caches (ids, truth, physics_keep, candidates), steps 0–3500 every 500; unbinned W1 (circular for φ), 38,385 TT2L events, legs pooled |
| `data/ttbar/reward_history_every500/uncertainty.csv` | `adb2bd5e682d3e51` | same export — median of 16 per-bin SVD reductions vs own step 0; per-step spectra in `<arm>-<step>-unfolding.csv` |
| `data/ttbar/reward_history_every500/provenance.json` | `6a1f9ee953023ba9` | same export — policy and candidate hashes; steps 500/1500/2500 reproduce `reward_history/` TV and unfolding (45 checks) |
| `data/ttbar/group_size/per-bin.csv` | `2d5a50c23d30d740` | prepare/export_ttbar_group_size.py (2026-11-28) on the K3 run (paper-ttbar-group-size-k3-batch2048-p6-...-run-01) and K6 nominal run validation caches, steps 0–6000 every 500; per-bin SVD sigmas vs shared step 0 |
| `data/ttbar/group_size/provenance.json` | `537ee5e4167f5e0c` | same export — policy/candidate hashes, policy-update timing (EveNet-private/artifacts/ttbar_k3_p6_unfolding/step-006000), reproduces that study's matched-trend.csv medians and archived spectra |
| `data/ttbar/group_size/bootstrap-k3-vs-k6-step6000.csv` | `39df31eb10dfea28` | EveNet-private/artifacts/ttbar_k3_p6_unfolding/step-006000/summary.csv, K3-vs-K6 rows — paired event bootstrap (1,000 replicates) of the per-bin K3/K6 sigma ratio at step 6000 |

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
