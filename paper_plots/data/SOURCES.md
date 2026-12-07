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
| `data/ttbar/ablation/jetnet-fpd-provenance.json` | `d40d389c937d9059` | same folder, provenance.json |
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
