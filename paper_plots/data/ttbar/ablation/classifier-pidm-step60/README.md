# Classifier PIDM at policy step 60

The trained arm is `ttbar-velocity-classifier-only-bce0p01-refit1-run-01`.
It uses Min-SNR velocity supervision and PIDM-weighted classifier BCE with
coefficient 0.01. The direct Cartesian p4 coefficient is 0. The reference is
the step-zero validation draw of this same run, initialized from epoch 115.

## Verified source

NERSC completed all 28 validation pieces at step 60. The exact source is
`/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar/ttbar-velocity-classifier-only-bce0p01-refit1-run-01/validation/step-000060`.
The saved validation and epoch 115 reference use K1/DDIM20, seed 42, and
2,048-event source chunks. Both use the same 56,343 event IDs, truth arrays,
and TT2L cut masks. The step-zero FPD, W1, histograms, and all 80 SVD reference
uncertainties reproduce the previously published source tables.

## Plot sources

- `metrics.csv` contains 6D Cartesian FPD, four marginal Wasserstein-1
  distances, their scaled mean, and the five median joint SVD uncertainty
  reductions. FPD uses the 56,343 valid MG5 events and the fixed MC
  standardization. The FPD uncertainty is one standard error of the JetNet
  extrapolation intercept. Wasserstein-1 and SVD use the 38,385 selected TT2L
  events. Azimuthal W1 is circular and stored in radians. The reduction is
  100 × (1 − step-60 distance / epoch-115 distance).
- `distribution-histograms.csv` contains epoch-115 and step-60 counts and
  densities for neutrino pT, eta, phi, and reconstructed single-top mass, with
  both legs pooled. Neutrino references are MC truth. The top-mass reference
  uses the same reconstructed b jets and leptons with MC truth neutrinos.
  Densities normalize within the displayed range. The first and last rows
  per observable retain underflow and overflow counts.
- `joint-svd-by-bin.csv` holds the 16 bin-matched uncertainties for each joint
  observable. The first key is the zero-based mtt bin. The second key is the
  zero-based observable bin. Positive reductions indicate smaller unfolded
  uncertainty. Use the median of the 16 stored per-bin reductions for the
  reported comparison. The saved values use native 4×4 RooUnfoldSvd, kreg 7,
  Hunfold(2), and absolute wrapped dilepton angle divided by pi.
- `step-000000-native-unfolding.csv` and `step-000060-native-unfolding.csv`
  preserve the native spectra and uncertainties. `provenance.json` contains
  the checked cache paths, hashes, sampler settings and exact joint bin edges.
