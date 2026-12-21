# Z → ττ checkpoint selection

Step **7,500** wins the equal-weight rank sum on the original 595,012-event filtered validation sample. Its four-dimensional FPD ranks first (0.00084789) and its median reduction in spin-correlation uncertainty ranks fifth (5.498%). The rank sum is 6. Step 8,500 follows with 8.

## Selection rule

- Evaluate all 34 positive checkpoints every 500 policy updates through 17,000. Epoch 287 supplies the matched pretrained reference and is excluded from the ranks.
- Use raw K1/DDIM20 predictions on identical event IDs and MC targets. The four saved offsets are Δθ and Δφ for leg A, then Δθ and Δφ for leg B, in radians. Use the stored MC target and prediction coordinates directly. Standardize both distributions with the validation target means and sample standard deviations. Compute the empirical squared Gaussian Fréchet distance from the four means and full sample covariances. Lower ranks first.
- For each of the nine ordered Cij, compute 100 × (1 − σ_DGPO / σ_pretrained). Use the mean absolute upward and downward errors from the original signal-only Asimov fits with fixed responses. Rank the median of the nine reductions from highest to lowest. The six polarization coefficients and legacy concurrence do not enter selection.
- Sum both ranks, giving tied component scores their average rank. Choose the smallest sum, breaking ties by the earliest step. The shared ttbar helper computes the equivalent mean rank.

This is a retrospective decision. The previous step 17,000 result on the separate 625,055-event holdout was viewed before adopting the rule. Only the original validation data enter the scores. The 5.498% figure describes selection performance. Evaluate the selected step separately on the holdout against its own epoch 287 baseline. The original 35-point training history stays on the validation sample.

## Reproduction

From the paper_plots directory, run `python prepare/export_tau_joint_rank.py` to reconstruct the ranking and selection record. The script checks all 15 marginal uncertainties against the frozen history. The saved moments include the baseline, all candidates, source hashes, event identity hashes and matched target moments. No raw event files are needed to recompute the ranks. For provenance, `prepare/read_tau_validation_moments.py` reads the archived NERSC predictions and full-precision fit snapshots in step order and writes JSON lines to stdout.
