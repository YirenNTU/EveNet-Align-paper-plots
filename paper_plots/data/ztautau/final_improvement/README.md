# Z → ττ final forward-folding comparison

DGPO step **7,500** achieves a median relative uncertainty reduction across nine Cij of **3.414%** against the matched epoch 287 baseline. Individual reductions span 2.230% (Crk) to 7.480% (Crn). The median relative reduction across six polarization uncertainties is 0.997%.

## Data and selection

The [ranking](../selection/README.md) used the original 595,012 validation events. Its 5.498% median reduction is a selection statistic. The retrospective rule was adopted after viewing a previous step 17,000 holdout result. No holdout score entered either rank.

The evaluation uses 625,055 events sampled without replacement from 3,750,329 remaining events after excluding 416,701 DGPO training events. This represents 15% of the filtered training partition, with seed 42. The manifest records zero event-key overlap with DGPO training, its monitor and historical validation. Both prediction manifests list the same 153 files. The epoch 287 result was reused from the previous holdout run. Only the baseline comes from that run.

## Interpretation and reproduction

Both arms use raw K1/DDIM20 predictions and the same signal-only Asimov procedure with 16 channels, 10 equal bins on [−1, 1], fixed templates and response, and an export fraction of 0.105. The 30 successful marginal fits use curvature errors after fallback. Each σ is the mean absolute up/down error. The quoted improvements are 100 × (1 − σ_DGPO / σ_pretrained). No response MC nuisance or interval on this ratio is included.

Legacy concurrence uses rounded processor output. Its uncertainty falls from 0.1406 to 0.13435 (4.445%), and its C/σ₋ increases by 4.620%. These are diagnostics only. Both reconstructed density matrices have negative minimum eigenvalues and joint covariance is unavailable. The change in sensitivity cannot establish entanglement significance.

Run `python plot.py --only tau_final --formats png pdf` from `paper_plots`. The plotter verifies the selection lock and table hashes, recomputes all ratios from `endpoints.csv` and checks `source-table.csv`. See `fit-details.csv` for the marginal errors and `provenance.json` for event identifiers (hashes only), run names and input digests. The validation trajectory is separate.
