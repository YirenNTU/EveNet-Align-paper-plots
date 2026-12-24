# Angular fidelity and calibrated spin precision

Run `python plot.py --only tau_ablation --formats png pdf` from paper_plots. The two checkpoints use different training lengths. The comparison describes their performance on the same 625,055 held-out events. It cannot isolate the causal effect of the classifier.

- `offsets.csv` uses unbinned full-range W1 in mrad for four angular offsets. Both predictions and MC targets were matched by four event identifiers. The phi seam is at −π/2. Errors on reductions use 20 paired bootstrap draws of events. Positive values indicate better agreement. The prediction manifest digests and seed are in `provenance.json`.
- `precision.csv` uses the same [validation study](../validation/README.md) and event draws for fine-tuned EveNet epoch 287, combined step 7500 and oracle-only step 3000. The plotted values are means of individual percentage reductions in the spread of the calibrated estimates. Errors combine a paired bootstrap over nominal toys and a finite-source MC jackknife over the calibration slopes. Responses and templates are fixed. Counts in `positive_95` use pointwise intervals.
