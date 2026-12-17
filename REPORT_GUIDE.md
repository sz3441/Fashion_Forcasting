# Final report guide

1. Abstract: problem, sources, best validation-selected approach, and measured results (fill after running).
2. Introduction: fashion trend prediction, target population and motivation.
3. Data: original sources, normalization, tag vocabulary, missingness, collection matching, data audit and timeline. Include notebook outputs.
4. Methods: historical mean, persistence, ridge, original neural architectures, residual Transformer, optional contextual text and visual representations. Explain MAE objective and chronological gaps; see METHODS.md.
5. Experiments: original results from previous_results.csv are user-reported; separate the revised rolling protocol. Use results/final/metrics.csv and fold selection JSON files. Report validation and retrospective test results; do not use test results to select the model. Include curves and modal ablations if executed.
6. Platform: show selected forecast year and season, rankings, actual comparison where available, and download functionality. Use real screenshots after launching locally. Distinguish forecasts from retrospective projections.
7. Limitations: tag quality, source coverage and licensing, missing editorials, approximated numeric availability, panel selection, previously reviewed test years, no consumer demand labels, and no unsupported claims about future dates.
8. Conclusion: report whether deep learning added value, not whether it was expected to add value. Cite both datasets and pretrained encoders actually used.
