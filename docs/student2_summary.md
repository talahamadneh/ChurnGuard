# Student 2 implementation summary

## Completed

- Added bounded group-aware tuning grids for all six existing classifier families.
- Generated real tuning trials, out-of-fold validation metrics and a frozen Random Forest artifact.
- Added threshold, cost, validation-prediction and input-validation modules.
- Added a Flask REST API and React dashboard.
- Added a protected holdout evaluation script that refuses execution.
- Added Python API/core tests while preserving Student 1 tests.

## Selected validation model

The tuned Random Forest is the current selected model based on validation F1, recall and cost. Its configuration is 100 estimators, no maximum depth, `max_features=0.7`, `min_samples_leaf=1`, and `class_weight="balanced"`. At default threshold 0.500, out-of-fold F1 is 0.8494 and recall is 0.8792. The cost-optimized validation threshold is 0.215, with 9 false negatives, 197 false positives and cost 5,740 NIS.

The holdout has been evaluated under explicit student authorization. At threshold 0.215 the 571-record holdout produced F1 0.769912, recall 0.966667 and cost 1,580 NIS. The 568-record non-overlap subset produced F1 0.769231 and cost 1,560 NIS. This does not claim instructor approval.

## Completed follow-up audit

- A nested group-aware Random Forest audit produced mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and PR-AUC 0.9161.
- The mean nested inner threshold was 0.213 and the mean outer-fold cost was 1,052 NIS.
- Robustness, numerical-noise, synthetic distribution-shift, error subgroup, permutation-importance, calibration, learning-curve and model-complexity tables and plots are available under `results/`.
- Sigmoid calibration did not improve Brier score: uncalibrated 0.0398 versus calibrated 0.0434. The production output remains an uncalibrated model risk score.
