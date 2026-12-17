# Student 2 implementation summary

> This file summarizes project scope and saved results; it is not evidence that a student personally implemented or independently verified the listed work. See the [AI disclosure](ai_assistance.md) and complete the [contribution statement](contribution_statement_template.md) from personal records.

## Completed

- Added bounded group-aware tuning grids for all six existing classifier families.
- Generated real tuning trials, out-of-fold validation metrics and a frozen Random Forest artifact.
- Added threshold, cost, validation-prediction and input-validation modules.
- Added a Flask REST API and React dashboard.
- Added a protected holdout evaluation script that requires explicit authorization and refuses unauthorized execution; the authorized final evaluation has since been completed.
- Added Python API/core tests while preserving Student 1 tests.

## Selected validation model

The tuned Random Forest remains the selected model because it had the highest development F1 in the F1-first comparison. Its configuration is 100 estimators, unrestricted depth, `max_features=0.7`, `min_samples_leaf=1`, and `class_weight="balanced"`. The estimator `predict()` pooled OOF result at the 0.500 reference rule has F1 0.8494 and recall 0.8792; some alternatives had higher recall. The threshold table uses `score >= threshold`; five OOF scores equal 0.500 (four retained and one churned), so at 0.500 it instead reports 72 FP, 42 FN and cost 9,840 NIS. The selected explicit threshold 0.215 reports 197 FP, 9 FN and cost 5,740 NIS. The threshold-optimized metrics are exploratory pooled OOF results, not an independent estimate.

The holdout has been evaluated under explicit student authorization. At threshold 0.215 the 571-record holdout produced F1 0.769912, recall 0.966667 and cost 1,580 NIS. The 568-record non-overlap subset produced F1 0.769231 and cost 1,560 NIS. This does not claim instructor approval.

## Completed follow-up audit

- A nested group-aware Random Forest audit produced mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and Average Precision 0.9161.
- The mean nested inner threshold was 0.213 and the mean outer-fold cost was 1,052 NIS.
- Robustness, numerical-noise, synthetic distribution-shift, error subgroup, permutation-importance, calibration, learning-curve and model-complexity tables and plots are available under `results/`.
- Sigmoid calibration did not improve Brier score: uncalibrated 0.0398 versus calibrated 0.0434. The production output remains an uncalibrated model risk score.

The full 571-record holdout is the primary final evaluation. At the preselected 0.215 threshold, cost was 1,580 NIS versus 2,060 NIS at 0.500 (480 NIS / 23.30% lower). The 568-record non-overlap subset is supplementary. The evaluation was student-authorized; instructor approval is not claimed.
