# Final model selection and holdout report

The tuning runner selected the tuned Random Forest on validation evidence. It achieved F1 0.8494, recall 0.8792, ROC-AUC 0.9824 and PR-AUC 0.9095 under out-of-fold group-aware prediction. The SVM was close in cost but lower in F1. The selected threshold 0.215 minimizes validation business cost among the evaluated threshold candidates.

The score is an uncalibrated model score, not a guaranteed probability. The complete pipeline is saved at `artifacts/churn_pipeline.joblib` and metadata is in `artifacts/model_metadata.json`.

The selected model remains frozen. Student-authorized holdout evaluation is complete, but no instructor approval is claimed. The holdout PR-AUC uses scikit-learn Average Precision (`average_precision_score`), not trapezoidal curve area.

At the frozen 0.215 threshold, full holdout cost was 1,580 NIS versus 2,060 NIS at threshold 0.500, a reduction of 480 NIS (23.30%). The 0.215 threshold was not changed after observing holdout results.

## Nested validation finding

A nested five-fold group-aware audit estimated mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and PR-AUC 0.9161. Mean nested threshold 0.213 selected cost-sensitive decisions with mean outer-fold cost 1,052 NIS.

The nested result is lower and more defensible than direct out-of-fold threshold reporting. It demonstrates that tuning and threshold selection should not be presented as an unbiased holdout result.
