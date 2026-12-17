# Final model selection and holdout report

The tuning runner selected the tuned Random Forest on development evidence: 100 estimators, unrestricted depth, `max_features=0.7`, `min_samples_leaf=1`, and `class_weight="balanced"`. The estimator `predict()` pooled OOF comparison at the 0.500 reference rule achieved F1 0.8494, recall 0.8792, ROC-AUC 0.9824 and Average Precision (AP) 0.9095. The SVM had lower cost at that reference rule but lower F1. The selected threshold 0.215 minimizes the hypothetical validation business cost among evaluated threshold candidates.

The threshold table uses the explicit rule `score >= threshold`, which differs from estimator `predict()` at exact ties. Five saved OOF scores equal 0.500 (four retained and one churned). Consequently, the estimator rule produces 68 FP, 43 FN and cost 9,960 NIS, while explicit `score >= 0.500` produces 72 FP, 42 FN and cost 9,840 NIS. At explicit `score >= 0.215`, the pooled OOF result is 197 FP, 9 FN and cost 5,740 NIS. These are pooled OOF development metrics; threshold selection uses the same OOF evidence and is not an unbiased estimate of the full selection procedure.

The score is an uncalibrated model score, not a guaranteed probability. The complete pipeline is saved at `artifacts/churn_pipeline.joblib` and metadata is in `artifacts/model_metadata.json`.

The selected model and threshold remain frozen. Student-authorized holdout evaluation is complete, but no instructor approval is claimed. Report `average_precision_score` as Average Precision, not trapezoidal area under the precision-recall curve.

At the frozen 0.215 threshold, the 571-record primary holdout achieved cost 1,580 NIS versus 2,060 NIS at threshold 0.500, a reduction of 480 NIS (23.30%). The 0.215 threshold was not changed after observing holdout results. The 568-record non-overlap evaluation is supplementary sensitivity analysis only.

## Nested validation finding

A nested five-fold group-aware audit estimated mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and Average Precision 0.9161. Mean nested threshold 0.213 selected cost-sensitive decisions with mean outer-fold cost 1,052 NIS.

The nested result is lower and more defensible than direct out-of-fold threshold reporting. It demonstrates that tuning and threshold selection should not be presented as an unbiased holdout result.
