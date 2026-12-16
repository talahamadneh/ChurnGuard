# ChurnGuard Technical Report

## Abstract

ChurnGuard is a customer churn decision-support prototype developed with a fixed group-based split, fold-local preprocessing and training-only model/threshold selection. The final frozen model was subsequently evaluated once on the fixed holdout, with a supplementary sensitivity analysis for three overlapping feature profiles.

## 1. Problem Definition and Engineering Objective

ChurnGuard predicts month-12 churn from the first nine months of customer activity. Class 0 means retained and class 1 means churned. The intended users are telecommunications retention managers and customer-service staff. The decision is to prioritize review and outreach for customers with elevated churn risk.

The false-positive cost is a hypothetical 20 NIS for unnecessary intervention. The false-negative cost is a hypothetical 200 NIS for missed churn. These values are academic assumptions and are not financial data supplied by a telecom operator.

## 2. Dataset Understanding and Exploratory Analysis

The original data contained 3,150 rows and 13 input fields. Deduplication produced 2,850 cleaned rows. The fixed partition contains 2,279 training rows and 571 holdout rows. The approved predictive set contains ten fields:

`call_failure`, `subscription_length`, `seconds_of_use`, `frequency_of_use`, `frequency_of_sms`, `distinct_called_numbers`, `charge_amount`, `age_group`, `complains`, `tariff_plan`.

The training distribution is 1,923 retained and 356 churned. Missingness, outliers, duplicate records and conflicting labels were investigated. Status and customer value were excluded due to undefined timing and opaque derivation. Age was excluded because it is redundant with the approved age-group code. Group identity was not used as a feature.

## 3. Preprocessing and Leakage Prevention

The pipeline median-imputes numerical features, mode-imputes ordinal and binary fields, scales numerical fields only where appropriate, and encodes binary fields. Numeric, ordinal and binary transformations are fitted inside every training fold. Feature selection, if used, is also fold-contained. Identical ten-field profiles are kept together through `StratifiedGroupKFold`, seed 42 and the fixed profile groups.

The fixed holdout is untouched in development. It contains three identical reduced-feature profiles shared with training, affecting three rows on each side. This does not establish identical customer identity or label leakage and is a protocol decision rather than a reason to alter or read the holdout.

## 4. Model Implementation and KNN from Scratch

The evaluated families are majority baseline, KNN, Gaussian Naive Bayes, Decision Tree, Random Forest, Logistic Regression and SVM. The NumPy KNN implementation uses broadcast Euclidean distances, argsorted neighbors, class bincounting and uniform or distance-weighted voting. It reproduced 93.9008% pooled accuracy and 100% decision agreement on 2,279 rows with scikit-learn in the baseline configuration.

## 5. Controlled Experiments and Evaluation

### 5.1 Scaling

Raw versus scaled paired experiments showed strong benefit for distance-based models. KNN F1 increased from 0.3197 to 0.7924 and ROC-AUC from 0.7793 to 0.9579. RBF SVM F1 increased from 0.0000 to 0.5625 and ROC-AUC from 0.6773 to 0.9486.

### 5.2 Feature selection

All ten features versus a fold-local eight-feature ANOVA subset reduced KNN F1 from 0.7924 to 0.7296 and Logistic Regression F1 from 0.5815 to 0.5508. Selection was therefore not retained as the final ten-input policy.

### 5.3 Tuning and complexity

Six candidate families were tuned with bounded group-aware grids. Random Forest became the strongest development candidate. Complexity experiments showed that shallow trees and small neighbor counts can underfit, while unrestricted tree depth and very small K values require validation interpretation. Learning curves and fold means are stored for reproducibility.

### 5.4 Threshold and confusion matrix

The 0.500 direct out-of-fold Random Forest comparison yielded F1 0.8494 and recall 0.8792. It also yielded 68 FP and 43 FN. These are default-threshold model-selection metrics, not cost-sensitive final metrics. PR-AUC values in this report are scikit-learn `average_precision_score` (Average Precision), not trapezoidal integration of the precision-recall curve.

Recalculation from saved out-of-fold predictions at threshold 0.215 yielded 1,726 TN, 197 FP, 9 FN and 347 TP. F1 is 0.7711, recall 0.9747, precision 0.6379 and cost 5,740 NIS.

The nested audit tuned inner models and thresholds within outer training partitions and measured each outer fold independently. Its mean F1 was 0.7704, recall 0.9831, ROC-AUC 0.9839 and PR-AUC 0.9161. Mean inner threshold was 0.213 and mean outer cost was 1,052 NIS.

## 6. Robustness and Error Analysis

Clean validation cost was 5,740 NIS. Missingness at 5%, 10% and 20% yielded F1 0.7392, 0.7150 and 0.6564. Numerical noise at 5%, 10% and 20% yielded F1 0.7531, 0.7318 and 0.6701. Reduced usage yielded F1 0.6428. Complaint increase was the most severe synthetic case, yielding F1 0.3371 and 28,020 NIS across the applied validation evaluation.

These are synthetic changes on copies of development data, not evidence of real-world deployment shifts.

## 7. Calibration and Interpretability

Sigmoid calibration worsened Brier score from 0.0398 to 0.0434 in the fold-local comparison. Therefore the application describes the output as an uncalibrated model risk score and does not call it a guaranteed probability.

Seconds of use, frequency of use and complaints had the largest validation permutation importance, while tariff plan was near zero. Permutation importance is associated with predictive utility and not causation. Subgroup results show larger false-positive cost in charge amount 0 and high recall in several customer categories, but sparse subgroups require caution.

## 8. Decision-Support Application

The React frontend communicates with a Flask API that loads a complete joblib pipeline and metadata. Predictions use ten ordered inputs and a frozen threshold. Holdout labels are never exposed. Invalid input is rejected by range and type validation. The threshold simulator uses saved validation predictions only and cannot change the artifact threshold.

## 9. Limitations

The holdout has three ten-input overlaps. The 571-record primary holdout was evaluated under explicit student authorization without claiming instructor approval. The 568-record supplementary result excludes those overlap profiles. Calibration, robustness and subgroup results reflect the training partition and synthetic perturbations. False-positive and false-negative costs are hypothetical NIS assumptions.

## Holdout final results

At threshold 0.500, the full holdout achieved accuracy 0.961471, precision 0.861702, recall 0.900000, F1 0.880435, ROC-AUC 0.977096 and PR-AUC 0.915010. The full confusion matrix was TN=468, FP=13, FN=9, TP=81 and cost 2,060 NIS.

At the frozen threshold 0.215, the full holdout achieved accuracy 0.908932, precision 0.639706, recall 0.966667, F1 0.769912, ROC-AUC 0.977096 and PR-AUC 0.915010. The confusion matrix was TN=432, FP=49, FN=3, TP=87 and cost 1,580 NIS.

The frozen threshold reduced cost relative to 0.500 by 480 NIS (23.30%) on the full holdout, while increasing false positives from 13 to 49 and reducing false negatives from 9 to 3. This comparison evaluates a preselected threshold and does not retune it.

Excluding the three overlap profiles, threshold 0.215 produced TN=432, FP=48, FN=3, TP=85, accuracy 0.910211, F1 0.769231 and cost 1,560 NIS across 568 records.

## 10. Conclusion

The implementation has a final student-authorized holdout evaluation, but instructor approval is not claimed. Student contribution review and final report review remain necessary before submission.

## 11. References

1. Iranian Churn Dataset, UCI Machine Learning Repository, DOI 10.24432/C5JW3Z.
2. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
3. Flask documentation and React/Vite documentation used for application implementation.
