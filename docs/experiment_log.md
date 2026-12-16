# Student 1 experiment log

All runs used the same 2,279 rows in processed/train.csv. StratifiedGroupKFold with shuffle, seed 42 and five folds grouped by identical ten-input profiles gave validation sizes 456, 456, 456, 456 and 455. Every row was validated once. No sampling, balancing or threshold search. Fold training medians for six measurements, modes for two ranks and two binary codes, single indicators for binary variables. Scaling means standardizing measurements only. All selectors and transformations fit within the pipeline. Mean scores below weight folds equally. Linked CSVs include sample SDs and summed confusion counts, with individual runs in matching *_folds.csv files.

## E01 · Does availability policy affect validation?

Scaled logistic regression, max_iter 2000. Only the input list changes. [Sensitivity](../results/tables/sensitivity.csv) gives F1 / AUC .5815 / .9246 for the ten inputs, .5656 / .9330 adding status, .5805 / .9243 adding value and .5656 / .9330 adding both. Value adds little here. Status improves ranking but loses precision. The comparison cannot establish when the fields were recorded. Retain the conservative policy.

## E02 · Initial classifier comparison

Vary classifier with prespecified scaling for KNN, logistic and SVM. Others use unscaled inputs. This compares complete initial pipelines. Positive metrics use class 1, undefined precision and F1 map to zero. AUC uses decision_function for logistic and SVM and positive scores elsewhere. [Complete results](../results/tables/baseline_model_comparison.csv).

|Initial model|Accuracy|Precision|Recall|F1|ROC-AUC|TN / FP / FN / TP|
|---|---:|---:|---:|---:|---:|---|
|Majority|.8438|0|0|0|.5000|1923 / 0 / 356 / 0|
|KNN|.9390|.8438|.7526|.7924|.9579|1872 / 51 / 88 / 268|
|Gaussian NB|.7297|.3577|.9156|.5143|.8877|1337 / 586 / 30 / 326|
|Decision Tree|.9329|.8098|.7469|.7753|.8770|1860 / 63 / 90 / 266|
|Random Forest|.9430|.8814|.7357|.7991|.9845|1887 / 36 / 94 / 262|
|Logistic Regression|.9000|.8306|.4491|.5815|.9246|1891 / 32 / 196 / 160|
|RBF SVM|.9013|.9043|.4099|.5625|.9486|1908 / 15 / 210 / 146|

Majority fails to find churn. NB yields high recall with 586 false alarms. Forest F1 and KNN F1 differ by less than .01. Five shared folds cannot establish a definitive winner.

## E03 · Does the NumPy algorithm reproduce KNN?

Vary only implementation with k=5, Euclidean, uniform votes and identical scaled matrices. [Pooled verification](../results/tables/knn_scratch_verification.csv) gives 93.9008% accuracy for both and 100% decision agreement. Seven vote differences out of 38 tied boundaries reach .20. See [swapped neighbors](../results/tables/knn_ties.csv). Stable row order can differ from library neighbor ordering. Agreement on these decisions does not imply identical scores for every input.

## E04 · Does numerical scaling help?

[Paired trial](../results/tables/scaling_experiment.csv) with fixed k=5 or RBF C=1 and gamma=scale. KNN F1 .3197 to .7924 and AUC .7793 to .9579. SVM F1 0 to .5625 and AUC .6773 to .9486. Raw SVM missed all churn despite nonconstant rankings. Large seconds dominate distances. The gamma rule is fixed but its numeric value responds to training variance.

## E05 · Does dropping two columns help?

[All vs eight](../results/tables/feature_selection_experiment.csv) keeps scaled KNN and logistic settings constant. Fold-local ANOVA F tests decrease KNN F1 .7924 to .7296 and logistic F1 .5815 to .5508. Logistic precision improves .8306 to .9006 but recall drops .4491 to .3986. [Frequencies](../results/tables/selection_frequency.csv) show unstable retention of tenure and age group. Marginal ranking ignores interactions.

## Execution notes

No failed notebook or test run required an algorithm repair. An early result listing preceded completion of 07 and was repeated after the runner finished. Windows Jupyter reported selector-thread fallback and local unencrypted kernel transport warnings. The run completed using the local environment. Keep kernels local. Poor trials above remain in the output. Scores are descriptive and uncalibrated. No holdout metrics were generated.

# Student 2 experiment log

All Student 2 development uses the fixed 2,279-row training partition, the same ten inputs, and the same five group-aware folds generated from the ten-field profile groups. Holdout labels are excluded.

## E06 · Tuned classifier comparison

The runner tuned KNN, Decision Tree, Random Forest, Logistic Regression, SVM and Gaussian NB with bounded grids. Real out-of-fold scores were saved in [student2_model_selection.csv](../results/tables/student2_model_selection.csv). Random Forest achieved the strongest F1 and recall at the 0.500 reference threshold; SVM had lower cost at 0.500 but lower F1. The tuned model was selected as a development candidate, not as an unbiased final result.

## E07 · Cost-sensitive threshold

[student2_oof_predictions.csv](../results/tables/student2_oof_predictions.csv) was scored with thresholds from 0.05 to 0.95. At 0.215, recalculation produced 197 FP, 9 FN and 5,740 NIS. The 0.500 threshold produced 68 FP, 43 FN and 9,960 NIS. The cost calculation is 20 × FP + 200 × FN and remains a hypothetical academic assumption.

## E08 · Nested validation

Each outer fold tuned and thresholded only within its own outer training partition, then was scored on the untouched outer validation partition. [student2_nested_validation.csv](../results/tables/student2_nested_validation.csv) produced mean F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and PR-AUC 0.9161. Mean outer cost was 1,052 NIS. This estimate is conservative relative to direct out-of-fold threshold optimization.

## E09 · Calibration

Fold-contained sigmoid calibration produced Brier 0.0434 compared with 0.0398 for the uncalibrated score. Calibration worsened the metric, so the application retained the uncalibrated pipeline and labels its output as a model risk score.

## E10 · Robustness

Numerical noise, missing values and synthetic distribution shifts were applied to validation copies only. Missingness at 5%, 10% and 20% and numerical noise at the same levels degraded F1. `complaint_increase` was the severe failure case: F1 0.3371, cost 28,020 NIS and 1,401 FP. These experiments establish sensitivity, not real-world deployment performance.

## E11 · Learning and complexity

[student2_learning_curve.csv](../results/tables/student2_learning_curve.csv) and [student2_complexity.csv](../results/tables/student2_complexity.csv) contain actual validation measurements. Very shallow Decision Trees and extreme K values showed weaker F1. Complexity measurements do not replace held-out testing.

## E12 · Authorized final holdout

The original fixed split was evaluated once under student authorization while preserving its three reduced-profile overlaps. No tuning, retraining or threshold change occurred. Full holdout threshold 0.215 produced F1 0.769912, recall 0.966667 and cost 1,580 NIS. The non-overlapping 568-record sensitivity result produced F1 0.769231, recall 0.965909 and cost 1,560 NIS.
