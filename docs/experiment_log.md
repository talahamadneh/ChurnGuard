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

No failed notebook or test run required an algorithm repair. An early result listing preceded completion of 07 and was repeated after the runner finished. Windows Jupyter reported selector-thread fallback and local unencrypted kernel transport warnings. The run completed using the local environment. Keep kernels local. Poor trials above remain in the output. Scores are descriptive and uncalibrated. At the end of the Student 1 run, no holdout metrics had been generated; the later authorized evaluation is documented in E12.

# Student 2 experiment log

All Student 2 development uses the fixed 2,279-row training partition, the same ten inputs, and the same five group-aware folds generated from the ten-field profile groups. Holdout labels are excluded.

## E06 · Tuned classifier comparison

The runner tuned KNN, Decision Tree, Random Forest, Logistic Regression, SVM and Gaussian NB with bounded grids. Real out-of-fold scores were saved in [student2_model_selection.csv](../results/tables/student2_model_selection.csv). Random Forest achieved the highest F1 at the 0.500 reference rule and was selected by the F1-first comparison. Several alternatives had higher recall, and SVM had lower cost at 0.500 but lower F1. The tuned model was selected as a development candidate, not as an unbiased final result.

## E07 · Cost-sensitive threshold

[student2_oof_predictions.csv](../results/tables/student2_oof_predictions.csv) was scored with thresholds from 0.05 to 0.95. The threshold table uses the explicit rule `score >= threshold`. At 0.215, this produced 197 FP, 9 FN and 5,740 NIS. At explicit score `>= 0.500`, it produced 72 FP, 42 FN and 9,840 NIS. The separately saved tuned-model comparison uses estimator `predict()` at its 0.500 reference rule: 68 FP, 43 FN and 9,960 NIS. Both are pooled OOF results, but they use different decision rules.

Exactly five saved OOF scores equal 0.500: four retained customers and one churned customer. The classifier's `predict()` assigns exact class-score ties to class 0, while explicit `score >= 0.500` assigns all five ties to class 1. This accounts for the four additional FP and one additional TP under the simulator rule. These results must remain distinct; neither is an arithmetic error. The 0.215 result is exploratory because the threshold was selected from the same pooled OOF evidence used to report it. Cost remains the hypothetical academic assumption `20 x FP + 200 x FN`.

## E08 · Nested validation

Each outer fold tuned and thresholded only within its own outer training partition, then was scored on the untouched outer validation partition. [student2_nested_validation.csv](../results/tables/student2_nested_validation.csv) produced mean F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and Average Precision (AP) 0.9161. Mean outer cost was 1,052 NIS. This estimate is distinct from direct pooled OOF threshold optimization. The outer fold is independent of its own model and threshold choices; inner selection scores are development evidence.

## E09 · Calibration

Fold-contained sigmoid calibration produced Brier 0.0434 compared with 0.0398 for the uncalibrated score. Calibration worsened the metric, so the application retained the uncalibrated pipeline and labels its output as a model risk score.

## E10 · Robustness

Numerical noise, missing values and synthetic distribution shifts were applied to validation copies only. Missingness at 5%, 10% and 20% and numerical noise at the same levels degraded F1. Missingness and noise use three repeats per fold; shifts and clean conditions use one per fold. `complaint_increase` was the severe failure case: mean F1 0.3371, with 1,401 FP and 28,020 NIS summed across five fold evaluations. These aggregate error counts/costs are not single-pass totals. The experiments establish sensitivity to synthetic changes, not real-world deployment performance.

## E11 · Learning and complexity

[student2_learning_curve.csv](../results/tables/student2_learning_curve.csv) and [student2_complexity.csv](../results/tables/student2_complexity.csv) contain actual measurements. The complexity CSV is validation-only, not a train-versus-validation comparison. Very small K can theoretically overfit, while very large K can underfit; the validation-only KNN scores do not prove either train-set behavior. A shallow tree can underfit and an unrestricted tree can overfit in principle, but the saved tree validation F1 increases from 0.537 at depth 1 to 0.789 unrestricted while ROC-AUC decreases from 0.919 at depth 8 to 0.877 unrestricted. This does not demonstrate observed unrestricted-depth overfit. The selected Random Forest learning curve does show a training-validation F1 gap, narrowing from 0.261 at 364 rows to 0.120 at 1,823 rows; interpret it as a generalization gap, not proof by itself of harmful overfitting.

## E12 · Authorized final holdout

The original fixed split was evaluated once under student authorization while preserving its three reduced-profile overlaps. No tuning, retraining or threshold change occurred. Full holdout threshold 0.215 produced F1 0.769912, recall 0.966667 and cost 1,580 NIS. The non-overlapping 568-record sensitivity result produced F1 0.769231, recall 0.965909 and cost 1,560 NIS. These are holdout results, not validation estimates. Student authorization is documented; instructor approval is not claimed.

## Final verification and regression audit

The final integrated project verification recorded 26 passing Python tests, 9 passing frontend tests, successful ESLint and production build, completed manual functional checks, and responsive checks at seven viewport widths. The production build had a non-blocking bundle-size warning; Python tests had a non-blocking Joblib/NumPy deprecation warning. The repository was merged to `main` at `d5dd299`, synchronized and clean before this documentation-only update.

The 0.500 discrepancy regression check confirmed that the tuned-model table uses `predict()` while the threshold table uses `score >= threshold`. The five exact ties (four retained, one churned) explain the two confusion matrices and costs. No metrics were forced to match. The direct pooled OOF results, nested outer-fold means, and student-authorized holdout results are now separately labeled in the report. The final holdout was not rerun for this documentation update.

## E11 supplement · Paired complexity diagnostics after model freeze

Run `python -m experiments.complexity` from the repository root with the dependencies in `requirements.txt`. This standalone command reads only `data/processed/train.csv` and replaces only `results/tables/complexity_folds.csv`, `results/tables/complexity_summary.csv`, `results/plots/complexity_knn.png` and `results/plots/complexity_tree.png`.

The original E11 probes remain pooled validation results. This supplement reuses the five shuffled stratified group folds (seed 42, 2,279 rows, ten approved inputs). Each fit learns imputation and encoding inside its training fold. KNN standardizes numeric features and uses uniform Euclidean votes with automatic neighbour search, leaf size 30 and K in {1, 3, 5, 10, 20, 30, 50}. The tree uses unscaled inputs, Gini impurity, best splits, all features, minimum split size 2, minimum leaf size 1, no class weighting, ccp_alpha 0, seed 42 and depths {1, 2, 3, 5, 10, 15, 20, None}. A class-1 score ≥ 0.500 counts as churn, including even-K ties.

The 75 rows record paired accuracy and positive-class F1, plus training F1 minus validation F1. The 15 summaries report arithmetic means and sample SDs (ddof 1) across folds. All 150 summary values were checked against the fold rows. Pooled F1 and mean fold F1 differ because F1 is nonlinear.

K = 1 has the largest KNN F1 gap (0.1537) but also the highest validation F1 (0.8232). A point can vote for itself during training. At K = 50, broad neighbourhoods obscure local patterns (training/validation F1 of 0.5733/0.5643). Depth 1 also underfits (0.5372/0.5355). Depth 15 gives the highest observed tree validation F1 (0.7950). Removing the limit raises training F1 from 0.9759 to 0.9780 while validation F1 slips to 0.7881. The gap of 0.1899 suggests overfitting, but the decline is small relative to the fold SDs of 0.0552 and 0.0635.

These are descriptive results only. No production fit, model selection, threshold change or new holdout evaluation occurred. The application used the frozen 0.215 threshold for the built-in lower-use synthetic example (uncalibrated score 1.000). The scoped regression run passed 18 backend and 9 frontend tests.
