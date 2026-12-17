# ChurnGuard — Group-Aware Churn Modelling and Cost-Sensitive Decision Support

An-Najah National University  |  Faculty of Engineering and Information Technology<br>
Department of Computer Engineering<br>
Data Mining and Machine Learning  •  Dr. Bashar Tahayneh  •  2026–2027<br>
Prepared by Aya Jawabreh — 12217250  and  Tala Hamadneh — 12217249

## Abstract

This project develops ChurnGuard, a decision-support prototype for identifying telecommunications customers who may churn by month 12. The work uses the Iranian Churn dataset, a fixed 2,279-row development partition and a 571-row holdout. Data transformations and model selection are performed within group-aware cross-validation; identical ten-feature profiles are kept together across folds. Six classifiers are compared with a majority baseline, and a NumPy K-nearest-neighbours (KNN) implementation is verified against scikit-learn. A tuned Random Forest is selected on development evidence. A cost-sensitive threshold of 0.215 reduces false negatives under explicitly hypothetical costs of 20 NIS per false positive and 200 NIS per false negative. Because direct pooled out-of-fold (OOF) threshold metrics reuse OOF scores for threshold selection, they are identified as exploratory and separated from nested validation and the later student-authorized holdout evaluation. The final holdout cost falls by 480 NIS (23.30%) against the 0.500 reference threshold. The model score is uncalibrated and is not presented as a reliable probability. The application demonstrates how aggregate experimental evidence and new customer inputs can support, but not replace, human retention decisions.

## 1. Problem definition and engineering objective

ChurnGuard predicts the binary month-12 outcome from the dataset's ten approved inputs. Class 0 denotes retained and class 1 denotes churned. Its intended users are telecommunications retention managers and customer-service staff, who can use the score to prioritize human-reviewed retention outreach. The engineering objective is to compare interpretable baselines and stronger classifiers, prevent group leakage, select a decision rule using development data, and expose the frozen pipeline through a usable decision-support interface.

The cost model is an academic scenario, not operator-supplied financial evidence: a false-positive outreach is assigned 20 NIS and a missed churn is assigned 200 NIS. The implied cost is `20 x FP + 200 x FN`. The lower decision threshold is consequently designed to increase churn recall at the cost of more outreach; it is not a universal business optimum.

## 2. Dataset, target, and data quality

The UCI Iranian Churn dataset [1] contains 3,150 source rows. Its documentation places predictors in the first nine months and the churn target at month 12, with a nominal three-month planning gap; row-level timestamps are not supplied. The source audit found 300 excess exact full-record duplicates (9.52%); the processed data retain 2,850 rows. Repeated predictor profiles with conflicting outcomes were also found: 14 groups in the original source audit and 16 among 2,261 ten-input development profiles. These are feature-profile collisions, not proof of shared customer identity or label error; no customer ID is supplied. The fixed partition contains 2,279 development rows and 571 holdout rows. Ten predictors are retained: `call_failure`, `subscription_length`, `seconds_of_use`, `frequency_of_use`, `frequency_of_sms`, `distinct_called_numbers`, `charge_amount`, `age_group`, `complains`, and `tariff_plan`. Status and customer value were excluded because their operational timing or derivation is not sufficiently defined for the conservative input policy; age duplicates the age-group code.

Table 1 reports the saved split counts. The development partition has no missing values in the approved fields. The imbalance is material: 356 of 2,279 development cases (15.62%) are churners. IQR fences flagged unusual observations in several fields, including frequency of SMS (260), subscription length (171), seconds of use (149), and frequency of use (88). These are statistical flags, not verified errors; plausible high usage or short tenure was not trimmed without domain evidence. Six `charge_amount` values are 10 although UCI describes a 0-9 range. They were retained and flagged because their provenance is unresolved and silent alteration would be unjustified. Figure 1 visualizes the development target distribution only.

**Table 1. Dataset counts and fixed partition**

| Partition | Rows | Retained (0) | Churned (1) | Churn rate | Notes |
|---|---:|---:|---:|---:|---|
| Source | 3,150 | - | - | - | Before exact deduplication |
| Cleaned / fixed split | 2,850 | 2,404 | 446 | 15.65% | Processed source |
| Development | 2,279 | 1,923 | 356 | 15.62% | Used for training and validation |
| Locked holdout | 571 | 481 | 90 | 15.76% | Evaluated once after model freeze |

![Development class counts: 1,923 retained and 356 churned](../results/plots/class_distribution.png)

*Figure 1. Development-set class distribution. The holdout is not represented in this EDA plot.*

## 3. Preprocessing, split protocol, and leakage prevention

The original fixed split and seed 42 were preserved. Group-aware stratified folds use identical ten-input customer profiles as groups, ensuring that no such profile crosses a development fold boundary. The original split audit found three reduced-feature profiles shared between development and holdout, affecting three rows on each side. The original broader records are not sufficient to infer customer identity from these matches; they neither establish identical customers nor demonstrate label leakage. The overlap is disclosed and the split was not regenerated or edited.

Median imputation is used for numeric measurements; mode imputation is used for ordinal and binary fields. Numeric scaling, binary encoding, and optional ANOVA feature selection are fitted within each training fold using a scikit-learn pipeline [2]. No target, group identifier, or holdout record is used as a predictor. The fixed holdout was not used for preprocessing, tuning, threshold choice, or model selection.

The direct OOF comparisons below are development estimates: model tuning and/or threshold choice use the same development-fold evidence, so they are not unbiased estimates of the complete selection procedure. The nested audit instead tunes the model and chooses the threshold using only each outer-training partition, then evaluates that choice on its untouched outer fold. This makes the outer-fold estimate independent of those choices, while the inner selection scores remain development evidence.

## 4. Baseline and classifier comparison

The initial comparison includes six classifier families and a majority baseline. Table 2 reports unweighted means across five group-aware folds for scalar metrics; the confusion counts are sums across folds. KNN, Logistic Regression, and RBF SVM use scaled inputs; the other initial classifiers use raw measurements. This is a baseline experiment, not the final tuned model comparison. Figure 2 shows the saved fold comparison.

**Table 2. Initial classifier comparison (five-fold mean metrics; summed confusion counts are in the saved CSV)**

| Model | Scaled | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|---:|---:|---:|---:|---:|
| Majority | No | 0.8438 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| KNN | Yes | 0.9390 | 0.8438 | 0.7526 | 0.7924 | 0.9579 |
| Gaussian Naive Bayes | No | 0.7297 | 0.3577 | 0.9156 | 0.5143 | 0.8877 |
| Decision Tree | No | 0.9329 | 0.8098 | 0.7469 | 0.7753 | 0.8770 |
| Random Forest | No | 0.9430 | 0.8814 | 0.7357 | 0.7991 | 0.9845 |
| Logistic Regression | Yes | 0.9000 | 0.8306 | 0.4491 | 0.5815 | 0.9246 |
| RBF SVM | Yes | 0.9013 | 0.9043 | 0.4099 | 0.5625 | 0.9486 |

![Initial classifier comparison across folds](../results/plots/baseline_model_comparison.png)

*Figure 2. Baseline model comparison. Scalar points summarize fold results; error bars show fold variability.*

The majority classifier obtains high accuracy by predicting the more common retained class but detects no churn. Gaussian Naive Bayes has high recall and many false positives. KNN and Random Forest provide the strongest initial F1 results; the Random Forest also has the highest initial ROC-AUC.

## 5. Required controlled experiments

Table 3 maps the five mandatory instructor experiment areas to the existing evidence. The E01-E12 labels are the project's chronological experiment identifiers, not labels for the five instructor requirements. All experiment identifiers and their supporting results are retained in the experiment log.

**Table 3. Mapping of mandatory instructor experiment areas to saved evidence**

| Mandatory area | Existing experiment evidence | Verified scope and result |
|---|---|---|
| Raw versus scaled features | E04 | Controlled KNN and RBF SVM comparisons; scaling improved mean F1 from 0.3197 to 0.7924 and from 0.0000 to 0.5625, respectively. |
| All versus selected features | E05 | Fold-local ANOVA comparison of 10 versus 8 features for KNN and Logistic Regression; selected features lowered F1 in both tested families. |
| Hyperparameter tuning and complexity analysis | E06, E11 | Bounded group-aware tuning, pooled probes, paired KNN and tree diagnostics (E11 supplement), and the forest learning curve. |
| Evaluation metrics and threshold optimization | E02, E06-E08 | Baseline and tuned metric comparisons, pooled OOF threshold analysis, and separate nested outer-fold estimates; decision rules and aggregation are distinguished. |
| Robustness and failure analysis | E10 | Validation-only synthetic missingness, noise, and shifts, including the complaint-increase failure case; these do not establish deployment robustness. |

Supporting experiments remain distinct: E01 tested input-availability sensitivity (Logistic Regression F1/ROC-AUC was 0.5815/0.9246 with 10 inputs, 0.5656/0.9330 with status added, 0.5805/0.9243 with customer value added, and 0.5656/0.9330 with both); E03 verifies the from-scratch KNN below; E09 reports calibration; E12 is the authorized final holdout evaluation. These do not relabel E01-E05 as the five instructor-mandated areas.

**Table 4. Scaling experiment (five-fold mean F1 and ROC-AUC)**

| Model | Feature treatment | Features | F1 | ROC-AUC |
|---|---|---:|---:|---:|
| KNN | Raw | 10 | 0.3197 | 0.7793 |
| KNN | Scaled | 10 | 0.7924 | 0.9579 |
| RBF SVM | Raw | 10 | 0.0000 | 0.6773 |
| RBF SVM | Scaled | 10 | 0.5625 | 0.9486 |

For a scaled query vector \(x\) and training vector \(z_i\), the NumPy KNN implementation computes Euclidean distance:

`d(x,z_i) = sqrt(Σ[j=1..p] (x_j-z_ij)^2)`.

It orders training examples by distance, selects the nearest \(k=5\), and predicts by uniform majority vote (the implementation also supports distance weighting). In the saved k=5 comparison with scikit-learn, both implementations achieved pooled accuracy 0.939008 and agreed on all 2,279 class predictions. Seven vote differences occurred among 38 tied-neighborhood boundaries; the largest difference was 0.20. This verifies the decisions on the evaluated data, not identical internal neighbor ordering or scores for every possible input [4]. The unscaled SVM's default class predictions missed every churn case, despite non-constant ranking scores. Large numeric ranges dominated raw distance calculations. Figure 3 shows the actual saved scaling results.

![Scaling experiment results](../results/plots/scaling_experiment.png)

*Figure 3. Paired raw-versus-scaled validation results for KNN and RBF SVM.*

**Table 5. Feature-selection experiment (five-fold mean metrics)**

| Model | Configuration | Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| KNN | All | 10 | 0.9390 | 0.8438 | 0.7526 | 0.7924 | 0.9579 |
| KNN | ANOVA top 8 | 8 | 0.9232 | 0.8109 | 0.6683 | 0.7296 | 0.9406 |
| Logistic Regression | All | 10 | 0.9000 | 0.8306 | 0.4491 | 0.5815 | 0.9246 |
| Logistic Regression | ANOVA top 8 | 8 | 0.8995 | 0.9006 | 0.3986 | 0.5508 | 0.9053 |

The eight-feature selector is fitted within folds. The selected columns vary; there is no single reduced set promoted as the final model. Precision rose for the reduced Logistic Regression model while recall and F1 fell. This supports retaining the preapproved ten-input feature policy rather than claiming that selection is universally harmful.

Supporting evidence includes the [baseline comparison](../results/tables/baseline_model_comparison.csv), [NumPy KNN verification](../results/tables/knn_scratch_verification.csv), [scaling experiment](../results/tables/scaling_experiment.csv), [feature-selection experiment](../results/tables/feature_selection_experiment.csv), and the detailed [experiment log](experiment_log.md).

## 6. Tuning, final model, and complexity

Six candidate families were tuned using bounded, group-aware searches. Table 6 reports the saved pooled OOF model-selection metrics at the classifier's default `predict()` decision rule (reference threshold 0.500); ranking metrics use scores. Because the tuned configuration is selected on these same development folds, this table is exploratory. Random Forest had the highest F1 (0.8494) and was selected by the F1-first comparison. Only SVM (0.9382) and Gaussian Naive Bayes (0.9101) had higher recall than Random Forest (0.8792); Logistic Regression (0.8764) was slightly lower. SVM also had lower cost at the 0.500 reference rule, demonstrating why the selection objective and operating threshold must be stated.

**Table 6. Tuned model comparison (pooled OOF; `predict()` at reference 0.500)**

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision | FP / FN | Cost (NIS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| KNN | 0.8505 | 0.7669 | 0.8065 | 0.9464 | 0.8628 | 48 / 83 | 17,560 |
| Decision Tree | 0.8094 | 0.7753 | 0.7920 | 0.9165 | 0.7885 | 65 / 80 | 17,300 |
| Random Forest | 0.8215 | 0.8792 | 0.8494 | 0.9824 | 0.9095 | 68 / 43 | 9,960 |
| Logistic Regression | 0.4581 | 0.8764 | 0.6017 | 0.9239 | 0.7360 | 369 / 44 | 16,180 |
| RBF SVM | 0.6018 | 0.9382 | 0.7333 | 0.9709 | 0.8730 | 221 / 22 | 8,820 |
| Gaussian Naive Bayes | 0.3549 | 0.9101 | 0.5106 | 0.8868 | 0.6467 | 589 / 32 | 18,180 |

Average Precision (AP) is the scikit-learn `average_precision_score` summary [7], not trapezoidal area under a plotted precision-recall curve. ROC-AUC is reported as a ranking metric [3]. The saved model is a full preprocessing-and-classifier pipeline. Table 7 gives its exact selected configuration.

**Table 7. Frozen Random Forest configuration**

| Setting | Saved value |
|---|---|
| Estimator | Random Forest |
| `n_estimators` | 100 |
| `max_depth` | `None` (unrestricted) |
| `max_features` | 0.7 |
| `min_samples_leaf` | 1 |
| `class_weight` | `balanced` |
| Random seed | 42 |
| Decision threshold | 0.215 (unchanged after holdout) |
| Score interpretation | Uncalibrated model score; not a calibrated probability |

The [saved model metadata](../artifacts/model_metadata.json) records the selected configuration and threshold; the serialized [pipeline](../artifacts/churn_pipeline.joblib) contains preprocessing and estimator. The ten model inputs are those listed in Section 2. Table 8 reports pooled out-of-fold scores. Forest rows vary tree count in the baseline configuration. Tree F1 rises from 0.537 at depth 1 to 0.789 without a limit, while ROC-AUC falls from 0.919 at depth 8 to 0.877 without a limit. For the tuned forest, the training–validation F1 gap narrows from 0.261 at 364 rows to 0.120 at 1,823 (Figure 4).

**Table 8. Validation-only one-parameter complexity probes (forest rows use the baseline factory configuration, not the frozen tuned configuration)**

| Model | Setting | F1 | ROC-AUC |
|---|---|---:|---:|
| KNN | k = 1 | 0.8239 | 0.8922 |
| KNN | k = 5 | 0.7941 | 0.9575 |
| KNN | k = 25 | 0.6814 | 0.9604 |
| Decision Tree | depth = 1 | 0.5373 | 0.6772 |
| Decision Tree | depth = 8 | 0.7154 | 0.9194 |
| Decision Tree | unrestricted | 0.7893 | 0.8772 |
| Random Forest | 25 trees | 0.7988 | 0.9814 |
| Random Forest | 100 trees | 0.8055 | 0.9846 |
| Random Forest | 200 trees | 0.7944 | 0.9845 |

![Saved group-aware learning curve](figures/technical_report_learning_curve.png)

*Figure 4. Training and validation F1 means and standard deviations for the selected pipeline across training sizes.*

### Underfitting and overfitting

We reused the five shuffled stratified group folds (seed 42), all 2,279 development rows and ten inputs. Each fold fitted its own preprocessing. KNN used scaled numeric inputs, Euclidean distance and uniform votes. The unscaled tree used Gini impurity, best splits, all features, minimum split/leaf sizes of 2/1, no class weights or pruning, and seed 42. Both assigned churn at score ≥ 0.500. Table 9 averages folds equally, so F1 can differ from pooled F1 in Table 8.

**Table 9. Five-fold means ± sample SD (rounded to three decimals). Gap is training F1 minus validation F1 within each fold.**

| Setting | Train accuracy | Valid. accuracy | Train F1 | Valid. F1 | Gap |
|---|---:|---:|---:|---:|---:|
| K = 1 | 0.993 ± 0.000 | 0.946 ± 0.006 | 0.977 ± 0.001 | 0.823 ± 0.026 | 0.154 ± 0.027 |
| K = 3 | 0.970 ± 0.002 | 0.939 ± 0.007 | 0.902 ± 0.005 | 0.790 ± 0.032 | 0.112 ± 0.034 |
| K = 5 | 0.957 ± 0.002 | 0.939 ± 0.010 | 0.857 ± 0.008 | 0.792 ± 0.044 | 0.064 ± 0.049 |
| K = 10 | 0.946 ± 0.002 | 0.930 ± 0.011 | 0.821 ± 0.006 | 0.761 ± 0.043 | 0.060 ± 0.049 |
| K = 20 | 0.934 ± 0.002 | 0.919 ± 0.007 | 0.761 ± 0.012 | 0.701 ± 0.034 | 0.060 ± 0.038 |
| K = 30 | 0.919 ± 0.003 | 0.918 ± 0.010 | 0.686 ± 0.012 | 0.683 ± 0.053 | 0.003 ± 0.061 |
| K = 50 | 0.902 ± 0.002 | 0.900 ± 0.011 | 0.573 ± 0.009 | 0.564 ± 0.081 | 0.009 ± 0.082 |
| Depth 1 | 0.891 ± 0.003 | 0.891 ± 0.012 | 0.537 ± 0.016 | 0.535 ± 0.064 | 0.002 ± 0.081 |
| Depth 2 | 0.900 ± 0.003 | 0.900 ± 0.011 | 0.559 ± 0.017 | 0.556 ± 0.067 | 0.003 ± 0.083 |
| Depth 3 | 0.903 ± 0.005 | 0.901 ± 0.011 | 0.577 ± 0.032 | 0.565 ± 0.064 | 0.013 ± 0.086 |
| Depth 5 | 0.922 ± 0.003 | 0.914 ± 0.020 | 0.688 ± 0.035 | 0.657 ± 0.082 | 0.031 ± 0.103 |
| Depth 10 | 0.974 ± 0.005 | 0.930 ± 0.022 | 0.916 ± 0.017 | 0.766 ± 0.074 | 0.149 ± 0.089 |
| Depth 15 | 0.992 ± 0.001 | 0.936 ± 0.017 | 0.976 ± 0.004 | 0.795 ± 0.055 | 0.181 ± 0.058 |
| Depth 20 | 0.993 ± 0.000 | 0.934 ± 0.018 | 0.978 ± 0.001 | 0.787 ± 0.061 | 0.191 ± 0.061 |
| Depth None | 0.993 ± 0.000 | 0.934 ± 0.019 | 0.978 ± 0.001 | 0.788 ± 0.064 | 0.190 ± 0.064 |

![Figure 5. KNN by neighbourhood size.](../results/plots/complexity_knn.png)

*Figure 5. KNN by neighbourhood size.*

![Figure 6. Decision Tree by maximum depth.](../results/plots/complexity_tree.png)

*Figure 6. Decision Tree by maximum depth.*

Figure 5 shows how a wider neighbourhood changes the fit. At K = 1 a training point can be its own neighbour. This favours memorization and gives the largest KNN gap (0.154), yet validation F1 peaks here (0.823). At K = 50, majority votes can obscure local churn patterns. Low F1 on both sets (0.573 and 0.564) suggests underfitting despite a small gap.

In Figure 6, a single split misses interactions (depth 1 F1 of 0.537 and 0.535). Deeper trees improve both scores up to depth 15. Unrestricted leaves can isolate rare profiles. Training F1 rises from 0.976 to 0.978 while validation F1 slips from 0.795 to 0.788. The 0.190 gap suggests overfitting, though the decline is small relative to fold variation. These diagnostics left the frozen forest and threshold unchanged.

## 7. Threshold selection and nested validation

The business threshold was selected on pooled OOF Random Forest scores using the hypothetical cost function. Table 10 preserves two distinct decision rules at 0.500. The model-selection CSV uses the fitted estimator's `predict()` method; the simulator and threshold CSV explicitly classify a score as positive when `score >= threshold`. These are not interchangeable at exact ties.

Five saved OOF scores equal exactly 0.500: four belong to retained customers and one to a churned customer. The estimator's `predict()` selects class 0 at an equal class-score tie, while `score >= 0.500` assigns all five to the positive class. The four additional false positives and one additional true positive explain the changed confusion counts and cost. The numbers should not be forced to match.

**Table 10. Direct pooled OOF decision rules for the selected Random Forest**

| Rule | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (NIS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Estimator `predict()` | 0.500 reference | 1,855 | 68 | 43 | 313 | 0.822 | 0.879 | 0.849 | 9,960 |
| Explicit saved score `>=` | 0.500 | 1,851 | 72 | 42 | 314 | 0.813 | 0.882 | 0.846 | 9,840 |
| Explicit saved score `>=` | 0.215 selected | 1,726 | 197 | 9 | 347 | 0.638 | 0.975 | 0.771 | 5,740 |

The 0.215 row is a threshold-optimized development result, not an independent performance estimate. Figure 7 plots the saved pooled OOF cost curve and marks both reference thresholds. The production threshold remains frozen at 0.215.

![Pooled OOF validation cost versus threshold](figures/technical_report_threshold_cost.png)

*Figure 7. Cost calculated from saved OOF scores using `score >= threshold`; threshold selection is exploratory.*

The nested five-fold group-aware audit tunes inside each outer-training partition, selects an inner threshold, refits using only that outer-training data, and then evaluates once on the untouched outer fold. Table 11 gives unweighted means across the five outer folds. These are outer-fold estimates of the complete procedure, distinct from the pooled OOF optimization results in Table 10 and from the final holdout.

**Table 11. Nested outer-fold validation estimates**

| Metric | Mean across five outer folds |
|---|---:|
| F1 | 0.7704 |
| Recall | 0.9831 |
| ROC-AUC | 0.9839 |
| Average Precision | 0.9161 |
| Cost (NIS) | 1,052 |
| Inner-selected threshold | 0.213 |

Each threshold and parameter choice is made within its outer-training partition; no outer-validation fold is used to choose its own threshold. The [saved nested-validation table](../results/tables/student2_nested_validation.csv) contains the five outer-fold records. The mean outer cost is the arithmetic mean of per-fold costs, not the pooled cost from Table 10.

## 8. Robustness, calibration, errors, and interpretability

Robustness runs use only development validation rows and synthetic perturbations of copies. Missingness is applied independently to cells of the ten input columns. Numeric noise adds a normal perturbation scaled by each fold's feature standard deviation, then clips and rounds measurements. Reduced-usage and SMS scenarios reduce selected usage fields; `complaint_increase` sets complaints to 1; `combined_shift` applies usage and SMS reductions together. These are stress tests, not evidence of actual population drift.

Table 12 reports mean F1 across fold-run rows. A clean condition and each one-time shift use five folds. Missingness and noise use three repetitions in each of five folds (15 scored rows per condition). FP, FN, and cost are sums across those rows, not single-pass counts or customer-level costs. This distinction is essential when comparing repeated perturbation costs.

**Table 12. Synthetic robustness results**

| Condition | Level | Scored rows | Mean F1 | Summed FP / FN | Summed cost (NIS) |
|---|---:|---:|---:|---:|---:|
| Clean validation | - | 5 | 0.7717 | 197 / 9 | 5,740 |
| Missing values | 5% | 15 | 0.7392 | 669 / 51 | 23,580 |
| Missing values | 10% | 15 | 0.7150 | 726 / 72 | 28,920 |
| Missing values | 20% | 15 | 0.6564 | 859 / 129 | 42,980 |
| Numeric noise | 5% of feature SD | 15 | 0.7531 | 648 / 33 | 19,560 |
| Numeric noise | 10% of feature SD | 15 | 0.7318 | 694 / 53 | 24,480 |
| Numeric noise | 20% of feature SD | 15 | 0.6701 | 838 / 110 | 38,760 |
| Reduced usage | 25% | 5 | 0.6428 | 332 / 31 | 12,840 |
| Reduced SMS | 50% | 5 | 0.7585 | 214 / 8 | 5,880 |
| Complaint increase | Set to 1 | 5 | 0.3371 | 1,401 / 0 | 28,020 |
| Combined shift | Usage -25%, SMS -50% | 5 | 0.6287 | 359 / 29 | 12,980 |

Figure 8 visualizes mean F1, not the summed cost. The [robustness summary](../results/tables/student2_robustness_summary.csv) and [fold-run records](../results/tables/student2_robustness.csv) provide the saved evidence. A concrete failure case is the synthetic `complaint_increase` condition: setting complaints to 1 yielded mean F1 0.3371, with 1,401 false positives and hypothetical cost 28,020 NIS summed over five fold evaluations. The aggregates are not single-pass counts, and this deliberately altered condition does not estimate naturally occurring complaint patterns. Performance also degrades under higher synthetic missingness/noise; none of these stress tests establishes likely deployment behavior.

![Mean validation F1 under synthetic conditions](figures/technical_report_robustness.png)

*Figure 8. Mean validation F1 across the saved fold-run rows for each condition.*

The E09 sigmoid-calibration audit reports Brier score 0.0398 for the uncalibrated OOF scores and 0.0434 for the calibrated comparison ([saved summary](../results/tables/student2_calibration_summary.csv)). Calibration was not retained. This is a development comparison rather than independent evidence of probability calibration; the product therefore calls its output an uncalibrated model score or risk score, not a reliable probability.

Permutation importance is computed on validation folds from pipelines fitted on the corresponding training folds, with 20 permutations per fold. Mean F1 decrease was largest for `seconds_of_use` (0.2297), `frequency_of_use` (0.1872), and `complains` (0.1338); `tariff_plan` was near zero (-0.0001) ([saved importance](../results/tables/student2_permutation_importance.csv)). These importances measure predictive sensitivity under this experiment, not causal effects. In pooled OOF subgroup analysis, `charge_amount = 0` covered 1,233 rows (174 FP, 7 FN) and `complains = 1` covered 180 rows (16 FP, 0 FN) ([subgroup table](../results/tables/student2_error_subgroups.csv)). Subgroups are descriptive, some categories are sparse, and these results are not fairness certification or causal findings.

## 9. Final holdout evaluation

The E12 full 571-record fixed holdout is the primary evaluation. It was evaluated once after selection and freeze under documented student authorization. No retraining, threshold tuning, or model selection was performed from its results; instructor approval is not claimed. Table 13 reports the two predeclared operating thresholds. Aggregate source files are the [holdout metrics table](../results/tables/student2_final_holdout_metrics.csv) and [final evaluation summary](../results/tables/student2_final_holdout_summary.json). At 0.215, cost is 1,580 NIS versus 2,060 NIS at 0.500, a reduction of 480 NIS (23.30%). The reduction accompanies an increase from 13 to 49 false positives and a decrease from 9 to 3 false negatives.

**Table 13. Full holdout results (primary) and non-overlap sensitivity (supplementary)**

| Evaluation | n | Threshold | Accuracy | Precision / Recall | F1 | ROC-AUC / AP | TN / FP / FN / TP | Cost (NIS) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Full holdout (primary) | 571 | 0.500 | 0.9615 | 0.8617 / 0.9000 | 0.8804 | 0.9771 / 0.9150 | 468 / 13 / 9 / 81 | 2,060 |
| Full holdout (primary) | 571 | 0.215 | 0.9089 | 0.6397 / 0.9667 | 0.7699 | 0.9771 / 0.9150 | 432 / 49 / 3 / 87 | 1,580 |
| Non-overlap subset (supplementary) | 568 | 0.500 | 0.9665 | 0.8710 / 0.9205 | 0.8950 | 0.9789 / 0.9286 | 468 / 12 / 7 / 81 | 1,640 |
| Non-overlap subset (supplementary) | 568 | 0.215 | 0.9102 | 0.6391 / 0.9659 | 0.7692 | 0.9789 / 0.9286 | 432 / 48 / 3 / 85 | 1,560 |

The 568-record result excludes the three reduced-feature profile matches and is sensitivity evidence only; it does not replace the original 571-record primary test. Figure 9 reproduces the saved full-holdout confusion matrices at the reference and selected thresholds. The overlap neither proves identical customer identity nor establishes label leakage. The original split remains unchanged.

![Saved full-holdout confusion matrices at thresholds 0.500 and 0.215](figures/technical_report_holdout_confusions.png)

*Figure 9. Saved full-holdout confusion matrices: reference threshold 0.500 (left) and frozen threshold 0.215 (right).*

## 10. Decision-support application and architecture

The application has a React dashboard [6] and a Flask API [5]. The API loads the saved joblib pipeline and metadata, validates the approved ten-feature input contract, returns a model score and applies the frozen 0.215 decision threshold. The score is explicitly uncalibrated. The threshold simulator uses saved validation predictions and does not change the production threshold. Dashboard charts use saved aggregate experiment evidence. The application does not expose protected individual holdout records or labels; aggregate results are reported separately in this document.

The repository is [github.com/talahamadneh/ChurnGuard](https://github.com/talahamadneh/ChurnGuard). For a clean Windows setup, use the README sections **Reproduce Student 1 experiments on Windows** and **Run experiments and build artifacts** for environment and reproducibility commands, then **Start Flask and React** for the local application launch. The README documents the protected holdout command separately; it is not part of routine reproduction and must not be rerun without the stated authorization and protocol.

Figure 10 summarizes the project workflow. The locked holdout is opened only after the model and threshold have been frozen. The non-overlap analysis is supplementary and does not alter the primary split.

![ChurnGuard analysis and prediction workflow](figures/technical_report_workflow.png)

*Figure 10. Data-to-decision workflow and separation of development, final evaluation, and inference.*

Figures 11 and 12 show the Overview dashboard and Customer Prediction page. The lower-use synthetic example scored 1.000, above 0.215. The flag prompts human review and does not imply certain churn.

![Overview](figures/overview.png)

*Figure 11. Overview dashboard with aggregate results and the frozen operating point.*

![Synthetic prediction](figures/prediction.png)

*Figure 12. Customer Prediction after scoring the built-in lower-use synthetic profile.*

## 11. Limitations, ethics, and conclusion

The dataset is a single historical sample with no verified customer IDs, event timestamps, complaint severity, or formula for `customer_value`. The three shared reduced-feature profiles warrant transparent disclosure, not a claim about identity or leakage. The hypothetical cost ratio may not match operational retention economics. Synthetic missingness, noise, and distribution shifts do not substitute for external or prospective validation. Calibration did not improve Brier score; the score is not a dependable probability. Permutation importance is non-causal, and sparse subgroup results should not be interpreted as fairness guarantees. The paired complexity results describe these five development folds. Small differences between settings may reflect fold variability. The forest tree-count probe remains validation-only. The current dataset/split and saved-pipeline SHA256 values match those recorded in the final evaluation summary. Its metadata digest is explicitly historical, captured before a later freeze-digest field was added; the old bytes cannot be reconstructed from the current JSON and no separate immutable freeze manifest is retained. The system should support human prioritization, not automatically deny service, pricing, or eligibility.

The results support the Random Forest as a useful development candidate: it ranked first by tuned pooled OOF F1, and its frozen score threshold shifts decisions toward recall. Nested validation gives a more conservative estimate of the full selection procedure (mean F1 0.7704 and recall 0.9831) than the direct threshold-optimized OOF results. On the primary holdout, the preselected 0.215 threshold reduces the stated hypothetical cost by 480 NIS (23.30%) relative to 0.500 while increasing false positives. This demonstrates a measurable recall-cost trade-off, not guaranteed commercial savings. Practical value lies in consistent, reviewable prioritization and an integrated dashboard; deployment would require verified temporal features, real outreach costs, external validation, probability-calibration assessment, and monitored human oversight. The three-profile limitation and student authorization must remain disclosed; instructor approval and individual student contributions are not asserted here.

## References

1. UCI Machine Learning Repository. (2020). *Iranian Churn Dataset*. DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Dataset description and license: [UCI dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).
2. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
3. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010
4. Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature, 585*, 357-362. https://doi.org/10.1038/s41586-020-2649-2; see also [NumPy documentation](https://numpy.org/doc/).
5. Pallets Projects. *Flask documentation*. https://flask.palletsprojects.com/
6. Meta Open Source. *React documentation*. https://react.dev/
7. Scikit-learn Developers. *Model evaluation: Average precision and cross-validation documentation*. https://scikit-learn.org/stable/modules/model_evaluation.html
