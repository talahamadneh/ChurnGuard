# Student 1 report notes

> This file summarizes project evidence, not verified individual authorship. Each student must record personal work in the [contribution statement](contribution_statement_template.md) and review the [AI disclosure](ai_assistance.md).

## Population and quality

The source contains 3,150 rows with 13 predictors and a binary outcome. A read-only audit found zero missing cells, 300 repeated full records (9.52%), 314 repeated input rows and 14 groups with conflicting outcomes. Existing exact deduplication leaves 2,850 rows and 2,836 groups. The original fixed split has 2,279 development rows (79.96%) and 571 reserved (20.04%) with zero shared original group IDs. No IDs identify actual people. Dropping duplicates may also remove distinct customers with identical records.

## Evidence from training

[Class distribution](../results/plots/class_distribution.png) shows 1,923 retained and 356 churned (15.62% churn). [Category rates](../results/plots/category_rates.png) show 144/180 complaint rows churned versus 212/2,099 without complaints. [Class profiles](../results/tables/class_profiles.csv) show fewer mean calls for churners (30.50 vs 78.13) with similar failed calls. These comparisons cannot explain causes.

[Distributions](../results/plots/distributions.png) and [class boxplots](../results/plots/class_boxes.png) show asymmetric usage. [IQR fences](../results/tables/iqr.csv) flag 260 SMS, 171 tenure, 149 duration, 88 call frequency, 87 value, 68 distinct number and 45 failure observations. Flags overlap. High activity and short tenure are plausible, so no trimming. [Correlations](../results/plots/correlations.png) show duration and calls near .95, suggesting possible multicollinearity.

## Design and results

Age is a one-to-one recoding of age group. Keep the rank. Exclude status and calculated value pending timing and formula checks even though UCI describes historical inputs. Adding both increases logistic AUC from .9246 to .9330 but reduces F1 from .5815 to .5656. The remaining ten inputs yield 2,261 groups with 16 conflicting groups. Fold-local median and mode imputation allow missing values. Keep rank codes ordered, encode binary levels and standardize measurements for distance and regularized linear models.

[Baseline figure](../results/plots/baseline_model_comparison.png) and [full results](../results/tables/baseline_model_comparison.csv) report five-fold validation means and sample deviations. Counts below pool validation decisions.

|Initial model|Accuracy|Precision|Recall|F1|ROC-AUC|TN / FP / FN / TP|
|---|---:|---:|---:|---:|---:|---|
|Majority|.8438|0|0|0|.5000|1923 / 0 / 356 / 0|
|KNN|.9390|.8438|.7526|.7924|.9579|1872 / 51 / 88 / 268|
|Gaussian NB|.7297|.3577|.9156|.5143|.8877|1337 / 586 / 30 / 326|
|Decision Tree|.9329|.8098|.7469|.7753|.8770|1860 / 63 / 90 / 266|
|Random Forest|.9430|.8814|.7357|.7991|.9845|1887 / 36 / 94 / 262|
|Logistic Regression|.9000|.8306|.4491|.5815|.9246|1891 / 32 / 196 / 160|
|RBF SVM|.9013|.9043|.4099|.5625|.9486|1908 / 15 / 210 / 146|

[Scratch verification](../results/tables/knn_scratch_verification.csv) confirms identical labels with seven tied-neighborhood vote discrepancies (maximum .20). [Scaling](../results/plots/scaling_experiment.png) raises KNN and SVM F1 from .3197 and 0 to .7924 and .5625. [Selecting eight](../results/plots/feature_selection_experiment.png) lowers KNN and logistic F1 to .7296 and .5508. Keep both unsuccessful controls visible.

Data are from one company. Charge code 10 is undocumented and the observation cutoff cannot be independently audited. A separate [structural audit](handover_audit.md) found three shared ten-input profiles across the holdout boundary and zero in each CV split. The audit excluded holdout labels. These are initial comparisons, with no calibration or final selection. See the [log](experiment_log.md) and [AI disclosure](ai_assistance.md).
