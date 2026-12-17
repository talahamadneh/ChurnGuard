# Student 2 handover

> Historical handover written before the Student 2 implementation. Statements below that say no estimator, threshold, application, or holdout score existed, and instructions to resolve the evaluation protocol, describe that earlier state. The final model, application, nested validation, and student-authorized holdout evaluation are now complete. See the [technical report](ChurnGuard_Technical_Report.md), [final model selection](final_model_selection.md), and [official checklist](official_requirements_checklist.md) for current status. Student contributions remain for the students to document; instructor approval is not claimed.

## Start here

Student 1 development artifacts are ready for review. This is a training-only comparison. No final estimator, threshold, application or holdout score exists. Use the existing Windows environment (Python 3.12.8). To create a missing environment run `py -3.12 -m venv .venv` at the project root first.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe experiments\run.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

The runner refreshes experiment files. Keep new experiments in distinct files. See [README](../README.md) for interactive use. Notebook 01 now archives split creation and export in Markdown. Keep it outside development.

## Data and interface

The original 3,150 rows became 2,850 after removing exact duplicates. Existing processed files are immutable. Original five-way shuffled stratified group split, seed 42, first fold reserved 571 and left 2,279 for development. No original group crosses that boundary. The [structural audit](handover_audit.md) found three shared ten-input profiles, each once per side. None cross a CV boundary. Resolve the evaluation protocol with the project owner before final testing. Do not change the split, remove rows or use held-out inputs to guide development.

~~~python
from src.data_loader import load_train, folds
from src.preprocessing import preprocessing
from src.model_factory import models
from src.evaluation import evaluate, report
from sklearn.pipeline import Pipeline

X, y, groups = load_train()
splits = list(folds(y, groups))
pipe = Pipeline([("prep", preprocessing(scale=True, k=None)),
                 ("model", models()["KNN"])])
# Example to reproduce the five KNN rows without writing new files
rows = evaluate("KNN", models()["KNN"], "initial", scale=True)
~~~

Use splits as the CV iterable on X and y in the original order. Recompute within any smaller training partition using aligned rows. The groups returned merge equal ten-field profiles and keep each stored group intact. Do not use group IDs or labels in X. Reuse these folds for paired controls. Further feature removal may create additional indistinguishable points. A fold-specific selector must stay inside the pipeline. Never fit a global transform or selector before CV.

- load_train(extra=...) and preprocessing(extra=...) accept status and customer_value for matched sensitivity runs. Default input order is in src/config.py. Age is a redundant code.
- preprocessing(scale=False) leaves six measurements unscaled. Ranks are mode-filled, binary levels mode-filled and encoded, measurements median-filled. k=8 selects eight transformed columns. Unknown binary levels can collapse into the reference category. Validate inputs separately.
- models() creates fresh estimators. Keys appear below. evaluate returns per-fold labels for features, counts and metrics with positive class 1. report(list_of_frames, stem) writes summary and fold CSVs. AUC uses decision scores when possible. Undefined positive precision and F1 use zero. The current evaluation helper does not export threshold-ready validation scores.

## Validation evidence

|Initial model|Accuracy|Precision|Recall|F1|ROC-AUC|TN / FP / FN / TP|
|---|---:|---:|---:|---:|---:|---|
|Majority|.8438|0|0|0|.5000|1923 / 0 / 356 / 0|
|KNN|.9390|.8438|.7526|.7924|.9579|1872 / 51 / 88 / 268|
|Gaussian NB|.7297|.3577|.9156|.5143|.8877|1337 / 586 / 30 / 326|
|Decision Tree|.9329|.8098|.7469|.7753|.8770|1860 / 63 / 90 / 266|
|Random Forest|.9430|.8814|.7357|.7991|.9845|1887 / 36 / 94 / 262|
|Logistic Regression|.9000|.8306|.4491|.5815|.9246|1891 / 32 / 196 / 160|
|SVM|.9013|.9043|.4099|.5625|.9486|1908 / 15 / 210 / 146|

See [mean and SD](../results/tables/baseline_model_comparison.csv). KNN and SVM F1 improve with scaling (.3197 to .7924 and 0 to .5625). Selecting eight lowers KNN and logistic F1 (.7296 and .5508), though logistic precision increases. NumPy KNN matches all 2,279 classes, pooled accuracy .939008, with seven vote differences up to .20 from tied distances. These votes and SVM margins are uncalibrated. See [log](experiment_log.md).

## Work remaining in order

1. Resolve operational availability, particularly status and value, and investigate charge code 10. Retain the ten-input reference for comparison. UCI describes month 9 inputs and month 12 churn. There are no event timestamps or verified customer identities.
2. Tune candidates with group-aware CV. Compare training and validation performance for underfitting and overfitting. Record all trials, failures and decisions.
3. Check missing values, noise, distribution shift and failure cases on development data. Choose the model and decision rule with validation scores. Use hypothetical cost 20 FP + 200 FN in NIS. Document score meaning and avoid optimistic reuse of validation estimates.
4. Freeze features, preprocessing, settings and threshold before final fitting. Save the complete fitted pipeline and decision settings. Use the untouched holdout once for final metrics, cost, confusion matrices and ROC curves. Do not adapt the model after looking at holdout outcomes.
5. Develop Streamlit or Flask with input validation and honest score interpretation. Add dependencies when chosen. Jointly complete the 6–10 page report, individual contribution statements, AI disclosure and defense preparation.
