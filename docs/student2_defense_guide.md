# Student 2 Defense Guide

## Modules

- `src/tuning.py`: bounded group-aware hyperparameter search.
- `src/threshold.py`: threshold metrics and hypothetical business cost.
- `src/model_store.py`: safe joblib pipeline loading and prediction contract.
- `src/inference_validation.py`: input ranges and types.
- `src/student2_analysis.py`: robustness, error and permutation functions.
- `backend/app.py`: REST API and holdout exclusion.
- `frontend/src/App.jsx`: dashboard and prediction interface.

## Key Questions

**Why is nested validation important?**

It separates inner hyperparameter and threshold decisions from outer-fold performance estimation.

**Why is Random Forest selected?**

It produced stronger direct validation F1 and recall than the alternatives. Final selection remains provisional because nested estimates and holdout protocol require review.

**Why is threshold 0.215?**

It is the cost-sensitive threshold found in out-of-fold development analysis. It is not an unbiased holdout threshold.

**Why is the score not calibrated?**

Sigmoid calibration increased Brier score from 0.0398 to 0.0434, so the system labels it as a model risk score.

**Why remain on validation metrics?**

The fixed holdout contains three reduced-profile overlaps and the protocol remains unresolved.

## Practical Exercises

1. Change Random Forest `n_estimators` and rerun `experiments/run_student2.py`.
2. Change the simulated threshold and explain the precision-recall-cost trade-off.
3. Change one customer input and trace it through React, Flask, validation, feature order and the pipeline.
4. Calculate 20 x FP + 200 x FN manually for a confusion matrix.
5. Explain why preprocessing must remain inside cross-validation folds.

### Exercise A: Change Random Forest complexity

- File: `src/tuning.py`
- Modify: add or change a value in `SEARCH_SPACES["Random Forest"]`.
- Run: `.\.venv\Scripts\python.exe experiments\run_student2.py`
- Predict: a small forest or excessive depth may reduce validation stability or increase the generalization gap.
- Observe: [student2_tuning_trials.csv](../results/tables/student2_tuning_trials.csv), [student2_model_selection.csv](../results/tables/student2_model_selection.csv).

### Exercise B: Change K in NumPy KNN

- File: `src/knn_scratch.py`
- Modify: instantiate `KNNScratch(k=...)` or call a local test.
- Run: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- Predict: smaller K follows local structure more closely; larger K can smooth rare churn patterns.
- Observe: `notebooks/05_knn_from_scratch.ipynb` and `knn_ties.csv`.

### Exercise C: Remove a feature

- File: `src/config.py`
- Modify only a local copied feature list or a sensitivity call; do not change the final artifact contract.
- Run: `experiments/run.py`
- Predict: remove seconds or frequency and re-explain distance/feature redundancy.
- Observe: changed scaling, feature selection and model metrics.

### Exercise D: Change scaling

- File: `src/preprocessing.py`
- Modify: `preprocessing(scale=False)` in a local pipeline.
- Run: Student 1 or Student 2 runner.
- Predict: KNN and SVM distance behavior should change strongly.
- Observe: [scaling_experiment.csv](../results/tables/scaling_experiment.csv).

### Exercise E: Change the threshold

- File: `src/threshold.py`
- Modify: call `threshold_metrics(y, scores, value)`.
- Run: use `threshold/simulate` or a Python expression.
- Predict: lower threshold raises recall and false positives; higher threshold reduces FP but can raise FN.
- Observe: confusion counts and cost in [student2_thresholds.csv](../results/tables/student2_thresholds.csv).

### Exercise F: Trace a prediction

- Frontend: `frontend/src/App.jsx`
- API: `backend/app.py`
- Validation: `src/inference_validation.py`
- Artifact: `src/model_store.py`
- Execute: submit the default form and inspect the JSON response.
- Explain: ordered ten-field DataFrame -> saved preprocessing -> Random Forest `predict_proba` -> compare score with 0.215 -> 0 or 1.
