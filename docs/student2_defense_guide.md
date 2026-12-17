# Student 2 Defense Guide

## Final status (supersedes earlier pending-status wording)

The tuned Random Forest remains frozen at 100 estimators, unrestricted depth, `max_features=0.7`, `min_samples_leaf=1`, `class_weight="balanced"`, and threshold 0.215. The nested five-fold audit is complete: mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839, Average Precision 0.9161, mean cost 1,052 NIS, and mean inner threshold 0.213.

The student-authorized final holdout evaluation is complete. The 571-record full holdout is primary; the 568-record non-overlap subset is supplementary. At threshold 0.215 the full holdout cost was 1,580 NIS versus 2,060 NIS at 0.500, a 480 NIS (23.30%) reduction. This is not instructor approval. The three reduced-feature overlaps remain disclosed.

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

It had the highest tuned pooled OOF F1 (0.8494) at the 0.500 reference rule and was selected by the F1-first comparison. Its recall was 0.8792, but SVM (0.9382), Gaussian Naive Bayes (0.9101), and Logistic Regression (0.8764) were higher. SVM also had lower cost at 0.500. These are model-selection results, not an unbiased estimate of the full tuning procedure; report the nested outer-fold estimate separately.

**Why is threshold 0.215?**

It was chosen using development OOF scores and the hypothetical cost `20 x FP + 200 x FN`. At explicit `score >= 0.215`, the pooled OOF result was 197 FP, 9 FN and 5,740 NIS. The threshold was frozen before the holdout evaluation and was not changed using holdout results.

**Why do the two 0.500 validation summaries differ?**

The model-selection table uses estimator `predict()`; the threshold simulator uses `score >= threshold`. Five saved scores equal exactly 0.500 (four retained and one churned). `predict()` assigns exact class-score ties to class 0, while `>=` assigns all five to class 1. Therefore the respective pooled OOF results are 68 FP / 43 FN / 9,960 NIS versus 72 FP / 42 FN / 9,840 NIS. Keep the decision rules and labels distinct.

**Why is the score not calibrated?**

Sigmoid calibration increased Brier score from 0.0398 to 0.0434, so the system labels it as a model risk score.

**How should the final evaluation be described?**

Report the 571-record holdout as primary and the 568-record non-overlap subset as supplementary sensitivity evidence. Do not describe the subset as a replacement split. State that evaluation was student-authorized and do not claim instructor approval. Do not expose individual protected records or labels.

The score is uncalibrated: sigmoid calibration increased Brier score from 0.0398 to 0.0434. Describe it as a model risk score, not a dependable probability.

## Practical Exercises

These are optional learning exercises, not instructions to alter the frozen submission. Use a disposable copy or worktree, keep generated outputs separate, and do not rerun the protected holdout evaluation.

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

## E11 supplement · Explain the gap

K = 1 has the largest KNN F1 gap (0.1537) but also the highest validation F1 (0.8232). A point can vote for itself during training. At K = 50, broad neighbourhoods obscure local patterns (training/validation F1 of 0.5733/0.5643). Depth 1 also underfits (0.5372/0.5355). Depth 15 gives the highest observed tree validation F1 (0.7950). Removing the limit raises training F1 from 0.9759 to 0.9780 while validation F1 slips to 0.7881. The gap of 0.1899 suggests overfitting, but the decline is small relative to the fold SDs of 0.0552 and 0.0635.

Explain why averaging five F1 scores differs from calculating F1 after pooling predictions. Table 9 uses equal fold weights and class-1 scores ≥ 0.500. The forest threshold remains 0.215. Review the [fold rows](../results/tables/complexity_folds.csv) and [reproduction instructions](experiment_log.md) without rerunning the holdout.
