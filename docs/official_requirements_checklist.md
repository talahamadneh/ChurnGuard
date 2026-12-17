# Official instructor requirements checklist

This checklist records the final integrated project evidence. The previous full-suite and build results are historical. The E11 supplement ran 75 development fits, 18 backend tests and 9 frontend tests, and exercised the live application.

## Mandatory academic requirements

| Requirement | Evidence | Verification | Status | Remaining action |
|---|---|---|---|---|
| Real binary dataset with at least 2,000 rows and 10 inputs | `data/Customer Churn.csv`, `docs/data_dictionary.md` | 3,150 source rows; 2,850 after exact deduplication; 10 approved predictors | VERIFIED | None |
| Fixed split and leakage prevention | `src/data_loader.py`, `src/preprocessing.py`, `docs/handover_audit.md` | Fixed 2,279/571 split; five group-aware folds; preprocessing is pipeline-contained | VERIFIED WITH DISCLOSED LIMITATION | Three shared reduced-feature profiles are disclosed; no instructor approval is claimed |
| EDA, data cleaning, target and feature understanding | Notebooks 01-03, `docs/data_dictionary.md`, `results/plots/` | Counts, missingness, duplicates, imbalance, distributions and feature timing documented | VERIFIED | None |
| Majority baseline and at least five classifier families | `src/model_factory.py`, Notebook 04, baseline and tuned result tables | Majority plus six classifier families | VERIFIED | None |
| KNN or Gini tree from scratch | `src/knn_scratch.py`, Notebook 05, `results/tables/knn_scratch_verification.csv` | 100% class agreement with scikit-learn on 2,279 rows; included in final 26-test Python suite | VERIFIED | Students must independently understand and defend the implementation |
| Raw versus scaled comparison | Notebook 06, `results/tables/scaling_experiment.csv`, plot | Paired fold results for KNN and RBF SVM | VERIFIED | None |
| Feature selection comparison | Notebook 07, `results/tables/feature_selection_experiment.csv` | Fold-local ANOVA KBest, 10 versus 8 features | VERIFIED | None |
| Hyperparameter tuning, complexity, under/overfitting and learning curves | `src/tuning.py`, `results/tables/student2_tuning_trials.csv`, `student2_complexity.csv`, `student2_learning_curve.csv`, `experiments/complexity.py`, `complexity_folds.csv`, `complexity_summary.csv` | Forest learning curve plus 75 paired fold rows across 15 KNN/tree settings. All 150 means and sample SDs checked against the folds. See Table 9 and Figures 5–6. | VERIFIED | None |
| Threshold selection and hypothetical business costs | `src/threshold.py`, `results/tables/student2_thresholds.csv`, `docs/experiment_log.md` | Tie-rule discrepancy recalculated and documented; FP=20 NIS, FN=200 NIS | VERIFIED | None |
| Nested group-aware validation | `experiments/run_student2.py`, `results/tables/student2_nested_validation.csv` | Five outer folds; inner tuning/threshold selection separated from each outer test fold | VERIFIED | None |
| Robustness, missingness, noise and synthetic shifts | `src/student2_analysis.py`, robustness tables | Fold validation only; repeats and summed-cost aggregation documented | VERIFIED WITH LIMITATION | Synthetic stress tests are not deployment-shift evidence |
| Calibration, error analysis and feature importance | Calibration, subgroup and permutation result tables | Brier scores, subgroup sample sizes, fold-local importance and non-causal limitation documented | VERIFIED WITH LIMITATION | No probability-calibration or fairness guarantee |
| React/Flask decision-support application | `frontend/`, `backend/`, saved model and metadata | Eight pages; functional manual checks and API/model checks completed | VERIFIED | None |
| Responsive UI and application checks | Final UI verification record | Manual checks at seven viewport widths | VERIFIED | None |
| Python tests, frontend tests, lint and production build | Final project verification record | 26 Python tests and 9 frontend tests passed; ESLint and production build succeeded | VERIFIED | Existing non-blocking warnings are listed below |
| Dependency health | Final project verification record | `pip check` succeeded | VERIFIED | None |
| SHA256 integrity evidence | `results/tables/student2_final_holdout_summary.json`, `docs/handover_audit.md` | Current dataset/split and pipeline hashes match saved summary values; metadata hash is a documented historical snapshot and cannot be reconstructed from current JSON | VERIFIED WITH HISTORICAL LIMITATION | No standalone immutable pre-evaluation freeze manifest is available |
| Technical report with 6-10 formatted pages | `docs/ChurnGuard_Technical_Report.md`, DOCX and PDF exports | 10 PDF pages visually reviewed, 13 tables, 12 figures including two live screenshots, seven references | VERIFIED | Students review the final content and course disclosures |
| Experiment log, including unsuccessful/negative findings | `docs/experiment_log.md` | Raw KNN/SVM, selection, calibration and threshold evidence retained | VERIFIED | Add later student-run trials if any |
| Individual contribution statement | `docs/contribution_statement_template.md` | Roster supplied. Personal statements pending | PENDING STUDENT COMPLETION | Each student records actual work and signs |
| Individual defense | Student preparation | Not independently verified | PENDING | Each student must demonstrate understanding |
| Final holdout evaluation | Guarded script and aggregate holdout tables | Completed once under documented student authorization; threshold was not retuned | VERIFIED WITH AUTHORIZATION LIMITATION | Do not claim instructor approval; disclose three overlaps |
| Final Git integration | Git history | Merge commit `d5dd299`; synchronized clean `main` before this documentation-only work | VERIFIED | Review and stage only the intended documentation deliverables |

## Holdout and authorship status

The full 571-record holdout is primary. The 568-record non-overlap subset is supplementary sensitivity evidence. The three shared reduced-feature profiles are not proof of identical customer identity or label leakage. The saved evaluation metadata records student authorization and explicitly records that instructor approval is not claimed. Individual student contributions, signatures, and defense readiness remain unverified and must be completed by the students.

## Existing non-blocking warnings

- Python test output included a Joblib/NumPy deprecation warning; tests passed.
- The frontend production build emitted a bundle chunk-size warning above 500 kB; the build succeeded.
- No warning is represented as a test failure or as a scientific result.
