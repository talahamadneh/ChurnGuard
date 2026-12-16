# Official instructor requirements checklist

## Mandatory academic requirements

| Requirement | Evidence | Verification | Status | Remaining action |
|---|---|---|---|---|
| Real binary dataset with at least 2,000 records and 10 input features | `data/Customer Churn.csv`, `docs/data_dictionary.md` | Counts and split audit | VERIFIED COMPLETE | Holdout protocol decision |
| Fixed split and leakage prevention | `src/data_loader.py`, `src/preprocessing.py` | 5 fold structural audit and tests | VERIFIED COMPLETE | Document resolved overlap policy |
| Majority baseline | Notebook 04, baseline CSV | Pooled test and fold checks | VERIFIED COMPLETE | None |
| At least five classifier families | `src/model_factory.py`, Notebook 04, Student 2 tuning | Six families represented | VERIFIED COMPLETE | None |
| KNN or Gini tree from scratch | `src/knn_scratch.py`, Notebook 05 | Scratch vs library and 19 Python tests | VERIFIED COMPLETE | Student must reproduce manually |
| Flask/Streamlit unseen-input interface | `backend/app.py`, `frontend/src/App.jsx` | Browser and API smoke tests | VERIFIED COMPLETE | None |
| Raw versus scaled comparison | Notebook 06, scaling CSV/plot | Fold-paired results | VERIFIED COMPLETE | None |
| Feature selection comparison | Notebook 07, selection CSV/plot | Fold-contained ANOVA KBest | VERIFIED COMPLETE | None |
| Cross-validation tuning and complexity | `src/tuning.py`, complexity and learning tables | Runner and nested audit | VERIFIED COMPLETE | None |
| Precision, recall, F1, ROC-AUC and confusion matrix | Student 1 and Student 2 results | Recalculation from saved predictions | VERIFIED COMPLETE | Holdout pending |
| Validation threshold and business cost | `src/threshold.py`, threshold CSV | Saved prediction recalculation | VERIFIED COMPLETE | None |
| Missing values, noise and distribution shifts | `src/student2_analysis.py`, robustness CSV | Fold-local synthetic experiments | VERIFIED COMPLETE | Student interpretation review |
| Error and failure-case analysis | `student2_error_subgroups.csv`, borderline CSV | Actual grouped and borderline records | VERIFIED COMPLETE | Broader case narrative review |
| Technical report 6–10 pages | `docs/technical_report.md` | Markdown structure complete; page format pending tool | PARTIALLY COMPLETE | Format and verify page count |
| Experiment log with unsuccessful trials | `docs/experiment_log.md` | Raw KNN/SVM, feature subset and calibration logs | VERIFIED COMPLETE | Add any later failed run |
| Individual contribution statement | `docs/contribution_statement_template.md` | Template only | PENDING STUDENT REVIEW | Both students complete and sign |
| Git history and reproducible source | Git status, README, package lock | Tests and build | VERIFIED COMPLETE | Final student commit |
| Final holdout evaluation | guarded script and final holdout tables | Student-authorized evaluation verified; no tuning | VERIFIED COMPLETE / STUDENT AUTHORIZATION | Instructor approval claim remains separate |

## Optional supporting work

Calibration, permutation importance, complexity plots, learning curves and a calibrated pipeline are included. Calibration is retained as an audit artifact but is not used for the production decision.
