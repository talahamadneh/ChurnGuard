# ChurnGuard

A Machine Learning Decision Support System for Telecom Customer Churn Prediction and Retention

Data Mining & Machine Learning · Computer Engineering · An-Najah National University

ChurnGuard is a React and Flask decision-support prototype that helps telecom teams prioritize retention contacts. It predicts month-12 churn (1) versus retention (0) from the first nine months of [UCI Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020, CC BY 4.0). It is an academic prototype, not a deployed operator service. See the [problem definition](docs/problem_definition.md) and [dictionary](docs/data_dictionary.md).

## Reproduce Student 1 experiments on Windows

Use the existing virtual environment. For a fresh checkout with Python 3.12.8, run `py -3.12 -m venv .venv` once at the repository root. The requirements pin the tested environment's direct analysis packages. The existing environment already has them.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe experiments\run.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

To inspect interactively run `.\.venv\Scripts\python.exe -m notebook` from the root and use the environment's Python kernel with each notebook's working directory set to notebooks/. The runner executes from that directory, replacing generated outputs, preserving the first eight cells of 02 and diverting its existing PNG write to memory. The original plot is tracked. Reruns may change execution metadata.

## Repository and order

- data/ contains the original CSV and fixed processed split with metadata. Notebook 01 archives split creation and export as Markdown. Its final executable cell checks file presence and reads metadata only. Development starts at 02.
- notebooks/02 extends class analysis with training EDA, timing checks and sensitivity. 03 demonstrates preprocessing. 04 compares majority and six initial models. 05 verifies NumPy KNN. 06 varies scaling. 07 varies feature selection.
- src/ contains shared settings, loading, grouping, transformations, models, scoring, plots and NumPy KNN. experiments/run.py automates 02–07. tests/ uses unittest.
- results/tables/ holds means, sample SDs, confusion counts and fold records. results/plots/ holds saved experimental plots. `artifacts/` contains the frozen pipeline and metadata; `backend/` and `frontend/` contain the Flask API and React application.
- docs/ contains the [summary](docs/student1_summary.md), [experiment log](docs/experiment_log.md), [Arabic defense guide](docs/student1_defense_guide.md), [AI disclosure](docs/ai_assistance.md) and [handover](docs/student2_handover.md).

## Development boundary

The [handover audit](docs/handover_audit.md) found **three shared ten-input profiles** between training and holdout, and zero in each CV split. The original split was preserved and the final results report both the complete holdout and a supplementary 568-row non-overlap subset. The optional structural check runs separately via `.\.venv\Scripts\python.exe experiments\audit_split.py` from the Git checkout.

The hypothetical costs are FP = 20 NIS and FN = 200 NIS. Total cost in NIS is 20 × FP + 200 × FN.

Use only processed/train.csv for development. Never pass churn or group_id to a model. Keep identical ten-input profiles together using the shared five folds, seed 42. Fit all learned transformations inside each training fold. The repository contains tuning, generalization, threshold, cost, robustness, holdout-evaluation, model-export and application implementations. Code presence does not establish an individual student's contribution. Both students should review the work and complete the report, contribution statement and disclosure based on what they personally verified.

## Selected model and final evaluation

The selected model is a Random Forest with 100 estimators, unrestricted depth, `max_features=0.7`, `min_samples_leaf=1`, and `class_weight="balanced"`. The frozen decision threshold is 0.215. At the 0.500 reference rule, the tuned-model table uses estimator `predict()` and reports pooled OOF F1 0.8494, recall 0.8792, ROC-AUC 0.9824, Average Precision (AP) 0.9095 and hypothetical cost 9,960 NIS. The threshold simulator instead uses `score >= threshold`: at 0.500 it reports F1 0.8464, recall 0.8820 and cost 9,840 NIS; at 0.215 it reports F1 0.7711, recall 0.9747 and cost 5,740 NIS. Five saved OOF scores equal exactly 0.500 (four retained and one churned), so the two 0.500 confusion matrices legitimately differ. These pooled OOF figures are development evidence, not independent estimates of the selection procedure.

The separate nested group-aware validation reported mean outer-fold F1 0.7704, recall 0.9831, ROC-AUC 0.9839 and AP 0.9161, with mean outer cost 1,052 NIS. The full 571-record holdout remains the primary final evaluation. At the preselected 0.215 threshold it produced cost 1,580 NIS versus 2,060 NIS at 0.500, a reduction of 480 NIS (23.30%). The 568-record non-overlap subset is supplementary sensitivity evidence. The holdout was evaluated once under student authorization; instructor approval is not claimed.

The fixed split is unchanged and its three shared reduced-feature profiles are documented; the matches do not establish identical customer identity or label leakage. The application does not expose protected individual holdout records or labels.

### Run experiments and build artifacts

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments\run_student2.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
~~~

### Start Flask and React

~~~powershell
# Terminal 1
.\.venv\Scripts\python.exe -m backend.app

# Terminal 2
cd frontend
npm install
npm run dev
~~~

Open `http://localhost:5173`. The backend listens at `http://127.0.0.1:5000`.

### Protected holdout evaluation

~~~powershell
.\.venv\Scripts\python.exe experiments\evaluate_holdout.py --student-authorized-preserve-split --evaluate-holdout
~~~

The script requires both `--student-authorized-preserve-split` and `--evaluate-holdout`. The authorized final evaluation has already been completed and is documented in the saved aggregate results. Do not rerun it as part of routine development. Any future evaluation requires the documented authorization and protocol; the script does not tune or expose individual records.

## Supplementary development experiment and submission files

Run `python -m experiments.complexity` from the repository root with the dependencies in `requirements.txt`. This standalone command reads only `data/processed/train.csv` and replaces only `results/tables/complexity_folds.csv`, `results/tables/complexity_summary.csv`, `results/plots/complexity_knn.png` and `results/plots/complexity_tree.png`. No model build or holdout command is needed. See the [experiment log](docs/experiment_log.md) for the decision rule and interpretation.

[Submission PDF](docs/ChurnGuard_Technical_Report.pdf) · [Editable report](docs/ChurnGuard_Technical_Report.docx) · [Markdown](docs/ChurnGuard_Technical_Report.md)
