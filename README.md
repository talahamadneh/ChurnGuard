# ChurnGuard

A Machine Learning Decision Support System for Telecom Customer Churn Prediction and Retention

Data Mining & Machine Learning · Computer Engineering · An-Najah National University

The eventual system will help telecom teams prioritize retention contacts. Predict month-12 churn (1) versus retention (0) from the first nine months of [UCI Iranian Churn](https://doi.org/10.24432/C5JW3Z) (2020, CC BY 4.0). See the [problem definition](docs/problem_definition.md) and [dictionary](docs/data_dictionary.md).

## Reproduce Student 1 experiments on Windows

Use the existing virtual environment. For a fresh checkout with Python 3.12.8, run `py -3.12 -m venv .venv` once at the repository root. The requirements pin the tested environment's direct analysis packages. The existing environment already has them.

~~~powershell
Set-Location 'D:\OneDrive\Desktop\ChurnGuard'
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
- results/tables/ holds means, sample SDs, confusion counts and fold records. results/plots/ holds 300 DPI PNGs. app/ and models/ are reserved for later work.
- docs/ contains the [summary](docs/student1_summary.md), [experiment log](docs/experiment_log.md), [Arabic defense guide](docs/student1_defense_guide.md), [AI disclosure](docs/ai_assistance.md) and [handover](docs/student2_handover.md).

## Development boundary

The [handover audit](docs/handover_audit.md) found **three shared ten-input profiles** between training and holdout, and zero in each CV split. Keep the fixed files unchanged. Resolve the evaluation protocol before final testing. The optional structural check runs separately via `.\.venv\Scripts\python.exe experiments\audit_split.py` from the Git checkout.

The hypothetical costs are FP = 20 NIS and FN = 200 NIS. Total cost in NIS is 20 × FP + 200 × FN.

Use only processed/train.csv. Never pass churn or group_id to a model. Keep identical ten-input profiles together using the shared five folds, seed 42. Fit all learned transformations inside each training fold. The results describe validation only. Student 2 owns tuning, generalization analysis, model and threshold decisions, cost and robustness work, the single locked holdout evaluation, model export and application. Both students should review the code and complete the report, contribution statement and disclosure.
