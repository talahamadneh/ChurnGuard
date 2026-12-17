# ChurnGuard — Individual Contribution Statement

**University:** An-Najah National University  
**Department:** Computer Engineering  
**Course:** Data Mining and Machine Learning  
**Instructor:** Dr. Bashar Tahayneh  
**Academic Year:** 2026–2027

---

## 1. Project Team

### Student 1

- **Name:** Tala Hamadneh
- **Student ID:** 12217249
- **Role:** Data Engineering and Machine Learning Foundations

### Student 2

- **Name:** Aya Jawabreh
- **Student ID:** 12217250
- **Role:** Model Optimization and Decision Support Application

The project was divided into two complementary parts covering the complete machine learning workflow.

---

## 2. Student 1 — Tala Hamadneh

### 2.1 Data Understanding and Preparation

- Problem definition and dataset understanding.
- Dataset quality assessment.
- Missing-value and duplicate analysis.
- Outlier and class imbalance analysis.
- Dataset cleaning and preparation.
- Exploratory Data Analysis (EDA).
- Group-aware dataset splitting.
- Data leakage prevention.

### 2.2 Preprocessing and Feature Engineering

- Data preprocessing pipeline.
- Missing-value handling.
- Feature encoding.
- Feature scaling.
- Feature exclusion and selection.
- Dataset feature documentation.

### 2.3 Machine Learning Models

- Majority-class baseline implementation.
- K-Nearest Neighbors (KNN).
- Gaussian Naive Bayes.
- Decision Tree.
- Random Forest.
- Logistic Regression.
- Support Vector Machine (SVM).
- Baseline model comparison and evaluation.

### 2.4 Controlled Experiments

- KNN implementation from scratch using NumPy.
- Scratch KNN verification against Scikit-learn.
- Raw versus scaled feature comparison.
- All-features versus selected-features comparison.
- Experimental result interpretation.

### 2.5 Main Associated Files

**Notebooks**

- `01_data_understanding.ipynb`
- `02_exploratory_data_analysis.ipynb`
- `03_preprocessing.ipynb`
- `04_baseline_model_comparison.ipynb`
- `05_knn_from_scratch.ipynb`
- `06_scaling_experiment.ipynb`
- `07_feature_selection_experiment.ipynb`

**Source Code**

- `src/data_loader.py`
- `src/preprocessing.py`
- `src/model_factory.py`
- `src/knn_scratch.py`
- `src/evaluation.py`

**Experiments and Testing**

- `experiments/run.py`
- `experiments/audit_split.py`
- `tests/test_student1.py`

**Documentation**

- `docs/data_dictionary.md`
- `docs/student1_summary.md`



### 2.6 Personal Contribution and Verification

Tala was responsible for coordinating the Student 1 development scope, including dataset preparation, preprocessing, baseline model comparison, scratch KNN, and controlled experiments, with disclosed AI assistance.

Her personally reported activities included:

- Setting up the project environment and installing dependencies.
- Executing Python unit tests and checking their results.
- Managing Git commits and repository updates.
- Reviewing project documentation and final submission materials.
- Cloning the final repository into a separate directory.
- Running the final Python test suite and confirming that all 26 tests passed.

AI-assisted implementation and experiment generation are disclosed in `docs/ai_assistance.md`.

---


## 3. Student 2 — Aya Jawabreh

### 3.1 Model Optimization

- Hyperparameter optimization.
- Advanced model comparison.
- Final model selection.
- Group-aware nested cross-validation.
- Underfitting and overfitting analysis.
- Model complexity analysis.
- Learning curve experiments.

### 3.2 Advanced Model Evaluation

- Precision, recall, and F1-score analysis.
- ROC-AUC and confusion matrix evaluation.
- Decision threshold optimization.
- Cost-sensitive classification.
- Robustness testing.
- Missing-value and noise experiments.
- Distribution change experiments.
- Error analysis and failure-case investigation.
- Feature importance analysis.
- Model calibration assessment.
- Final protected holdout evaluation.

### 3.3 Backend Development

- Flask REST API.
- Model serialization and loading.
- Prediction inference pipeline.
- Customer input validation.
- Prediction endpoint integration.
- Backend functionality testing.

### 3.4 Frontend Development

- React dashboard.
- Customer prediction interface.
- Model performance visualization.
- Experiments visualization.
- Decision and cost analysis interface.
- Robustness and explainability interface.
- Dataset explorer.
- Responsive application design.
- Frontend and backend integration.
- Application regression testing.

### 3.5 Main Associated Files

**Source Code**

- `src/tuning.py`
- `src/threshold.py`
- `src/model_store.py`
- `src/inference_validation.py`

**Experiments and Testing**

- `experiments/run_student2.py`
- `experiments/evaluate_holdout.py`
- `tests/test_student2.py`

**Model Artifacts**

- `artifacts/churn_pipeline.joblib`
- `artifacts/model_metadata.json`

**Backend**

- `backend/app.py`

**Frontend**

- `frontend/src/App.jsx`
- `frontend/src/App.css`
- `frontend/src/index.css`
- `frontend/src/App.test.jsx`

**Documentation**

- `docs/final_model_selection.md`


### 3.6 Personal Contribution and Verification

Aya was responsible for the Student 2 development scope, covering model optimization, advanced evaluation, cost-sensitive decision-making, robustness analysis, and full-stack application development.

Her contributions, completed with disclosed AI assistance, included:

- Conducting hyperparameter optimization and comparing advanced machine learning models.
- Analyzing model performance and selecting the final Random Forest classifier.
- Evaluating decision thresholds and classification costs.
- Conducting robustness, error analysis, and model complexity experiments.
- Integrating the trained machine learning model with the Flask backend and React frontend.
- Developing and reviewing the decision support application.
- Testing application functionality and reviewing prediction results.
- Reviewing experimental results and final holdout evaluation.
- Contributing to technical documentation and final project integration.

These contributions were completed with disclosed AI assistance. Further details regarding the use of AI tools are documented in `docs/ai_assistance.md`.

---

## 4. Shared Project Scope

The shared project scope and final integration stage include:

- Project planning and task distribution.
- Integration of both project parts.
- Review of experimental results.
- Supplementary KNN and Decision Tree complexity experiments.
- Technical report preparation and organization.
- Final application verification.
- GitHub repository organization.
- Version control and final project integration.
- Review of official course requirements.
- Documentation of project limitations.
- Preparation of final submission materials.
- Presentation and individual defense preparation.

---

## 5. AI Assistance and Academic Integrity

ChatGPT and Codex were used to assist with technical guidance, implementation, debugging, machine learning experiments, application development, testing, and documentation.

AI-generated implementations are not claimed as independently authored work.

Each student is responsible for understanding, reviewing, and explaining the components associated with her assigned project responsibilities.

This statement documents the agreed distribution of responsibilities. Individual implementation and verification claims are limited to activities actually performed by each student.

Further details are documented in `docs/ai_assistance.md`.

---

## 6. Project Repository

- **Project Name:** ChurnGuard
- **GitHub Repository:** https://github.com/talahamadneh/ChurnGuard
- **Main Branch:** main