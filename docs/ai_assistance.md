# ChurnGuard — AI Assistance and Academic Integrity

## 1. Overview

AI-assisted development tools, including ChatGPT, OpenAI Codex, and Copilot SDK-based assistance, were used during the development of ChurnGuard.

Their assistance covered technical guidance, code generation, debugging, machine learning experiments, application development, testing, documentation, and engineering verification.

This document records the scope of AI assistance and distinguishes AI-generated work from independently performed student activities.

## 2. Student 1 — Tala Hamadneh

### AI Assistance Scope

AI assistance contributed to the following activities:

- Repository and dataset inspection.
- Review of UCI dataset documentation.
- Dataset quality assessment.
- Feature exclusion and selection policy.
- Group-aware dataset splitting and leakage prevention.
- Exploratory Data Analysis.
- Preprocessing pipeline implementation.
- Baseline classification model implementation.
- NumPy-based KNN implementation from scratch.
- Scratch KNN verification against Scikit-learn.
- Scaling and feature selection experiments.
- Experiment execution and result analysis.
- Unit test implementation.
- Dataset and experiment documentation.
- Technical study and defense materials.

AI assistance also contributed to the handover audit, Git content verification, notebook protection, and dataset split regression checks.

The authorship of files and local changes that existed before the AI-assisted sessions cannot be established from repository contents alone.

## 3. Student 2 — Aya Jawabreh

### AI Assistance Scope

AI assistance contributed to the following activities:

- Hyperparameter optimization.
- Advanced model comparison.
- Random Forest model selection.
- Nested cross-validation.
- Decision threshold optimization.
- Cost-sensitive classification.
- Robustness experiments.
- Error analysis and feature importance.
- Model calibration assessment.
- Model serialization.
- Flask REST API implementation.
- React frontend implementation.
- Frontend and backend integration.
- Input validation and regression testing.
- Application debugging and interface improvements.
- Advanced experiment documentation.

The initial Student 2 development stage preserved the protected holdout dataset and did not evaluate its target labels.

## 4. Final Holdout Evaluation

The final holdout evaluation was performed under explicit student authorization after the model configuration and decision threshold had been selected.

The evaluation used:

- The unchanged fixed holdout dataset containing 571 records.
- The frozen Random Forest pipeline.
- The selected decision threshold of 0.215.
- A supplementary 568-record non-overlapping feature-profile subset.

No holdout-driven model tuning or threshold adjustment was performed.

The original 571-record holdout remains the primary evaluation dataset. The supplementary subset provides sensitivity analysis for the three overlapping reduced-feature profiles.

Only aggregate evaluation results are exposed through the application.

Student authorization is documented; instructor approval is not claimed.

## 5. Final Integration and Verification

AI assistance also contributed to:

- Final React and Flask interface improvements.
- Responsive design and chart layout corrections.
- Regression testing.
- Investigation of the validation decision-rule discrepancy at threshold 0.500.
- Documentation of the five exact prediction-score ties.
- Repository integration and Git-related guidance.
- Supplementary KNN and Decision Tree complexity experiments.
- Training and validation performance comparisons.
- Final integrity and consistency checks.

The supplementary complexity experiments were restricted to development data and did not modify the frozen production model or repeat the final holdout evaluation.

## 6. Technical Report and Documentation

AI assistance contributed to:

- Technical report organization and writing.
- Verification of reported claims against saved aggregate results.
- Generation of figures and tables.
- Experiment log updates.
- README improvements.
- Official requirements checklist preparation.
- Individual contribution statement organization.
- Defense preparation materials.
- PDF and DOCX report generation.

The final PDF was reviewed visually. Word pagination was not independently rendered and verified.

## 7. Reproducibility and Integrity

Dataset partitions, model artifacts, experimental outputs, and evaluation procedures are documented in the repository.

Recorded integrity checks support the consistency of the source dataset, fixed partitions, split metadata, and saved model pipeline.

However, the complete historical sequence of model metadata files cannot be independently reconstructed from the current repository. A complete, independently signed chain of custody is therefore not claimed.

Detailed integrity findings are available in:

- `docs/handover_audit.md`
- `docs/submission_integrity.sha256`
- `docs/experiment_log.md`
- `docs/ChurnGuard_Technical_Report.pdf`

## 8. Student Responsibilities

The agreed distribution of project responsibilities is:

- **Tala Hamadneh:** Student 1 — Data Engineering and Machine Learning Foundations.
- **Aya Jawabreh:** Student 2 — Model Optimization and Decision Support Application.

The detailed distribution is documented in `docs/contribution_statement_template.md`.

Each student is responsible for:

- Reviewing the implementation associated with her assigned project components.
- Understanding the underlying algorithms and methodology.
- Verifying experimental results.
- Understanding the limitations of the selected model.
- Reproducing relevant experiments.
- Explaining and modifying the implementation during the individual defense.
- Accurately disclosing personal contributions and AI assistance.

These responsibilities do not establish that independent reproduction or verification has already been completed.

## 9. Academic Integrity Statement

AI-generated code, experiments, and documentation are not presented as independently authored student work.

The use of AI assistance is disclosed transparently. Individual implementation, review, testing, and verification claims are limited to activities actually performed by each student.

Both students remain responsible for the submitted project, its technical accuracy, and their ability to explain and defend its implementation and results in accordance with course requirements.