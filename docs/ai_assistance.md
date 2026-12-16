# AI assistance and authorship

The supplied repository already contained commit 6798712, the dataset, problem definition, quality and split notebook, fixed partitions, environment configuration, initial class analysis and its plot. Local edits to notebooks 01 and 02 were present before this session. Their authorship and any previous AI use cannot be inferred from those files.

For the Student 1 scope, OpenAI Codex inspected the files and UCI documentation, checked counts, proposed the ten-input policy and training groups, extended 02, generated 03–07, implemented the Python modules including NumPy KNN, wrote tests and the runner, ran experiments and tests, examined discrepancies and generated figures, CSVs, summaries, documentation and the Arabic study guide. Codex updated setup and ignore rules. No independent student implementation, reproduction or review of these additions is claimed.

During the follow-up handover audit, Codex compared Git content hashes, added an explicit structural check of the ten eligible fields across partitions and CV folds, converted notebook 01 split and export cells to inactive Markdown, added a read-only check and regression test, prepared a separate verification environment and updated the documentation. The audit excluded holdout labels from analysis and generated no test predictions or performance metrics. The user separately reported seven passing local tests and a successful pip check.

Before submission each student should describe only personal work actually performed, record any subsequent edits and verification, and disclose AI use in accordance with course rules. Student 2 development and the joint report remain outstanding.

## Student 2 session disclosure

In this implementation session, Copilot SDK / Codex-style AI assistance inspected the repository, implemented training-only tuning and threshold modules, ran permitted experiments, serialized a validation-selected Random Forest pipeline, implemented Flask and React application code, added tests and prepared documentation. It did not read, predict, evaluate or expose holdout targets. The holdout protection remains unresolved for instructor review. No student individual contribution is claimed; students must independently review, verify and disclose their personal work.

Under explicit student authorization in a later session, the protected holdout script was used to evaluate the unchanged fixed split with the unchanged Random Forest and threshold 0.215. It also evaluated the 568-record feature-profile non-overlap subset. No tuning or holdout-driven threshold change occurred. Individual protected records are not exposed. This is student authorization, not a claim of instructor approval.
