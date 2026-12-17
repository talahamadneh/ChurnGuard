# Student 1 handover audit · 14 December 2026

**Historical recommendation at the time of this audit: continue development on training folds and resolve the holdout protocol before final evaluation.**

> **Historical status note:** This audit predates the later student-authorized final holdout evaluation. Its structural findings about the fixed split and three reduced-feature overlaps remain evidence; its recommendation to resolve the protocol before evaluation describes the earlier state. The later evaluation and its authorization limitations are recorded in the [technical report](ChurnGuard_Technical_Report.md). Instructor approval is not claimed.

## Fixed data and profile overlap

The working tree matches revision 6798712 for Customer Churn.csv, train.csv, test.csv and split_metadata.json. Git stores LF and the Windows checkout uses CRLF. Git-normalized blob hashes match for all four, as verified by experiments/audit_split.py. No partition was generated or edited. Git hashes file contents as opaque bytes. The structural comparison selects only the ten eligible columns from the holdout and never loads its target into the analysis.

|Boundary|Distinct profiles on each side|Shared profiles|Affected rows on each side|
|---|---:|---:|---:|
|Train / holdout|2,261 / 568|3|3 / 3|
|CV 1|1,809 / 452|0|0 / 0|
|CV 2|1,810 / 451|0|0 / 0|
|CV 3|1,808 / 453|0|0 / 0|
|CV 4|1,808 / 453|0|0 / 0|
|CV 5|1,809 / 452|0|0 / 0|

The original 13-input group identifiers are disjoint. Removing age, status and customer_value makes three pairs indistinguishable to a model using the ten inputs. This affects 3/571 holdout rows (0.53%). Equality does not establish shared customer identity, target agreement or the direction of any performance effect. This check covers the ten raw eligible fields only. A smaller learned subset can introduce additional ties.

**Recommendation.** Keep the fixed files and training-only development unchanged. Before accessing holdout labels, agree with the instructor whether the objective requires generalization to unseen ten-input profiles. If it does, request explicit approval to version a new fixed split grouped on those ten fields, archive the original and repeat development from scratch. Document that prior development already used the original training partition. If the original holdout must remain fixed, disclose the three overlaps and avoid claiming full ten-field group separation. Do not silently drop cases or use overlap to pick features. No changes, scoring or threshold decisions were made.

## Scope and evidence

- Notebooks 02–07 contain executed outputs without errors. All seven notebooks validate against the notebook schema. The initial quality audit, dictionary, training EDA, missingness, outliers, imbalance, group CV, fold-local transformations and selection, majority and six models, NumPy KNN verification and paired experiments are covered. The [log](experiment_log.md) records poor trials as well as gains.
- Recomputed means, sample SDs and summed confusion counts from 95 saved fold records across 19 configurations. Each configuration covers 2,279 validation rows. No model comparison was rerun against the holdout.
- Notebook 01 now preserves the historical split, distribution and export code as Markdown. Its final executable cell checks presence and reads metadata only. The regression test uses synthetic files. The audit helper is independent of training and the notebook runner.
- Hypothetical FP = 20 NIS and FN = 200 NIS. Total cost in NIS is 20 × FP + 200 × FN. The [problem definition](problem_definition.md), guide and handover agree.
- No tuning, fit-gap analysis, final model choice, threshold or cost optimization, final evaluation, robustness experiments, failure-case study, model export or application was found. Transformation unit checks are separate from robustness experiments. See [remaining work](student2_handover.md) and [AI disclosure](ai_assistance.md). Student review, individual attribution, defense and joint report remain pending.

## Reproduction

The first pip attempt was blocked by network isolation (WinError 10013). The authorized retry installed requirements successfully into the new isolated environment. All ten direct pins matched local distributions in each environment. Both pip checks reported no broken requirements. The seven original tests and the new notebook guard passed in both environments, 8/8 in 3.503 s in .venv and 8/8 in 3.096 s in .venv-audit.

From the repository root, create the audit environment only if absent. It is excluded from Git. The original environment needs no installation.

~~~powershell
.\.venv\Scripts\python.exe -m venv .venv-audit
.\.venv-audit\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-audit\Scripts\python.exe -m pip check
.\.venv-audit\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe experiments\audit_split.py
~~~

The requirements pin ten direct dependencies. Transitive versions are resolved by pip. The audit verifies installation and tests on Windows with Python 3.12.8. It does not certify every platform or a complete fresh notebook rerun.
