# Iranian Churn data dictionary

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), [official variable descriptions and timing](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes in the processed files include normalized headings, exact deduplication, group assignment and splitting. The raw file contains no customer ID column.

Observed values below come only from the 2,279 training rows. Ranges describe this sample, not hard validity limits. Types refer to CSV values as inferred by pandas. Input means eligible for the initial comparison. Audit means an original input excluded from that comparison.

|Column|Role and type|Meaning and observed unit or codes|Quality concern|Timing or leakage concern|
|---|---|---|---|---|
|call_failure|Input, integer count|Failed calls, 0–36|Zero can reflect no calls|Stop counting at month 9|
|complains|Input, integer binary|Complaint flag, 0 absent, 1 present|No severity or count|Exclude later cancellation complaints|
|subscription_length|Input, integer measurement|Tenure in months, 3–47|Can predate observation window|Freeze tenure before outcome|
|charge_amount|Input, integer ordinal|Charge band, observed 0–10|UCI specifies 0–9. Six rows at 10 retained pending clarification, spacing unknown|Exclude final bills|
|seconds_of_use|Input, integer measurement|Total call seconds, 0–17,090|Large right tail|Exclude months 10–12|
|frequency_of_use|Input, integer count|Calls, 0–255|Overlaps duration information|Exclude later usage|
|frequency_of_sms|Input, integer count|Text messages, 0–522|416 zeros, heavy tail|Exclude later messages|
|distinct_called_numbers|Input, integer count|Distinct calls/numbers, 0–97|Exact distinctness rule unspecified|Freeze call history|
|age_group|Input, integer ordinal|Younger to older, 1–5|Cut points unknown, duplicates age information|Use observation-time band|
|tariff_plan|Input, integer nominal binary|1 pay-as-you-go, 2 contract|186 contract rows, no numeric order|Avoid post-retention plan changes|
|status|Audit, integer nominal binary|1 active, 2 inactive|Inactivity definition unavailable|Could proxy cancellation if updated late|
|age|Audit, integer age code|15, 25, 30, 45, 55|Exact years unconfirmed. Each maps respectively to age_group 1–5|Redundant rather than evidence of future information|
|customer_value|Audit, decimal measurement|Derived score, 0–2165.28|Formula and units unavailable|Cannot inspect calculation for later inputs|
|churn|Target, integer binary|0 retained, 1 churned at month 12|Identical profiles can disagree|Outcome excluded from X|
|group_id|Metadata, integer nominal|Local index of identical 13-input tuples, 0–2835 with gaps, 2,268 distinct in train|No identity guarantee or order meaning|Grouping only, never a predictor|

## Prediction contract

UCI places all predictors in months 1–9 with a three-month planning gap. At the end of month 9 these fields are therefore nominally historical, including status and value. No row timestamps, status transition history or formula are supplied. The concerns in the last column describe checks needed before operational use, not established violations. Complaint incidence is strongly associated with churn but documented as historical. Retain it subject to the same cutoff. Use ten inputs to avoid double counting age or relying on opaque value and status definitions. See [sensitivity results](../results/tables/sensitivity.csv) and [age cross-tabulation](../results/tables/age_mapping.csv).
