from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
PLOTS = ROOT / "results/plots"
SEED = 42
NUMERIC = ["call_failure", "subscription_length", "seconds_of_use",
           "frequency_of_use", "frequency_of_sms", "distinct_called_numbers"]
ORDINAL = ["charge_amount", "age_group"]
BINARY = ["complains", "tariff_plan"]
FEATURES = NUMERIC + ORDINAL + BINARY
OPTIONAL = ["status", "customer_value"]
