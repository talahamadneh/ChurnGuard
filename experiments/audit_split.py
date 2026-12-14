"""Explicit, label-blind holdout integrity check. Never called by training."""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import FEATURES
from src.data_loader import load_train, folds


def check_revision():
    for name in ("Customer Churn.csv", "processed/train.csv", "processed/test.csv",
                 "processed/split_metadata.json"):
        path = "data/" + name
        expected = subprocess.check_output(["git", "rev-parse", "6798712:" + path], cwd=ROOT)
        actual = subprocess.check_output(["git", "hash-object", path], cwd=ROOT)
        if expected.strip() != actual.strip():
            raise ValueError(f"Git content mismatch for {path}")
        print(path, actual.decode().strip())


def overlap(left, right):
    """Return shared profile count and affected rows on each side."""
    a = left[FEATURES].value_counts(dropna=False)
    b = right[FEATURES].value_counts(dropna=False)
    shared = a.index.intersection(b.index)
    return len(shared), int(a.loc[shared].sum()), int(b.loc[shared].sum())


if __name__ == "__main__":
    check_revision()
    if len(FEATURES) != 10 or {"churn", "group_id", "age", "status", "customer_value"} & set(FEATURES):
        raise ValueError("Review the ten-column audit schema before reading the holdout")
    X, y, groups = load_train()
    held = pd.read_csv(ROOT / "data/processed/test.csv", usecols=FEATURES)
    print("Shared ten-field profiles, left rows, right rows")
    print("Training / holdout:", overlap(X, held))
    for i, (a, b) in enumerate(folds(y, groups), 1):
        result = overlap(X.iloc[a], X.iloc[b])
        print(f"Fold {i}:", result)
        if result[0]:
            raise ValueError("Repeated eligible profile across validation boundary")
