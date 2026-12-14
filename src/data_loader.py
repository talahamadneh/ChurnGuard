import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import FEATURES, OPTIONAL, ROOT, SEED


def load_train(extra=()):
    """Return X, y and CV groups. Extra fields are for sensitivity analysis."""
    extra = list(extra)
    if not set(extra) <= set(OPTIONAL) or len(set(extra)) != len(extra):
        raise ValueError("Only status and customer_value can be added once")
    data = pd.read_csv(ROOT / "data/processed/train.csv")
    # A projection onto ten inputs can merge several original groups.
    groups = data.groupby(FEATURES, sort=False, dropna=False).ngroup()
    if groups.groupby(data.group_id).nunique().max() != 1:
        raise ValueError("An original group was split")
    return data[FEATURES + extra], data.churn, groups


def folds(y, groups):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, valid in splitter.split(y, y, groups):
        if set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise ValueError("Group leakage")
        yield train, valid
