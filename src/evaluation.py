import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.pipeline import Pipeline

from .config import TABLES
from .data_loader import load_train, folds
from .preprocessing import preprocessing

METRICS = ["accuracy", "precision", "recall", "f1", "auc"]
COUNTS = ["tn", "fp", "fn", "tp"]


def evaluate(name, model, variant, *, scale=True, k=None, extra=()):
    X, y, groups = load_train(extra)
    rows = []
    for fold, (train, valid) in enumerate(folds(y, groups), 1):
        pipe = Pipeline([("prep", preprocessing(scale, k, extra)),
                         ("model", clone(model))])
        pipe.fit(X.iloc[train], y.iloc[train])
        xv, truth = X.iloc[valid], y.iloc[valid]
        pred = pipe.predict(xv)
        score = (pipe.decision_function(xv) if hasattr(pipe, "decision_function")
                 else pipe.predict_proba(xv)[:, 1])
        names = pipe["prep"].get_feature_names_out()
        counts = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        rows.append(dict(model=name, variant=variant, fold=fold, scaled=scale,
                         n_features=len(names), features="|".join(names),
                         accuracy=accuracy_score(truth, pred),
                         precision=precision_score(truth, pred, zero_division=0),
                         recall=recall_score(truth, pred, zero_division=0),
                         f1=f1_score(truth, pred, zero_division=0),
                         auc=roc_auc_score(truth, score), **dict(zip(COUNTS, counts))))
    return pd.DataFrame(rows)


def report(runs, stem):
    """Unweighted fold means, sample SD and summed out-of-fold counts."""
    TABLES.mkdir(parents=True, exist_ok=True)
    details = pd.concat(runs, ignore_index=True)
    details.to_csv(TABLES / f"{stem}_folds.csv", index=False)
    grouped = details.groupby(["model", "variant", "scaled", "n_features"], sort=False)
    summary = grouped[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.join(grouped[COUNTS].sum()).reset_index()
    summary.to_csv(TABLES / f"{stem}.csv", index=False)
    return summary
