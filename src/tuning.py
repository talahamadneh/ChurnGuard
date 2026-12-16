"""Training-only hyperparameter tuning and validation utilities."""

from __future__ import annotations

import time

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from .config import SEED
from .model_factory import models
from .preprocessing import preprocessing


SEARCH_SPACES = {
    "KNN": [
        {"model__n_neighbors": [3, 5, 9, 15],
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]},
    ],
    "Decision Tree": [
        {"model__max_depth": [3, 5, None],
         "model__min_samples_leaf": [1, 5],
         "model__criterion": ["gini", "entropy"],
         "model__class_weight": [None, "balanced"]},
    ],
    "Random Forest": [
        {"model__n_estimators": [100, 200],
         "model__max_depth": [8, None],
         "model__min_samples_leaf": [1, 5],
         "model__max_features": ["sqrt", 0.7],
         "model__class_weight": [None, "balanced"]},
    ],
    "Logistic Regression": [
        {"model__C": [0.1, 1.0, 10.0],
         "model__l1_ratio": [0.0, 0.5, 1.0],
         "model__class_weight": [None, "balanced"]},
    ],
    "SVM": [
        {"model__C": [0.5, 2.0, 10.0],
         "model__kernel": ["rbf", "linear"],
         "model__gamma": ["scale"],
         "model__class_weight": [None, "balanced"]},
    ],
    "Gaussian NB": [
        {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
    ],
}


def tune_one(name, X, y, groups, splits, scale=True):
    """Run a bounded grid search inside fixed, group-aware folds."""
    estimator = models()[name]
    if name == "SVM":
        estimator.set_params(probability=True)
    pipe = Pipeline([
        ("prep", preprocessing(scale=scale)),
        ("model", clone(estimator)),
    ])
    search = GridSearchCV(
        pipe,
        SEARCH_SPACES[name],
        scoring={"f1": "f1", "recall": "recall", "roc_auc": "roc_auc",
                 "average_precision": "average_precision"},
        refit="f1",
        cv=splits,
        n_jobs=-1,
        return_train_score=True,
    )
    started = time.perf_counter()
    search.fit(X, y)
    elapsed = time.perf_counter() - started
    return search, elapsed
