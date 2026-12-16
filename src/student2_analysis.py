"""Training-only robustness, calibration, complexity, error and interpretability."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from .config import FEATURES, SEED
from .threshold import business_cost

def _metrics(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "specificity": float(specificity),
        "total_cost": int(20 * fp + 200 * fn),
    }

def evaluate_perturbations(pipe, X, y, threshold):
    """Apply permitted synthetic perturbations to fitted validation inputs."""
    rng = np.random.default_rng(SEED)
    numerical = ["call_failure", "subscription_length", "seconds_of_use",
                 "frequency_of_use", "frequency_of_sms", "distinct_called_numbers"]
    bounds = {
        "call_failure": (0, 36), "subscription_length": (3, 47),
        "seconds_of_use": (0, 17090), "frequency_of_use": (0, 255),
        "frequency_of_sms": (0, 522), "distinct_called_numbers": (0, 97),
        "charge_amount": (0, 10), "age_group": (1, 5),
    }
    rows = []

    clean_scores = pipe.predict_proba(X)[:, 1]
    clean_pred = (clean_scores >= threshold).astype(int)
    rows.append({"experiment": "clean", "level": 0, "repetition": 0,
                 **_metrics(y, clean_pred, clean_scores)})

    for level in (0.05, 0.10, 0.20):
        for repetition in range(3):
            local_rng = np.random.default_rng(SEED + repetition)
            perturbed = X.copy()
            for name in FEATURES:
                mask = local_rng.random(len(perturbed)) < level
                perturbed.loc[mask, name] = np.nan
            scores = pipe.predict_proba(perturbed)[:, 1]
            pred = (scores >= threshold).astype(int)
            rows.append({"experiment": "missing_values", "level": level,
                         "repetition": repetition,
                         **_metrics(y, pred, scores)})

    for noise in (0.05, 0.10, 0.20):
        for repetition in range(3):
            perturbed = X.copy()
            for name in numerical:
                values = perturbed[name].to_numpy(dtype=float)
                standard = max(values.std(), 1.0)
                perturbed[name] = values + rng.normal(0, noise * standard, len(values))
                minimum, maximum = bounds[name]
                perturbed[name] = np.clip(perturbed[name], minimum, maximum)
            perturbed[numerical] = perturbed[numerical].round().astype(int)
            scores = pipe.predict_proba(perturbed)[:, 1]
            pred = (scores >= threshold).astype(int)
            rows.append({"experiment": "numerical_noise", "level": noise,
                         "repetition": repetition,
                         **_metrics(y, pred, scores)})

    shift_specs = [
        ("reduced_usage", {"seconds_of_use": 0.75, "frequency_of_use": 0.75}),
        ("reduced_sms", {"frequency_of_sms": 0.50}),
        ("complaint_increase", {"complains": "increase"}),
        ("combined_shift", {"seconds_of_use": 0.75, "frequency_of_use": 0.75,
                            "frequency_of_sms": 0.50}),
    ]
    for experiment, changes in shift_specs:
        perturbed = X.copy()
        for name, change in changes.items():
            if change == "increase":
                perturbed[name] = 1
            elif name in {"seconds_of_use", "frequency_of_use", "frequency_of_sms"}:
                perturbed[name] = np.clip(
                    perturbed[name].to_numpy(dtype=float) * change,
                    0, bounds[name][1],
                ).round().astype(int)
        scores = pipe.predict_proba(perturbed)[:, 1]
        pred = (scores >= threshold).astype(int)
        rows.append({"experiment": experiment, "level": 1, "repetition": 0,
                     **_metrics(y, pred, scores)})
    return pd.DataFrame(rows)


def error_analysis(X, y, scores, threshold, groups):
    pred = (scores >= threshold).astype(int)
    frame = X.copy()
    frame["churn"] = y.to_numpy()
    frame["score"] = scores
    frame["predicted"] = pred
    frame["group_profile"] = groups.to_numpy()
    frame["error_type"] = "correct"
    frame.loc[(frame.churn == 0) & (frame.predicted == 1), "error_type"] = "false_positive"
    frame.loc[(frame.churn == 1) & (frame.predicted == 0), "error_type"] = "false_negative"
    frame["distance_from_threshold"] = np.abs(frame["score"] - threshold)
    return frame


def permutation_results(pipe, X, y, splits):
    result = permutation_importance(
        pipe, X, y, scoring="f1", n_repeats=20,
        random_state=SEED, n_jobs=-1,
    )
    frame = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    return frame
