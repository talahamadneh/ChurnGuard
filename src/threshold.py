"""Threshold and hypothetical business-cost calculations."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix)

FP_COST = 20
FN_COST = 200


def business_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = FP_COST * fp + FN_COST * fn
    return total, tn, fp, fn, tp


def threshold_metrics(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    total = FP_COST * fp + FN_COST * fn
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "specificity": float(specificity),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_cost": int(total),
        "cost_per_customer": float(total / len(y_true)),
    }


def optimize_threshold(y_true, scores, thresholds=None):
    if thresholds is None:
        thresholds = np.unique(np.round(np.linspace(0.05, 0.95, 181), 4))
    rows = [threshold_metrics(y_true, scores, value) for value in thresholds]
    max_f1 = max(rows, key=lambda row: (row["f1"], row["recall"]))
    min_cost = min(rows, key=lambda row: (row["total_cost"], row["threshold"]))
    default = threshold_metrics(y_true, scores, 0.5)
    return rows, default, max_f1, min_cost
