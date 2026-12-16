"""Run permitted training-only Student 2 experiments and freeze a model artifact."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score)
from sklearn.model_selection import cross_val_predict, learning_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURES, SEED, TABLES, PLOTS
from src.data_loader import load_train, folds
from src.model_factory import models
from src.preprocessing import preprocessing
from src.threshold import optimize_threshold, threshold_metrics, FP_COST, FN_COST
from src.tuning import tune_one
from src.student2_analysis import evaluate_perturbations, error_analysis, permutation_results


ARTIFACT_DIR = ROOT / "artifacts"
SELECTION_PATH = TABLES / "student2_model_selection.csv"


def score_estimator(pipe, X, y, splits):
    oof = cross_val_predict(pipe, X, y, cv=splits, method="predict")
    method = "decision_function"
    try:
        scores = cross_val_predict(pipe, X, y, cv=splits, method="predict_proba")[:, 1]
    except (AttributeError, ValueError):
        scores = cross_val_predict(pipe, X, y, cv=splits, method="decision_function")
        from sklearn.preprocessing import MinMaxScaler
        scores = MinMaxScaler().fit_transform(scores.reshape(-1, 1)).ravel()
    tn, fp, fn, tp = confusion_matrix(y, oof, labels=[0, 1]).ravel()
    return {
        "accuracy": float((oof == y).mean()),
        "precision": float(precision_score(y, oof, zero_division=0)),
        "recall": float(recall_score(y, oof, zero_division=0)),
        "f1": float(f1_score(y, oof, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "specificity": float(tn / (tn + fp) if tn + fp else 0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_cost": int(FP_COST * fp + FN_COST * fn),
    }


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups = load_train()
    splits = list(folds(y, groups))
    rows = []
    tuning_details = []

    for name in ["KNN", "Decision Tree", "Random Forest", "Logistic Regression", "SVM", "Gaussian NB"]:
        scale = name in {"KNN", "Logistic Regression", "SVM", "Gaussian NB"}
        search, elapsed = tune_one(name, X, y, groups, splits, scale=scale)
        for index, params in enumerate(search.cv_results_["params"]):
            tuning_details.append({
                "model": name,
                "configuration": index + 1,
                "params": json.dumps(params, sort_keys=True),
                "mean_fit_f1": search.cv_results_[f"mean_test_f1"][index],
                "std_fit_f1": search.cv_results_[f"std_test_f1"][index],
                "mean_fit_recall": search.cv_results_[f"mean_test_recall"][index],
                "mean_fit_roc_auc": search.cv_results_[f"mean_test_roc_auc"][index],
                "mean_fit_average_precision": search.cv_results_[f"mean_test_average_precision"][index],
            })
        metrics = score_estimator(search.best_estimator_, X, y, splits)
        metrics.update({
            "model": name,
            "variant": "tuned",
            "best_params": json.dumps(search.best_params_, sort_keys=True),
            "runtime_seconds": elapsed,
            "search_configurations": len(search.cv_results_["params"]),
        })
        rows.append(metrics)
        print(f"{name}: F1={metrics['f1']:.4f}, recall={metrics['recall']:.4f}, cost={metrics['total_cost']}", flush=True)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(SELECTION_PATH, index=False)
    pd.DataFrame(tuning_details).to_csv(TABLES / "student2_tuning_trials.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    order = comparison.sort_values("f1")
    ax.barh(order["model"], order["f1"], color="#0F766E")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Out-of-fold F1-score")
    ax.set_title("Tuned model comparison - validation only")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "student2_tuned_comparison.png", dpi=300)
    plt.close(fig)

    selected_name = comparison.sort_values(
        ["f1", "recall", "total_cost"], ascending=[False, False, True]
    ).iloc[0]["model"]
    scaled = selected_name in {"KNN", "Logistic Regression", "SVM", "Gaussian NB"}
    selected_search = tune_one(selected_name, X, y, groups, splits, scale=scaled)[0]
    selected_pipe = selected_search.best_estimator_

    selected_scores = cross_val_predict(
        selected_pipe, X, y, cv=splits, method="predict_proba"
    )[:, 1]
    pd.DataFrame({
        "churn": y,
        "score": selected_scores,
        "group_id": groups,
    }).to_csv(TABLES / "student2_oof_predictions.csv", index=False)
    threshold_rows, default, max_f1, min_cost = optimize_threshold(y, selected_scores)
    pd.DataFrame(threshold_rows).to_csv(TABLES / "student2_thresholds.csv", index=False)

    selected = min([max_f1, min_cost], key=lambda row: (row["total_cost"], -row["f1"]))
    threshold = float(selected["threshold"])

    # Nested RF audit: tune and threshold inside outer training partitions,
    # then estimate one time on each untouched outer validation partition.
    nested_rows = []
    for outer_number, (outer_train, outer_valid) in enumerate(splits, 1):
        X_outer = X.iloc[outer_train]
        y_outer = y.iloc[outer_train]
        groups_outer = groups.iloc[outer_train]
        inner_splits = list(folds(y_outer, groups_outer))
        inner_search = tune_one(
            "Random Forest", X_outer, y_outer, groups_outer,
            inner_splits, scale=False,
        )[0]
        inner_scores = cross_val_predict(
            inner_search.best_estimator_, X_outer, y_outer,
            cv=inner_splits, method="predict_proba",
        )[:, 1]
        _, _, nested_max_f1, nested_min_cost = optimize_threshold(
            y_outer, inner_scores,
        )
        nested_threshold = float(min(
            [nested_max_f1, nested_min_cost],
            key=lambda row: (row["total_cost"], -row["f1"]),
        )["threshold"])
        outer_pipe = inner_search.best_estimator_.fit(X_outer, y_outer)
        outer_scores = outer_pipe.predict_proba(X.iloc[outer_valid])[:, 1]
        outer_pred = (outer_scores >= nested_threshold).astype(int)
        outer_metrics = threshold_metrics(
            y.iloc[outer_valid], outer_scores, nested_threshold,
        )
        outer_metrics.update({
            "outer_fold": outer_number,
            "inner_threshold": nested_threshold,
            "best_params": json.dumps(inner_search.best_params_, sort_keys=True),
        })
        nested_rows.append(outer_metrics)
    pd.DataFrame(nested_rows).to_csv(
        TABLES / "student2_nested_validation.csv", index=False,
    )

    # Calibration audit using the existing out-of-fold partition structure.
    calibrated_scores = np.empty(len(y), dtype=float)
    calibrated_seen = np.zeros(len(y), dtype=bool)
    for outer_train, outer_valid in splits:
        X_outer = X.iloc[outer_train]
        y_outer = y.iloc[outer_train]
        groups_outer = groups.iloc[outer_train]
        inner_splits = list(folds(y_outer, groups_outer))
        calibrated_fold = CalibratedClassifierCV(
            estimator=clone(selected_pipe),
            method="sigmoid",
            cv=inner_splits,
        )
        calibrated_fold.fit(X_outer, y_outer)
        calibrated_scores[outer_valid] = calibrated_fold.predict_proba(
            X.iloc[outer_valid],
        )[:, 1]
        calibrated_seen[outer_valid] = True
    if not calibrated_seen.all():
        raise RuntimeError("Calibration did not produce an out-of-fold score for every row.")
    calibrated_threshold_rows, calibrated_default, \
        calibrated_max_f1, calibrated_min_cost = optimize_threshold(
            y, calibrated_scores,
        )
    calibrated_selection = min(
        [calibrated_max_f1, calibrated_min_cost],
        key=lambda row: (row["total_cost"], -row["f1"]),
    )
    pd.DataFrame(calibrated_threshold_rows).to_csv(
        TABLES / "student2_calibrated_thresholds.csv", index=False,
    )
    pd.DataFrame([{
        "selected_threshold": calibrated_selection["threshold"],
        "selected_f1": calibrated_selection["f1"],
        "selected_recall": calibrated_selection["recall"],
        "selected_cost": calibrated_selection["total_cost"],
    }]).to_csv(TABLES / "student2_calibrated_selection.csv", index=False)
    calibration_bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(calibrated_scores, calibration_bins[1:-1], right=True)
    calibration_rows = []
    for index in range(10):
        mask = bin_ids == index
        if mask.any():
            calibration_rows.append({
                "bin": index,
                "mean_predicted": float(calibrated_scores[mask].mean()),
                "observed_fraction": float(y.to_numpy()[mask].mean()),
                "count": int(mask.sum()),
            })
    pd.DataFrame(calibration_rows).to_csv(
        TABLES / "student2_calibration_curve.csv", index=False,
    )
    calibration_summary = pd.DataFrame([{
        "uncalibrated_brier": brier_score_loss(
            y, selected_scores,
        ),
        "calibrated_brier": brier_score_loss(
            y, calibrated_scores,
        ),
    }])
    calibration_summary.to_csv(
        TABLES / "student2_calibration_summary.csv", index=False,
    )
    calibrated = CalibratedClassifierCV(
        estimator=clone(selected_pipe),
        method="sigmoid",
        cv=3,
    )
    calibrated.fit(X, y)
    joblib.dump(calibrated, ARTIFACT_DIR / "churn_calibrated_pipeline.joblib")

    # Robustness stress tests: each condition is scored only on outer validation rows.
    robustness_rows = []
    for fold_number, (train_index, valid_index) in enumerate(splits, 1):
        fold_pipe = selected_pipe
        fold_pipe = clone(fold_pipe).fit(X.iloc[train_index], y.iloc[train_index])
        fold_rows = evaluate_perturbations(
            fold_pipe,
            X.iloc[valid_index],
            y.iloc[valid_index],
            threshold,
        )
        fold_rows["fold"] = fold_number
        robustness_rows.append(fold_rows)
    robustness = pd.concat(robustness_rows, ignore_index=True)
    robustness.to_csv(TABLES / "student2_robustness.csv", index=False)
    robustness_summary = robustness.groupby(
        ["experiment", "level"], as_index=False,
    ).agg({
        "accuracy": "mean", "precision": "mean", "recall": "mean",
        "f1": "mean", "roc_auc": "mean", "average_precision": "mean",
        "fp": "sum", "fn": "sum", "total_cost": "sum",
    })
    robustness_summary.to_csv(
        TABLES / "student2_robustness_summary.csv", index=False,
    )

    # Error and borderline analysis using the original out-of-fold predictions.
    error_frame = error_analysis(X, y, selected_scores, threshold, groups)
    error_frame.to_csv(TABLES / "student2_error_analysis.csv", index=False)
    border = error_frame.nsmallest(20, "distance_from_threshold")
    border.to_csv(TABLES / "student2_borderline_cases.csv", index=False)
    subgroup_rows = []
    for column in ("charge_amount", "age_group", "complains", "tariff_plan"):
        for value, subset in error_frame.groupby(column):
            tn, fp, fn, tp = confusion_matrix(
                subset["churn"], subset["predicted"], labels=[0, 1],
            ).ravel()
            subgroup_rows.append({
                "subgroup": column,
                "value": value,
                "rows": len(subset),
                "accuracy": float((subset["churn"] == subset["predicted"]).mean()),
                "recall": float(recall_score(subset["churn"], subset["predicted"], zero_division=0)),
                "precision": float(precision_score(subset["churn"], subset["predicted"], zero_division=0)),
                "f1": float(f1_score(subset["churn"], subset["predicted"], zero_division=0)),
                "fp": int(fp), "fn": int(fn),
                "total_cost": int(20 * fp + 200 * fn),
            })
    pd.DataFrame(subgroup_rows).to_csv(
        TABLES / "student2_error_subgroups.csv", index=False,
    )

    # Fold-local permutation importance for a fitted validation pipeline.
    permutation_frames = []
    for train_index, valid_index in splits:
        fold_pipe = clone(selected_pipe).fit(X.iloc[train_index], y.iloc[train_index])
        permutation_frames.append(permutation_results(
            fold_pipe,
            X.iloc[valid_index],
            y.iloc[valid_index],
            splits,
        ))
    permutation = pd.concat(permutation_frames)
    permutation = permutation.groupby("feature", as_index=False).agg(
        importance_mean=("importance_mean", "mean"),
        importance_std=("importance_mean", "std"),
    ).sort_values("importance_mean", ascending=False)
    permutation.to_csv(
        TABLES / "student2_permutation_importance.csv", index=False,
    )

    # Controlled Decision Tree complexity, KNN neighborhood, and RF complexity.
    complexity_rows = []
    for name, parameter, values in (
        ("Decision Tree", "model__max_depth",
         [1, 2, 3, 5, 8, None]),
        ("KNN", "model__n_neighbors", [1, 3, 5, 9, 15, 25]),
        ("Random Forest", "model__n_estimators", [25, 50, 100, 200]),
    ):
        for value in values:
            pipe = Pipeline([
                ("prep", preprocessing(scale=name in {"KNN"})),
                ("model", clone(models()[name]).set_params(**(
                    {parameter.split("__")[1]: value} if value is not None
                    else {parameter.split("__")[1]: value}
                ))),
            ])
            predictions = cross_val_predict(pipe, X, y, cv=splits)
            scores = cross_val_predict(pipe, X, y, cv=splits, method="predict_proba")[:, 1]
            metrics = threshold_metrics(y, scores, 0.5)
            complexity_rows.append({
                "model": name,
                "parameter": parameter,
                "value": str(value),
                "train_or_validation": "validation",
                "f1": metrics["f1"],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
            })
    pd.DataFrame(complexity_rows).to_csv(
        TABLES / "student2_complexity.csv", index=False,
    )

    complexity_plot = pd.DataFrame(complexity_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, ("Decision Tree", "KNN", "Random Forest")):
        subset = complexity_plot[complexity_plot["model"] == name].copy()
        ax.plot(range(len(subset)), subset["f1"], marker="o", color="#0F766E")
        ax.set_xticks(range(len(subset)), subset["value"], rotation=45)
        ax.set_title(name)
        ax.set_ylabel("Validation F1")
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "student2_complexity.png", dpi=300)
    plt.close(fig)

    # Group-aware learning curve for the selected pipeline.
    train_sizes, train_scores, valid_scores = learning_curve(
        selected_pipe, X, y, cv=splits, groups=groups,
        train_sizes=np.linspace(0.2, 1.0, 5), scoring="f1",
        n_jobs=-1, shuffle=False,
    )
    learning = pd.DataFrame({
        "train_size": train_sizes,
        "train_f1_mean": train_scores.mean(axis=1),
        "train_f1_std": train_scores.std(axis=1),
        "validation_f1_mean": valid_scores.mean(axis=1),
        "validation_f1_std": valid_scores.std(axis=1),
    })
    learning.to_csv(TABLES / "student2_learning_curve.csv", index=False)

    selected_pipe.fit(X, y)
    joblib.dump(selected_pipe, ARTIFACT_DIR / "churn_pipeline.joblib")

    metadata = {
        "model_name": selected_name,
        "hyperparameters": selected_search.best_params_,
        "required_features": FEATURES,
        "feature_order": FEATURES,
        "classification_threshold": threshold,
        "threshold_selection": "minimum cost among maximum-F1/minimum-cost candidates",
        "score_type": "uncalibrated_model_score",
        "calibration": "not applied",
        "random_seed": SEED,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "python": platform.python_version(),
        },
        "validation_metrics": comparison.set_index("model").loc[selected_name].to_dict(),
        "selected_threshold_metrics": selected,
        "dataset_version": "processed/train.csv",
        "holdout_evaluation_status": "PENDING_INSTRUCTOR_APPROVAL",
    }
    with (ARTIFACT_DIR / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    thresholds = pd.DataFrame(threshold_rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds["threshold"], thresholds["total_cost"], color="#0F766E")
    ax.axvline(threshold, color="#EF4444", linestyle="--", label=f"Selected {threshold:.2f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Validation business cost (NIS)")
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(PLOTS / "student2_threshold_cost.png", dpi=300)
    plt.close(fig)

    print(json.dumps({
        "selected_model": selected_name,
        "selected_threshold": threshold,
        "default_threshold": default,
        "maximum_f1_threshold": max_f1,
        "minimum_cost_threshold": min_cost,
    }, indent=2))


if __name__ == "__main__":
    main()
