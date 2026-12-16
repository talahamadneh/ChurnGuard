"""Protected final holdout evaluation under the student-authorized protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import ROOT, FEATURES, TABLES, PLOTS
from src.model_store import load_artifacts


DATA_HASHES = {
    "data/Customer Churn.csv": "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1",
    "data/processed/train.csv": "b01761584e5d547cb699ca5cb351d639a8a2bc939c12f21ecfb3e25817e3f760",
    "data/processed/test.csv": "4ed14312759e7489af098e12e5c27fc03253ba60054a135ef827ff965517fe42",
    "data/processed/split_metadata.json": "fd79a512f8c4170d882696e2364c564f88161fcd66bc66b27470906ae38492e3",
}
PIPELINE_HASH = "7AA053A5792AA4BC8F7F67AA00FE2377502D724BEF212A514610F0E0AA87B786"
METADATA_HASH = "EAE0337556B144004973F3169D6A944175335387CD6D745D04DEC88BE522800E"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_hash(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def threshold_metrics(y_true, scores, threshold, subset):
    y_true = pd.Series(y_true).to_numpy()
    scores = pd.Series(scores).to_numpy()
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    cost = 20 * fp + 200 * fn
    return {
        "evaluation": subset,
        "threshold": float(threshold),
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "specificity": float(tn / (tn + fp) if tn + fp else 0.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "total_cost": int(cost),
        "cost_per_customer": float(cost / len(y_true)),
    }


def plot_confusion(row, stem):
    matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i][j], ha="center", va="center")
    ax.set_xticks([0, 1], ["Retained", "Churn"])
    ax.set_yticks([0, 1], ["Retained", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{row['evaluation']} · threshold {row['threshold']:.3f}")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_curves(y_true, scores, stem):
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, label="Frozen Random Forest")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[0].legend()
    axes[1].plot(recall, precision)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    fig.tight_layout()
    fig.savefig(PLOTS / f"{stem}.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--student-authorized-preserve-split",
        action="store_true",
        help="Record explicit authorization to evaluate the original fixed holdout.",
    )
    parser.add_argument("--evaluate-holdout", action="store_true")
    args = parser.parse_args()

    if not args.student_authorized_preserve_split or not args.evaluate_holdout:
        raise SystemExit(
            "REFUSED: Student holdout authorization and --evaluate-holdout are both required. "
            "No holdout data was read."
        )

    for relative, expected in DATA_HASHES.items():
        actual = sha256(ROOT / relative)
        if actual != expected:
            raise SystemExit(f"REFUSED: Dataset integrity changed for {relative}.")

    pipeline_path = ROOT / "artifacts/churn_pipeline.joblib"
    metadata_path = ROOT / "artifacts/model_metadata.json"
    if sha256(pipeline_path).upper() != PIPELINE_HASH:
        raise SystemExit("REFUSED: Frozen pipeline hash changed.")
    pipeline, metadata = load_artifacts()
    current_metadata_hash = sha256(metadata_path).upper()
    freeze_metadata_hash = metadata.get("freeze_metadata_sha256")
    if current_metadata_hash != METADATA_HASH:
        completed_status = metadata.get("holdout_evaluation_status") == "STUDENT_AUTHORIZED_FINAL_EVALUATION_COMPLETE"
        if freeze_metadata_hash != METADATA_HASH and not completed_status:
            raise SystemExit("REFUSED: Frozen metadata hash changed.")
    required = [
        ("model_name", "Random Forest"),
        ("classification_threshold", 0.215),
        ("random_seed", 42),
        ("score_type", "uncalibrated_model_score"),
    ]
    for name, expected in required:
        if metadata.get(name) != expected:
            raise SystemExit(f"REFUSED: Frozen metadata mismatch for {name}.")
    hyperparameters = metadata.get("hyperparameters", {})
    expected_hyperparameters = {
        "model__n_estimators": 100,
        "model__max_features": 0.7,
        "model__class_weight": "balanced",
    }
    if any(hyperparameters.get(name) != value
           for name, value in expected_hyperparameters.items()):
        raise SystemExit("REFUSED: Frozen Random Forest hyperparameters changed.")
    if metadata.get("required_features") != FEATURES:
        raise SystemExit("REFUSED: Frozen feature contract changed.")

    train = pd.read_csv(ROOT / "data/processed/train.csv")
    holdout = pd.read_csv(ROOT / "data/processed/test.csv")
    if len(holdout) != 571:
        raise SystemExit("REFUSED: Holdout row count is not 571.")

    train_profiles = set(map(tuple, train[FEATURES].itertuples(index=False, name=None)))
    holdout_profiles = holdout[FEATURES].apply(
        lambda row: tuple(row[name] for name in FEATURES),
        axis=1,
    )
    overlap_mask = holdout_profiles.isin(train_profiles)
    overlap_count = int(overlap_mask.sum())
    if overlap_count != 3:
        raise SystemExit(
            f"REFUSED: Expected 3 feature-profile overlaps, found {overlap_count}."
        )

    y_full = holdout["churn"].to_numpy()
    X_full = holdout[FEATURES]
    scores_full = pipeline.predict_proba(X_full)[:, 1]
    y_subset = holdout.loc[~overlap_mask, "churn"].to_numpy()
    X_subset = holdout.loc[~overlap_mask, FEATURES]
    scores_subset = pipeline.predict_proba(X_subset)[:, 1]

    rows = []
    for threshold in (0.500, 0.215):
        rows.append(threshold_metrics(
            y_full, scores_full, threshold, "full_holdout",
        ))
        rows.append(threshold_metrics(
            y_subset, scores_subset, threshold, "non_overlapping_holdout",
        ))
    result_frame = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(TABLES / "student2_final_holdout_metrics.csv", index=False)

    default_full = result_frame[
        (result_frame["evaluation"] == "full_holdout") &
        (result_frame["threshold"] == 0.500)
    ].iloc[0]
    cost_full = result_frame[
        (result_frame["evaluation"] == "full_holdout") &
        (result_frame["threshold"] == 0.215)
    ].iloc[0]
    default_subset = result_frame[
        (result_frame["evaluation"] == "non_overlapping_holdout") &
        (result_frame["threshold"] == 0.500)
    ].iloc[0]
    cost_subset = result_frame[
        (result_frame["evaluation"] == "non_overlapping_holdout") &
        (result_frame["threshold"] == 0.215)
    ].iloc[0]

    def metric_differences(full, subset):
        names = [
            "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
            "specificity", "balanced_accuracy", "cost_per_customer",
        ]
        return {name: float(full[name] - subset[name]) for name in names}

    comparison = {
        "default_full_vs_subset": metric_differences(
            default_full, default_subset,
        ),
        "cost_aware_full_vs_subset": metric_differences(cost_full, cost_subset),
    }
    pd.DataFrame([comparison]).to_json(
        TABLES / "student2_final_holdout_comparison.json",
        orient="records",
        indent=2,
    )

    pred_full = (scores_full >= 0.215).astype(int)
    pred_subset = (scores_subset >= 0.215).astype(int)
    full_frame = holdout[FEATURES + ["churn"]].copy()
    full_frame["score"] = scores_full
    full_frame["predicted"] = pred_full
    full_frame["overlap_profile"] = overlap_mask
    full_frame["error_type"] = "correct"
    full_frame.loc[
        (full_frame["churn"] == 0) & (full_frame["predicted"] == 1),
        "error_type",
    ] = "false_positive"
    full_frame.loc[
        (full_frame["churn"] == 1) & (full_frame["predicted"] == 0),
        "error_type",
    ] = "false_negative"
    aggregate_errors = (
        full_frame.groupby("error_type")
        .agg(rows=("churn", "size"), actual_churn_mean=("churn", "mean"))
        .reset_index()
    )
    aggregate_errors.to_csv(
        TABLES / "student2_final_holdout_error_summary.csv",
        index=False,
    )

    plot_confusion(cost_full, "student2_holdout_full_confusion")
    plot_confusion(cost_subset, "student2_holdout_subset_confusion")
    plot_confusion(default_full, "student2_holdout_full_confusion_default")
    plot_curves(y_full, scores_full, "student2_holdout_full_curves")
    plot_curves(y_subset, scores_subset, "student2_holdout_subset_curves")

    result_json = {
        "authorization": {
            "student_authorization": "preserve original fixed split and evaluate it under the documented overlap-sensitivity protocol",
            "instructor_approval_claimed": False,
            "holdout_labels_read": True,
            "tuning_or_threshold_changed_by_holdout": False,
        },
        "integrity": {
            "dataset_hashes_verified": True,
            "pipeline_sha256": sha256(pipeline_path).upper(),
            "metadata_sha256": sha256(metadata_path).upper(),
            "holdout_records": 571,
            "non_overlapping_records": 568,
            "overlap_records": overlap_count,
        },
        "frozen_model": {
            "model_name": metadata["model_name"],
            "hyperparameters": metadata["hyperparameters"],
            "features": FEATURES,
            "threshold": 0.215,
            "default_threshold": 0.500,
            "random_seed": 42,
            "score_type": "uncalibrated_model_score",
        },
        "metrics": rows,
        "sensitivity_differences": comparison,
    }
    with (TABLES / "student2_final_holdout_summary.json").open(
        "w", encoding="utf-8",
    ) as handle:
        json.dump(result_json, handle, indent=2)

    metadata["holdout_evaluation_status"] = "STUDENT_AUTHORIZED_FINAL_EVALUATION_COMPLETE"
    metadata["freeze_metadata_sha256"] = METADATA_HASH
    metadata["holdout_evaluation_authorization"] = (
        "Student authorization: preserve fixed split and evaluate with documented "
        "overlap sensitivity; no instructor approval claim"
    )
    metadata["holdout_results"] = {
        "full_holdout": cost_full.to_dict(),
        "full_holdout_default_threshold": default_full.to_dict(),
        "non_overlapping_holdout": cost_subset.to_dict(),
        "non_overlapping_holdout_default_threshold": default_subset.to_dict(),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(json.dumps(result_json, indent=2))


if __name__ == "__main__":
    main()
