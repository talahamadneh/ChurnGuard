from __future__ import annotations

from pathlib import Path

import pandas as pd
import json
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.config import FEATURES, PLOTS, ROOT, TABLES
from src.inference_validation import validate_record
from src.model_store import ArtifactError, load_artifacts, predict_record
from src.threshold import optimize_threshold, threshold_metrics

PLOT_FILES = {
    "training-class-distribution": "class_distribution.png",
    "training-distributions": "distributions.png",
    "training-category-rates": "category_rates.png",
    "training-class-boxes": "class_boxes.png",
    "training-correlations": "correlations.png",
    "holdout-full-confusion": "student2_holdout_full_confusion.png",
    "holdout-default-confusion": "student2_holdout_full_confusion_default.png",
    "holdout-subset-confusion": "student2_holdout_subset_confusion.png",
    "holdout-full-curves": "student2_holdout_full_curves.png",
    "holdout-subset-curves": "student2_holdout_subset_curves.png",
}


def frame_records(frame):
    clean = frame.astype(object).where(pd.notna(frame), None)
    return clean.to_dict("records")


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(TESTING=False)
    if test_config:
        app.config.update(test_config)
    CORS(app, resources={r"/api/*": {"origins": [
        "http://localhost:5173", "http://127.0.0.1:5173"
    ]}})

    pipeline = metadata = None
    try:
        pipeline, metadata = load_artifacts()
    except ArtifactError:
        pass

    @app.errorhandler(ValueError)
    def invalid_input(error):
        return jsonify({"error": "Invalid request", "detail": str(error)}), 400

    @app.errorhandler(ArtifactError)
    def artifact_error(error):
        return jsonify({"error": "Model unavailable", "detail": str(error)}), 503

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "model_available": pipeline is not None,
            "holdout_status": metadata.get("holdout_evaluation_status") if metadata else "not_available",
        })

    @app.get("/api/overview")
    def overview():
        selection = pd.read_csv(TABLES / "student2_model_selection.csv")
        row = selection.loc[selection["model"] == "Random Forest"].iloc[0]
        train = pd.read_csv(ROOT / "data/processed/train.csv")
        counts = train["churn"].value_counts().sort_index().to_dict()
        threshold_metrics = metadata["selected_threshold_metrics"]
        default_metrics = metadata["validation_metrics"]
        holdout = metadata["holdout_results"]
        nested = pd.read_csv(TABLES / "student2_nested_validation.csv")
        primary_default = holdout["full_holdout_default_threshold"]
        primary_selected = holdout["full_holdout"]
        return jsonify({
            "original_records": 3150,
            "cleaned_records": 2850,
            "training_records": len(train),
            "approved_features": len(FEATURES),
            "evaluated_classifiers": 6,
            "class_distribution": {"retained": int(counts.get(0, 0)), "churn": int(counts.get(1, 0))},
            "holdout_status": metadata.get("holdout_evaluation_status") if metadata else "not_available",
            "selected_model": metadata["model_name"] if metadata else None,
            "validation_f1": float(row["f1"]),
            "validation_recall": float(row["recall"]),
            "validation_business_cost": float(threshold_metrics["total_cost"]),
            "validation_business_threshold": float(threshold_metrics["threshold"]),
            "validation_default": {
                "threshold": 0.5,
                "f1": float(default_metrics["f1"]),
                "recall": float(default_metrics["recall"]),
                "total_cost": int(default_metrics["total_cost"]),
            },
            "validation_cost_sensitive": {
                "threshold": float(threshold_metrics["threshold"]),
                "f1": float(threshold_metrics["f1"]),
                "recall": float(threshold_metrics["recall"]),
                "total_cost": int(threshold_metrics["total_cost"]),
            },
            "model_config": metadata["hyperparameters"],
            "frozen_threshold": float(metadata["classification_threshold"]),
            "nested_validation_mean": {
                "threshold": float(nested["inner_threshold"].mean()),
                "f1": float(nested["f1"].mean()),
                "recall": float(nested["recall"].mean()),
                "roc_auc": float(nested["roc_auc"].mean()),
                "average_precision": float(nested["average_precision"].mean()),
                "total_cost": float(nested["total_cost"].mean()),
            },
            "holdout_cost_comparison": {
                "default_cost": int(primary_default["total_cost"]),
                "selected_cost": int(primary_selected["total_cost"]),
                "reduction": int(primary_default["total_cost"] - primary_selected["total_cost"]),
                "reduction_percent": float(
                    100 * (primary_default["total_cost"] - primary_selected["total_cost"])
                    / primary_default["total_cost"]
                ),
                "records": int(primary_selected["records"]),
            },
        })

    @app.get("/api/model/metadata")
    def model_metadata():
        if metadata is None:
            raise ArtifactError("The trained model artifacts are not available.")
        return jsonify(metadata)

    @app.get("/api/model/comparison")
    def model_comparison():
        path = TABLES / "student2_model_selection.csv"
        if not path.is_file():
            return jsonify([]), 200
        return jsonify(frame_records(pd.read_csv(path)))

    @app.get("/api/model/performance")
    def model_performance():
        if metadata is None:
            raise ArtifactError("The trained model artifacts are not available.")
        return jsonify({
            "validation_only": False,
            "model": metadata["model_name"],
            "threshold": metadata["classification_threshold"],
            "metrics": metadata["validation_metrics"],
            "holdout_evaluation_status": metadata.get("holdout_evaluation_status"),
            "holdout_results": metadata.get("holdout_results"),
        })

    @app.get("/api/model/holdout")
    def model_holdout():
        path = TABLES / "student2_final_holdout_summary.json"
        if not path.is_file():
            return jsonify({"detail": "No final holdout evaluation is available."}), 404
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["authorization"]["holdout_labels_read"] = True
        return jsonify(summary)

    @app.get("/api/experiments/tuning")
    def tuning():
        path = TABLES / "student2_tuning_trials.csv"
        if not path.is_file():
            return jsonify({"trials": [], "search_spaces": "Pending experiment execution"})
        frame = pd.read_csv(path)
        return jsonify(frame_records(frame))

    @app.get("/api/experiments/<experiment>")
    def experiments(experiment):
        names = {
            "baseline": "baseline_model_comparison.csv",
            "scaling": "scaling_experiment.csv",
            "feature-selection": "feature_selection_experiment.csv",
            "threshold": "student2_thresholds.csv",
            "robustness": "student2_robustness_summary.csv",
            "robustness-runs": "student2_robustness.csv",
            "calibration": "student2_calibration_summary.csv",
            "complexity": "student2_complexity.csv",
            "learning-curves": "student2_learning_curve.csv",
            "error-analysis": "student2_error_subgroups.csv",
            "feature-importance": "student2_permutation_importance.csv",
            "nested-validation": "student2_nested_validation.csv",
            "knn-scratch": "knn_scratch_verification.csv",
        }
        if experiment not in names:
            return jsonify({"detail": "No result file is available for this experiment.", "experiment": experiment}), 404
        path = TABLES / names[experiment]
        if not path.is_file():
            return jsonify({"detail": "No result file is available.", "experiment": experiment}), 404
        frame = pd.read_csv(path)
        if experiment == "error-analysis":
            train = pd.read_csv(ROOT / "data/processed/train.csv")
            rows = []
            for row in frame.to_dict("records"):
                subgroup = row["subgroup"]
                value = row["value"]
                selected = train[subgroup] == value
                row["positive_support"] = int((selected & (train["churn"] == 1)).sum())
                row["negative_support"] = int((selected & (train["churn"] == 0)).sum())
                rows.append(row)
            return jsonify(frame_records(pd.DataFrame(rows)))
        return jsonify(frame_records(frame))

    @app.get("/api/plots/<plot_name>")
    def experiment_plot(plot_name):
        filename = PLOT_FILES.get(plot_name)
        if filename is None or not (PLOTS / filename).is_file():
            return jsonify({"detail": "The requested aggregate plot is not available."}), 404
        return send_from_directory(PLOTS, filename, mimetype="image/png")

    @app.get("/api/dataset/summary")
    def dataset_summary():
        train = pd.read_csv(ROOT / "data/processed/train.csv")
        original = pd.read_csv(ROOT / "data/Customer Churn.csv")
        with (ROOT / "data/processed/split_metadata.json").open("r", encoding="utf-8") as handle:
            split = json.load(handle)
        holdout_path = TABLES / "student2_final_holdout_summary.json"
        overlap_records = None
        if holdout_path.is_file():
            with holdout_path.open("r", encoding="utf-8") as handle:
                overlap_records = json.load(handle)["integrity"]["overlap_records"]
        counts = train["churn"].value_counts().sort_index()
        return jsonify({
            "source": "Iranian Churn Dataset, UCI",
            "original_records": len(original),
            "cleaned_records": split["cleaned_records"],
            "removed_duplicates": split["removed_duplicates"],
            "training_records": len(train),
            "held_out_records": split["testing_records"],
            "approved_features": FEATURES,
            "class_distribution": {"0": int(counts.get(0, 0)), "1": int(counts.get(1, 0))},
            "split_method": split["split_method"],
            "random_state": split["random_state"],
            "validation_folds": split["n_splits"],
            "original_group_overlap_count": split["overlapping_groups"],
            "reduced_feature_overlap_records": overlap_records,
            "holdout_status": metadata.get("holdout_evaluation_status") if metadata else "not_available",
        })

    @app.get("/api/dataset/eda")
    def dataset_eda():
        tables = {
            "quality": ("quality.csv", "feature"),
            "descriptive": ("descriptive.csv", "feature"),
            "categories": ("categories.csv", None),
            "correlations": ("correlations.csv", "feature"),
        }
        result = {}
        for key, (filename, index_column) in tables.items():
            frame = pd.read_csv(TABLES / filename)
            if index_column and "Unnamed: 0" in frame.columns:
                frame = frame.rename(columns={"Unnamed: 0": index_column})
            result[key] = frame_records(frame)
        result["partition"] = "training_only"
        return jsonify(result)

    @app.get("/api/dataset/features")
    def dataset_features():
        details = {
            "call_failure": ("Integer count", "failed calls", "0–36", "Number of failed calls."),
            "subscription_length": ("Integer measurement", "months", "3–47", "Subscription tenure at the observation cutoff."),
            "seconds_of_use": ("Integer measurement", "seconds", "0–17,090", "Total call-use duration."),
            "frequency_of_use": ("Integer count", "calls", "0–255", "Number of calls."),
            "frequency_of_sms": ("Integer count", "messages", "0–522", "Number of SMS messages."),
            "distinct_called_numbers": ("Integer count", "numbers", "0–97", "Number of distinct called numbers."),
            "charge_amount": ("Integer ordinal", "charge band code", "0–10", "Observed charge band; not a currency amount."),
            "age_group": ("Integer ordinal", "age-group code", "1–5", "Age band, not exact age."),
            "complains": ("Integer binary", "flag (0/1)", "0–1", "Whether a complaint is recorded."),
            "tariff_plan": ("Integer nominal", "plan code", "1–2", "Tariff code: 1 pay-as-you-go, 2 contract."),
        }
        return jsonify([
            {
                "name": name,
                "data_type": details[name][0],
                "units": details[name][1],
                "observed_range": details[name][2],
                "description": details[name][3],
            }
            for name in FEATURES
        ])

    @app.get("/api/dataset/preview")
    def dataset_preview():
        page = max(int(request.args.get("page", 1)), 1)
        size = min(max(int(request.args.get("size", 20)), 1), 100)
        train = pd.read_csv(ROOT / "data/processed/train.csv")
        train = train[FEATURES + ["churn"]]
        total = len(train)
        start = (page - 1) * size
        rows = train.iloc[start:start + size]
        return jsonify({
            "rows": rows.where(pd.notna(rows), None).to_dict("records"),
            "page": page,
            "size": size,
            "total": total,
            "holdout_excluded": True,
        })

    @app.post("/api/predict")
    def predict():
        if pipeline is None or metadata is None:
            raise ArtifactError("The trained model artifacts are not available.")
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValueError("A JSON object is required.")
        clean = validate_record(body)
        return jsonify(predict_record(pipeline, metadata, clean))

    @app.post("/api/threshold/simulate")
    def threshold_simulate():
        body = request.get_json(silent=True) or {}
        threshold = body.get("threshold")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            raise ValueError("threshold must be numeric.")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        path = TABLES / "student2_oof_predictions.csv"
        if not path.is_file():
            raise ArtifactError("Validation predictions are not available.")
        frame = pd.read_csv(path)
        result = threshold_metrics(frame["churn"], frame["score"], threshold)
        return jsonify({"validation_only": True, "hypothetical_cost": True, **result})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
