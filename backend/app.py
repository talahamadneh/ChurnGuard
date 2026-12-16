from __future__ import annotations

from pathlib import Path

import pandas as pd
import json
from flask import Flask, jsonify, request
from flask_cors import CORS

from src.config import FEATURES, ROOT, TABLES
from src.inference_validation import validate_record
from src.model_store import ArtifactError, load_artifacts, predict_record
from src.threshold import optimize_threshold, threshold_metrics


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
        return jsonify(pd.read_csv(path).where(pd.notna(pd.read_csv(path)), None).to_dict("records"))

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
        return jsonify(frame.where(pd.notna(frame), None).to_dict("records"))

    @app.get("/api/experiments/<experiment>")
    def experiments(experiment):
        names = {
            "scaling": "scaling_experiment.csv",
            "feature-selection": "feature_selection_experiment.csv",
            "threshold": "student2_thresholds.csv",
            "robustness": "student2_robustness_summary.csv",
            "calibration": "student2_calibration_summary.csv",
            "complexity": "student2_complexity.csv",
            "learning-curves": "student2_learning_curve.csv",
            "error-analysis": "student2_error_subgroups.csv",
            "feature-importance": "student2_permutation_importance.csv",
            "nested-validation": "student2_nested_validation.csv",
        }
        if experiment not in names:
            return jsonify({"detail": "No result file is available for this experiment.", "experiment": experiment}), 404
        path = TABLES / names[experiment]
        if not path.is_file():
            return jsonify({"detail": "No result file is available.", "experiment": experiment}), 404
        frame = pd.read_csv(path)
        return jsonify(frame.where(pd.notna(frame), None).to_dict("records"))

    @app.get("/api/dataset/summary")
    def dataset_summary():
        train = pd.read_csv(ROOT / "data/processed/train.csv")
        original = pd.read_csv(ROOT / "data/Customer Churn.csv")
        counts = train["churn"].value_counts().sort_index()
        return jsonify({
            "source": "Iranian Churn Dataset, UCI",
            "original_records": len(original),
            "cleaned_records": 2850,
            "training_records": len(train),
            "held_out_records": 571,
            "approved_features": FEATURES,
            "class_distribution": {"0": int(counts.get(0, 0)), "1": int(counts.get(1, 0))},
            "holdout_status": metadata.get("holdout_evaluation_status") if metadata else "not_available",
        })

    @app.get("/api/dataset/features")
    def dataset_features():
        descriptions = {
            "call_failure": "Number of failed calls (0-36)",
            "subscription_length": "Tenure in months (3-47)",
            "seconds_of_use": "Call seconds (0-17090)",
            "frequency_of_use": "Number of calls (0-255)",
            "frequency_of_sms": "Number of SMS messages (0-522)",
            "distinct_called_numbers": "Distinct called numbers (0-97)",
            "charge_amount": "Charge band (0-10)",
            "age_group": "Age band code (1-5)",
            "complains": "Complaint flag (0 or 1)",
            "tariff_plan": "Tariff plan code (1 or 2)",
        }
        return jsonify([{"name": name, "description": descriptions[name]} for name in FEATURES])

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
