import unittest
from pathlib import Path

import numpy as np

from backend.app import create_app
from src.inference_validation import validate_record
from src.threshold import business_cost, threshold_metrics
from src.student2_analysis import evaluate_perturbations
from src.model_store import load_artifacts
from src.data_loader import load_train
from src.config import TABLES


class TestStudent2Core(unittest.TestCase):
    def test_business_cost(self):
        y = [0, 0, 1, 1]
        pred = [0, 1, 1, 0]
        total, tn, fp, fn, tp = business_cost(y, pred)
        self.assertEqual((tn, fp, fn, tp), (1, 1, 1, 1))
        self.assertEqual(total, 220)

    def test_threshold_metrics(self):
        y = [0, 0, 1, 1]
        result = threshold_metrics(y, [0.1, 0.8, 0.7, 0.2], 0.5)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["total_cost"], 220)

    def test_validation_contract(self):
        record = {
            "call_failure": 2, "subscription_length": 24,
            "seconds_of_use": 5000, "frequency_of_use": 60,
            "frequency_of_sms": 20, "distinct_called_numbers": 25,
            "charge_amount": 2, "age_group": 3,
            "complains": 0, "tariff_plan": 1,
        }
        self.assertEqual(validate_record(record), record)
        invalid = dict(record)
        invalid["seconds_of_use"] = -1
        with self.assertRaises(ValueError):
            validate_record(invalid)
        missing = dict(record)
        missing.pop("complains")
        with self.assertRaises(ValueError):
            validate_record(missing)


class TestStudent2API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertIn("model_available", response.get_json())

    def test_valid_prediction(self):
        response = self.client.post("/api/predict", json={
            "call_failure": 2, "subscription_length": 24,
            "seconds_of_use": 5000, "frequency_of_use": 60,
            "frequency_of_sms": 20, "distinct_called_numbers": 25,
            "charge_amount": 2, "age_group": 3,
            "complains": 0, "tariff_plan": 1,
        })
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertIn(body["predicted_class"], (0, 1))
        self.assertEqual(body["classification_threshold"], 0.215)

    def test_invalid_prediction(self):
        response = self.client.post("/api/predict", json={"call_failure": -1})
        self.assertEqual(response.status_code, 400)

    def test_holdout_not_exposed(self):
        response = self.client.get("/api/dataset/preview")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["holdout_excluded"])
        self.assertEqual(body["total"], 2279)
        self.assertNotIn("evaluation", body["rows"][0])

    def test_dataset_metadata_uses_training_only_and_documents_overlap(self):
        response = self.client.get("/api/dataset/summary")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["removed_duplicates"], 300)
        self.assertEqual(body["original_group_overlap_count"], 0)
        self.assertEqual(body["reduced_feature_overlap_records"], 3)

        eda = self.client.get("/api/dataset/eda")
        self.assertEqual(eda.status_code, 200)
        self.assertEqual(eda.get_json()["partition"], "training_only")
        self.assertTrue(eda.get_json()["categories"])

        features = self.client.get("/api/dataset/features").get_json()
        self.assertEqual(len(features), 10)
        self.assertEqual(len({feature["name"] for feature in features}), 10)
        self.assertTrue(all({"data_type", "units", "observed_range"} <= set(feature) for feature in features))

    def test_error_analysis_returns_exact_training_support_aggregates_only(self):
        response = self.client.get("/api/experiments/error-analysis")
        self.assertEqual(response.status_code, 200)
        rows = response.get_json()
        sparse = next(row for row in rows if row["subgroup"] == "charge_amount" and row["value"] == 6)
        self.assertEqual((sparse["positive_support"], sparse["negative_support"]), (0, 7))
        self.assertNotIn("churn", sparse)
        self.assertNotIn("group_id", sparse)

    def test_threshold_simulation(self):
        response = self.client.post("/api/threshold/simulate", json={"threshold": 0.5})
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["validation_only"])
        self.assertEqual((body["tn"], body["fp"], body["fn"], body["tp"]), (1851, 72, 42, 314))
        self.assertAlmostEqual(body["precision"], 314 / (314 + 72))
        self.assertAlmostEqual(body["recall"], 314 / 356)
        self.assertEqual(body["total_cost"], 9840)

    def test_experiment_api_rejects_unknown_result(self):
        response = self.client.get("/api/experiments/not-a-real-experiment")
        self.assertEqual(response.status_code, 404)

    def test_required_experiment_tables_exist_when_generated(self):
        expected = [
            "student2_nested_validation.csv",
            "student2_robustness_summary.csv",
            "student2_calibration_summary.csv",
            "student2_complexity.csv",
            "student2_learning_curve.csv",
            "student2_error_subgroups.csv",
            "student2_permutation_importance.csv",
        ]
        for name in expected:
            self.assertTrue((TABLES / name).is_file(), name)

    def test_artifact_compatibility_and_holdout_metadata(self):
        pipeline, metadata = load_artifacts()
        self.assertIn(metadata["holdout_evaluation_status"], (
            "PENDING_INSTRUCTOR_APPROVAL",
            "STUDENT_AUTHORIZED_FINAL_EVALUATION_COMPLETE",
        ))
        self.assertEqual(len(metadata["required_features"]), 10)
        self.assertTrue(hasattr(pipeline, "predict_proba"))

    def test_final_holdout_summary_api(self):
        response = self.client.get("/api/model/holdout")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["integrity"]["holdout_records"], 571)
        self.assertEqual(body["integrity"]["non_overlapping_records"], 568)
        self.assertEqual(body["integrity"]["overlap_records"], 3)
        self.assertFalse(body["authorization"]["instructor_approval_claimed"])

    def test_overview_keeps_validation_nested_and_holdout_metrics_separate(self):
        response = self.client.get("/api/overview")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["validation_default"]["threshold"], 0.5)
        self.assertEqual(body["validation_cost_sensitive"]["threshold"], 0.215)
        self.assertEqual(body["validation_default"]["total_cost"], 9960)
        self.assertAlmostEqual(body["validation_default"]["recall"], 313 / 356)
        self.assertEqual(body["holdout_cost_comparison"]["records"], 571)
        self.assertEqual(body["holdout_cost_comparison"]["reduction"], 480)
        self.assertIn("f1", body["nested_validation_mean"])
        self.assertNotIn("rows", body["holdout_cost_comparison"])

    def test_experiment_labels_and_knn_evidence_are_available(self):
        baseline = self.client.get("/api/experiments/baseline")
        self.assertEqual(baseline.status_code, 200)
        self.assertTrue(any(row["model"] == "Majority" for row in baseline.get_json()))

        scratch = self.client.get("/api/experiments/knn-scratch")
        self.assertEqual(scratch.status_code, 200)
        pooled = next(row for row in scratch.get_json() if row["fold"] == "pooled")
        self.assertEqual(pooled["agreement_pct"], 100.0)

        runs = self.client.get("/api/experiments/robustness-runs")
        self.assertEqual(runs.status_code, 200)
        self.assertIn("repetition", runs.get_json()[0])

    def test_complexity_api_serializes_unbounded_depth_as_json_null(self):
        response = self.client.get("/api/experiments/complexity")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        unbounded = next(row for row in body if row["model"] == "Decision Tree" and row["value"] is None)
        self.assertEqual(unbounded["parameter"], "model__max_depth")

    def test_plot_endpoint_only_serves_allowlisted_aggregate_artifacts(self):
        eda_plot = self.client.get("/api/plots/training-class-distribution")
        self.assertEqual(eda_plot.status_code, 200)
        eda_plot.close()
        response = self.client.get("/api/plots/holdout-full-confusion")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "image/png")
        response.close()
        self.assertEqual(self.client.get("/api/plots/../../data/processed/test.csv").status_code, 404)


if __name__ == "__main__":
    unittest.main()
