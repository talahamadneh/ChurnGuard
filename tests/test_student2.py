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

    def test_threshold_simulation(self):
        response = self.client.post("/api/threshold/simulate", json={"threshold": 0.215})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["validation_only"])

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


if __name__ == "__main__":
    unittest.main()
