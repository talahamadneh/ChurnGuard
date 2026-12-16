"""Safe local model artifact loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .config import FEATURES, ROOT

ARTIFACT_DIR = ROOT / "artifacts"
PIPELINE_PATH = ARTIFACT_DIR / "churn_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


class ArtifactError(RuntimeError):
    pass


def load_artifacts(pipeline_path=PIPELINE_PATH, metadata_path=METADATA_PATH):
    pipeline_path = Path(pipeline_path)
    metadata_path = Path(metadata_path)
    if not pipeline_path.is_file() or not metadata_path.is_file():
        raise ArtifactError("The trained model artifacts are not available.")
    pipeline = joblib.load(pipeline_path)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata.get("required_features") != FEATURES:
        raise ArtifactError("Model feature contract is incompatible.")
    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise ArtifactError("The saved pipeline does not support prediction.")
    return pipeline, metadata


def predict_record(pipeline, metadata, record):
    missing = [name for name in FEATURES if name not in record]
    if missing:
        raise ValueError("Missing required features: " + ", ".join(missing))
    frame = pd.DataFrame([[record[name] for name in FEATURES]], columns=FEATURES)
    score = float(pipeline.predict_proba(frame)[0, 1])
    threshold = float(metadata["classification_threshold"])
    label = int(score >= threshold)
    return {
        "predicted_class": label,
        "predicted_label": "At Risk of Churn" if label else "Retained",
        "risk_score": score,
        "score_type": "uncalibrated_model_score",
        "classification_threshold": threshold,
        "model_name": metadata["model_name"],
    }
