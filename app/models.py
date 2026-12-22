"""
models.py

Unified model loader for AI-FraudProtection-Service.
Loads available ML models lazily into memory once and exposes them via a helper.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional

import joblib

logger = logging.getLogger(__name__)

# Mapping of FraudModels attribute names to artifact filenames under model_dir
MODEL_FILES: Dict[str, str] = {
    "pca": "pca_model.pkl",
    "isolation_forest": "isolation_forest_model.pkl",
    "one_class_svm": "one_class_svm_model.pkl",
    "local_outlier_factor": "local_outlier_factor_model.pkl",
    "elliptic_envelope": "elliptic_envelope_model.pkl",
    "som": "som_model.pkl",
    "tsne": "tsne_model.pkl",
}


class FraudModels:
    """Singleton-style lazy model loader that tolerates missing artifacts."""

    _instance: Optional["FraudModels"] = None

    def __new__(cls, model_dir: Optional[str] = None):
        if cls._instance is None:
            resolved_dir = model_dir or os.getenv("MODEL_DIR", "models")
            instance = super(FraudModels, cls).__new__(cls)
            instance._load_models(resolved_dir)
            cls._instance = instance
        return cls._instance

    def _load_models(self, model_dir: str) -> None:
        """Load each configured model file if present; warn and set None otherwise."""
        base_path = Path(model_dir)
        self.model_dir = base_path
        self.missing_models = []

        logger.info("Loading fraud detection models from %s...", base_path)

        for attr_name, filename in MODEL_FILES.items():
            artifact_path = base_path / filename
            if not artifact_path.is_file():
                # Avoid crashing startup when an optional/untrained artifact is absent
                logger.warning("Model artifact not found: %s", artifact_path)
                setattr(self, attr_name, None)
                self.missing_models.append(filename)
                continue

            try:
                setattr(self, attr_name, joblib.load(artifact_path))
            except Exception as exc:
                logger.error("Failed to load %s: %s", artifact_path, exc)
                setattr(self, attr_name, None)
                self.missing_models.append(filename)

        loaded_count = len(MODEL_FILES) - len(self.missing_models)
        logger.info(
            "Loaded %d/%d models (%d missing/unavailable).",
            loaded_count,
            len(MODEL_FILES),
            len(self.missing_models),
        )


_fraud_models: Optional[FraudModels] = None


def get_fraud_models(model_dir: Optional[str] = None) -> FraudModels:
    """Return the singleton FraudModels instance, loading models on first call."""
    global _fraud_models
    if _fraud_models is None:
        _fraud_models = FraudModels(model_dir=model_dir)
    return _fraud_models

