"""FastAPI backend for AI-FraudProtection-Service.

Provides health and model readiness endpoints, real-time single-transaction
risk scoring, fraud query classification (via Gemini), batch CSV/Excel
prediction endpoints, model evaluation, and Logistic Regression retraining.
"""

import io
import logging
import os
import re
from pathlib import Path
from typing import Dict, Literal

import google.generativeai as genai
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from persistence import get_storage_backend, save_assessment
    from upload_limits import UploadTooLargeError, read_limited_upload
except ImportError:
    from backend.persistence import get_storage_backend, save_assessment
    from backend.upload_limits import UploadTooLargeError, read_limited_upload

try:
    from risk_scoring import assess_transaction_risk
except ImportError:
    from backend.risk_scoring import assess_transaction_risk

# Configure logging once at startup
logging.basicConfig(
    filename=os.getenv("API_LOG_FILE", "server.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Optional legacy model helper modules (absent in clean checkouts)
try:
    from model.model import evaluate_model, load_trained_model
except ImportError:
    logger.warning("Optional module 'model.model' not found; RF/evaluate helpers disabled.")
    load_trained_model = None
    evaluate_model = None

try:
    from model.LogisticRegression import load_trained_model_Log
except ImportError:
    logger.warning("Optional module 'model.LogisticRegression' not found.")
    load_trained_model_Log = None

try:
    from model.test1 import load_trained_models
except ImportError:
    logger.warning("Optional module 'model.test1' not found.")
    load_trained_models = None

try:
    from log_test3 import load_logistic_model  # noqa: F401
except ImportError:
    logger.warning("Optional module 'log_test3' not found.")
    load_logistic_model = None

# Load Gemini configuration from environment rather than hardcoding secrets
GENAI_API_KEY = os.getenv("GENAI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
if GENAI_API_KEY:
    genai.configure(api_key=GENAI_API_KEY)
else:
    logger.warning("GENAI_API_KEY is not set; /detect_fraud/ will return HTTP 503.")

FRAUD_KEYWORDS = [
    "fraud",
    "scam",
    "illegal transaction",
    "money laundering",
    "unauthorized",
    "phishing",
    "card fraud",
    "chargeback fraud",
    "fraudulent transaction",
    "financial crime",
]


def _safe_joblib_load(path: str):
    """Load a joblib artifact if present; return None with a warning otherwise."""
    artifact = Path(path)
    if not artifact.is_file():
        logger.warning("Model/scaler artifact not found: %s", artifact)
        return None
    try:
        return joblib.load(artifact)
    except Exception as exc:
        logger.error("Failed to load artifact %s: %s", artifact, exc)
        return None


# Load available models and scalers without crashing if optional files are missing
lr1_model = _safe_joblib_load("logistic_model_test3.pkl")
rf_model = load_trained_model() if load_trained_model else None
lr_model = load_trained_model_Log() if load_trained_model_Log else None
nn_model = load_trained_models() if load_trained_models else None
scaler = _safe_joblib_load("scaler.pkl")
scaler1 = _safe_joblib_load("scaler_20250316_000541.pkl")
nn_model_1 = _safe_joblib_load("nn_fraud_model_20250316_000541.pkl")

app = FastAPI(title="AI-FraudProtection-Service API")

# Allow configuring CORS origins via comma-separated env var
cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_tabular_upload(file: UploadFile) -> pd.DataFrame:
    """Parse an uploaded CSV or Excel file into a DataFrame without NaN rows."""
    try:
        content = await read_limited_upload(file)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    filename = file.filename or ""
    file_ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if file_ext == "csv":
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))
    elif file_ext in {"xls", "xlsx"}:
        df = pd.read_excel(io.BytesIO(content))
    else:
        raise ValueError("Unsupported file format! Upload a CSV or Excel file.")

    df.dropna(inplace=True)
    return df


def _require_loaded(obj, name: str):
    """Raise HTTP 503 when a required model or scaler is unavailable."""
    if obj is None:
        raise HTTPException(status_code=503, detail=f"Required artifact '{name}' is not available.")


@app.get("/")
def home():
    """Health/welcome endpoint."""
    return {"message": "Welcome to the Fraud Detection API!"}


class TransactionScoreRequest(BaseModel):
    """Request body for real-time single-transaction fraud risk scoring."""

    features: Dict[str, float] = Field(
        ...,
        description="Transaction feature mapping (e.g., Time, V1..V28, Amount).",
    )
    model: Literal["lr1", "lr", "rf", "nn"] = Field(
        default="lr1",
        description="Loaded model identifier to use for scoring.",
    )
    threshold: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Probability cutoff in (0, 1] for flagging fraud.",
    )


def _get_artifact_status() -> Dict[str, bool]:
    """Return boolean availability for every model and scaler artifact."""
    return {
        "lr1_model": lr1_model is not None,
        "rf_model": rf_model is not None,
        "lr_model": lr_model is not None,
        "nn_model": nn_model is not None,
        "nn_model_1": nn_model_1 is not None,
        "scaler": scaler is not None,
        "scaler1": scaler1 is not None,
    }


def _extract_fraud_probability(model_key: str, model_obj, X_scaled) -> float:
    """Compute a fraud probability in [0, 1] from a scaled single-row input."""
    if model_key == "nn":
        raw = model_obj.predict(X_scaled)
        prob = float(np.asarray(raw).flatten()[0])
    elif hasattr(model_obj, "predict_proba"):
        raw_probs = model_obj.predict_proba(X_scaled)
        prob = float(raw_probs[0][1]) if len(raw_probs[0]) > 1 else float(raw_probs[0][0])
    else:
        prob = float(int(model_obj.predict(X_scaled)[0]))
    return max(0.0, min(1.0, prob))


@app.get("/health")
def health():
    """Return service liveness and artifact readiness summary."""
    artifacts = _get_artifact_status()
    loaded_count = sum(1 for available in artifacts.values() if available)
    return {
        "status": "ok",
        "loaded_artifacts": loaded_count,
        "total_artifacts": len(artifacts),
        "gemini_configured": bool(GENAI_API_KEY),
        "persistence_backend": get_storage_backend(),
    }


@app.get("/models/status")
def models_status():
    """Report which model and scaler artifacts are currently loaded."""
    artifacts = _get_artifact_status()
    return {
        "artifacts": artifacts,
        "loaded_count": sum(1 for available in artifacts.values() if available),
        "total_count": len(artifacts),
    }


@app.post("/predict/transaction/")
def predict_transaction(payload: TransactionScoreRequest):
    """Score a single transaction in real time with probability, risk tier, and reasons."""
    if not payload.features:
        raise HTTPException(status_code=400, detail="Transaction 'features' cannot be empty.")

    model_registry = {
        "lr1": (lr1_model, "lr1_model"),
        "lr": (lr_model, "lr_model"),
        "rf": (rf_model, "rf_model"),
        "nn": (nn_model[0] if isinstance(nn_model, tuple) else nn_model, "nn_model"),
    }
    selected_model, model_label = model_registry[payload.model]
    _require_loaded(selected_model, model_label)
    _require_loaded(scaler, "scaler")

    feature_map = {k: v for k, v in payload.features.items() if k != "Class"}
    if not feature_map:
        raise HTTPException(
            status_code=400,
            detail="Transaction 'features' must include at least one input feature besides 'Class'.",
        )

    try:
        frame = pd.DataFrame([feature_map])
        X_scaled = scaler.transform(frame)
        probability = _extract_fraud_probability(payload.model, selected_model, X_scaled)
        assessment = assess_transaction_risk(
            probability=probability,
            transaction=feature_map,
            threshold=payload.threshold,
        )
        result = assessment.to_dict()
        result["model_used"] = payload.model
        result["prediction"] = int(assessment.is_fraud)
        try:
            save_assessment(result, {"model_used": payload.model})
        except Exception as exc:
            # Persistence is optional: do not make the scoring API unavailable.
            logger.warning("Could not persist fraud assessment: %s", exc)
        return result
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid feature payload: {exc}"
        ) from exc
    except Exception as exc:
        logger.exception("Single-transaction scoring failed")
        raise HTTPException(status_code=500, detail="Transaction scoring failed.") from exc


def is_fraud_related(query: str) -> bool:
    """Check whether a query contains any configured fraud-related keyword."""
    query_lower = query.lower()
    return any(re.search(r"\b" + re.escape(keyword) + r"\b", query_lower) for keyword in FRAUD_KEYWORDS)


@app.post("/detect_fraud/")
async def detect_fraud(query: str):
    """Analyze a fraud-related query with Gemini and return a plain-text response."""
    query = query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if not is_fraud_related(query):
        return {"response": "Unauthorized query"}

    if not GENAI_API_KEY:
        raise HTTPException(status_code=503, detail="GENAI_API_KEY is not configured on the server.")

    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(query)
        response_text = getattr(response, "text", None)
        if not response_text:
            raise HTTPException(status_code=502, detail="Fraud analysis provider returned an empty response.")
        paragraph_response = re.sub(r"[\*\n]", " ", response_text).strip()
        return {"response": paragraph_response}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Gemini request failed")
        raise HTTPException(status_code=502, detail="Fraud analysis provider is temporarily unavailable.") from exc


@app.post("/predict/rf/")
async def predict_rf(file: UploadFile = File(...)):
    """Predict fraud using the Random Forest model."""
    _require_loaded(rf_model, "rf_model")
    _require_loaded(scaler, "scaler")
    try:
        df = await _read_tabular_upload(file)
        if "Class" in df.columns:
            df = df.drop(columns=["Class"])

        X_scaled = scaler.transform(df)
        rf_predictions = rf_model.predict(X_scaled)
        return {
            "rf_fraud_count": int(np.sum(rf_predictions)),
            "rf_predictions": rf_predictions.tolist(),
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("predict_rf failed")
        raise HTTPException(status_code=500, detail="predict rf failed.") from exc


@app.post("/predict/lr/")
async def predict_lr(file: UploadFile = File(...)):
    """Predict fraud using the Logistic Regression model."""
    _require_loaded(lr_model, "lr_model")
    _require_loaded(scaler, "scaler")
    try:
        df = await _read_tabular_upload(file)
        if "Class" in df.columns:
            df = df.drop(columns=["Class"])

        X_scaled = scaler.transform(df)
        lr_predictions = lr_model.predict(X_scaled)
        return {
            "lr_fraud_count": int(np.sum(lr_predictions)),
            "lr_predictions": lr_predictions.tolist(),
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("predict_lr failed")
        raise HTTPException(status_code=500, detail="predict lr failed.") from exc


@app.post("/predict/nn/")
async def predict_nn(file: UploadFile = File(...)):
    """Predict fraud using the Neural Network model."""
    _require_loaded(scaler, "scaler")
    _require_loaded(nn_model, "nn_model")
    try:
        df = await _read_tabular_upload(file)
        if "Class" in df.columns:
            df = df.drop(columns=["Class"])

        X_scaled = scaler.transform(df)
        # Support either a raw model or a (model, metadata) tuple returned by legacy helpers
        active_nn = nn_model[0] if isinstance(nn_model, tuple) else nn_model
        nn_predictions = (active_nn.predict(X_scaled) > 0.5).astype("int32")
        return {
            "nn_fraud_count": int(np.sum(nn_predictions)),
            "nn_predictions": nn_predictions.flatten().tolist(),
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("predict_nn failed")
        raise HTTPException(status_code=500, detail="predict nn failed.") from exc


@app.post("/predict/log/")
async def predict_log(file: UploadFile = File(...)):
    """Predict fraud using the Logistic Regression model and return accuracy details."""
    _require_loaded(lr1_model, "lr1_model")
    _require_loaded(scaler, "scaler")
    try:
        df = await _read_tabular_upload(file)
        if "Class" not in df.columns:
            return {"error": "The input file must contain a 'Class' column."}

        X_test = df.drop(columns=["Class"])
        y_test = df["Class"]
        X_scaled = scaler.transform(X_test)

        y_pred = lr1_model.predict(X_scaled)
        test_accuracy = float(np.round((y_pred == y_test).mean(), 4))
        fraud_detected_test = int(np.sum(y_pred))
        total_fraud_present_test = int(np.sum(y_test))

        logger.info("Test Accuracy: %.4f", test_accuracy)
        logger.info("Fraud Predictions in Test Set: %d/%d", fraud_detected_test, total_fraud_present_test)

        return {
            "test_accuracy": test_accuracy,
            "fraud_detected_test": fraud_detected_test,
            "total_fraud_present_test": total_fraud_present_test,
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("predict_log failed")
        raise HTTPException(status_code=500, detail="predict log failed.") from exc


@app.post("/evaluate_nn/")
async def evaluate_nn(file: UploadFile = File(...)):
    """Evaluate the neural network model and return classification metrics."""
    _require_loaded(nn_model_1, "nn_model_1")
    _require_loaded(scaler1, "scaler1")
    try:
        df = await _read_tabular_upload(file)
        y_test = df["Class"]
        X_test = df.drop(columns=["Class"])

        X_scaled = scaler1.transform(X_test)
        y_pred_proba = nn_model_1.predict(X_scaled).flatten()
        y_pred = (y_pred_proba >= 0.5).astype(int)

        return {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred)),
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("evaluate_nn failed")
        raise HTTPException(status_code=500, detail="evaluate nn failed.") from exc


@app.post("/evaluate/")
async def evaluate(file: UploadFile = File(...)):
    """Evaluate configured models and return classification reports."""
    _require_loaded(evaluate_model, "evaluate_model")
    _require_loaded(scaler, "scaler")
    try:
        df = await _read_tabular_upload(file)
        y_test = df["Class"]
        X_test = df.drop(columns=["Class"])

        X_scaled = scaler.transform(X_test)
        return evaluate_model(X_scaled, y_test)
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid upload or data: {exc}") from exc
    except Exception as exc:
        logger.exception("evaluate failed")
        raise HTTPException(status_code=500, detail="evaluate failed.") from exc


@app.post("/train_model/")
async def train_model(file: UploadFile = File(...)):
    """Receive a CSV file, train a balanced Logistic Regression model, and save artifacts."""
    try:
        logger.info("Received training upload: %s", file.filename)

        # Bound memory use and parse directly; never trust the client filename as a path.
        try:
            content = await read_limited_upload(file)
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        credit_card_data = pd.read_csv(io.BytesIO(content))

        if "Class" not in credit_card_data.columns:
            logger.error("Missing 'Class' column in CSV file.")
            raise HTTPException(status_code=400, detail="CSV must contain a 'Class' column.")

        if not credit_card_data["Class"].isin([0, 1]).all():
            raise HTTPException(status_code=400, detail="'Class' must contain only 0 or 1.")

        legit = credit_card_data[credit_card_data.Class == 0]
        fraud = credit_card_data[credit_card_data.Class == 1]
        if len(fraud) < 5 or len(legit) < len(fraud):
            raise HTTPException(
                status_code=400,
                detail="Training data needs at least five fraud samples and at least as many legitimate samples.",
            )
        logger.info("Legit Transactions: %d, Fraud Transactions: %d", len(legit), len(fraud))

        if len(legit) < len(fraud):
            raise HTTPException(
                status_code=400,
                detail="Not enough legitimate transactions to balance the dataset.",
            )

        legit_sample = legit.sample(n=len(fraud), random_state=42)
        new_df = pd.concat([legit_sample, fraud], axis=0).sample(frac=1, random_state=42)

        X = new_df.drop(columns="Class", axis=1)
        Y = new_df["Class"]

        X_train_raw, X_test_raw, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, stratify=Y, random_state=2
        )
        local_scaler = StandardScaler()
        X_train = local_scaler.fit_transform(X_train_raw)
        X_test = local_scaler.transform(X_test_raw)

        logger.info("Training Logistic Regression model...")
        model = LogisticRegression(max_iter=500)
        model.fit(X_train, Y_train)
        # Publish artifacts only after training completes successfully.
        joblib.dump(local_scaler, "scaler.pkl")
        joblib.dump(model, "logistic_model.pkl")

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)
        train_accuracy = float(accuracy_score(Y_train, train_predictions))
        test_accuracy = float(accuracy_score(Y_test, test_predictions))
        fraud_detected_test = int(np.sum(test_predictions))
        total_fraud_present_test = int(np.sum(Y_test))

        logger.info("Train Accuracy: %.4f, Test Accuracy: %.4f", train_accuracy, test_accuracy)
        logger.info("Fraud Detected in Test Set: %d/%d", fraud_detected_test, total_fraud_present_test)

        return {
            "train_accuracy": round(train_accuracy, 4),
            "test_accuracy": round(test_accuracy, 4),
            "fraud_detected_test": fraud_detected_test,
            "total_fraud_present_test": total_fraud_present_test,
        }
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid training data: {exc}") from exc
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail="Model training failed.") from exc

