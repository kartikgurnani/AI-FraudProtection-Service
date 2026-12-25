"""CLI utility for batch fraud detection on CSV or Excel transaction files.

Supports explicit command-line flags (``--input``, ``--model``, ``--scaler``,
``--threshold``, ``--output``) while preserving an interactive prompt fallback
when ``--input`` is omitted.
"""

import argparse
import logging
from pathlib import Path
import sys
from typing import Any, List, Optional, Tuple

from risk_scoring import classify_risk_level, validate_threshold

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Optional legacy helper module (absent in clean checkouts)
try:
    from model import load_trained_model as _legacy_load_trained_model
except ImportError:
    _legacy_load_trained_model = None

# Candidate model filenames searched when --model is not explicitly supplied
DEFAULT_MODEL_CANDIDATES = (
    "logistic_model_test3.pkl",
    "fraud_detection_model.pkl",
    "fraud_detection_rf.pkl",
    "fraud_detection_logreg.pkl",
)
DEFAULT_SCALER_PATH = "scaler.pkl"


def _load_joblib_artifact(path: Path, label: str) -> Any:
    """Load a joblib artifact from disk with clear error reporting."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} artifact not found: {path}")
    import joblib

    return joblib.load(path)


def load_model(model_path: Optional[str] = None) -> Tuple[Any, str]:
    """Load the requested model, falling back to legacy helper or default artifacts."""
    if model_path:
        resolved = Path(model_path)
        return _load_joblib_artifact(resolved, "Model"), str(resolved)

    if _legacy_load_trained_model is not None:
        model = _legacy_load_trained_model()
        if model is not None:
            return model, "model.load_trained_model()"

    base_dir = Path(__file__).resolve().parent
    for candidate in DEFAULT_MODEL_CANDIDATES:
        for search_path in (Path(candidate), base_dir / candidate):
            if search_path.is_file():
                return _load_joblib_artifact(search_path, "Model"), str(search_path)

    checked = ", ".join(DEFAULT_MODEL_CANDIDATES)
    raise FileNotFoundError(
        "No trained model artifact found. "
        f"Pass --model <path> or provide one of: {checked}"
    )


def load_scaler(scaler_path: Optional[str] = None) -> Tuple[Any, str]:
    """Load the fitted feature scaler from ``scaler_path`` or default locations."""
    if scaler_path:
        resolved = Path(scaler_path)
        return _load_joblib_artifact(resolved, "Scaler"), str(resolved)

    base_dir = Path(__file__).resolve().parent
    for search_path in (Path(DEFAULT_SCALER_PATH), base_dir / DEFAULT_SCALER_PATH):
        if search_path.is_file():
            return _load_joblib_artifact(search_path, "Scaler"), str(search_path)

    raise FileNotFoundError(
        "Scaler artifact not found. "
        f"Pass --scaler <path> or provide {DEFAULT_SCALER_PATH}."
    )


def load_transactions(file_path: str) -> Any:
    """Load a CSV or Excel transaction dataset with clear path validation."""
    resolved = Path(file_path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Transaction file not found: {resolved}")

    try:
        from preprocess import load_data

        return load_data(str(resolved))
    except ImportError:
        import pandas as pd

        suffix = resolved.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(resolved)
        if suffix in {".xls", ".xlsx"}:
            return pd.read_excel(resolved)
        raise ValueError(
            "Unsupported file format. Provide a CSV or Excel file."
        ) from None


def detect_fraud(
    model: Any,
    scaler: Any,
    data: Any,
    threshold: float = 0.5,
) -> Tuple[int, Any]:
    """Predict fraudulent transactions using ``model`` and ``scaler``.

    Uses ``predict_proba`` with ``threshold`` when supported by the model, and
    attaches ``fraud_probability`` and ``risk_level`` columns to flagged rows.
    """
    cutoff = validate_threshold(threshold)
    cleaned = data.dropna().copy()
    if len(cleaned) == 0:
        return 0, cleaned.iloc[0:0].copy()

    features = (
        cleaned.drop(columns=["Class"]) if "Class" in cleaned.columns else cleaned
    )
    X_scaled = scaler.transform(features)

    probabilities: Optional[List[float]] = None
    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(X_scaled)
        probabilities = [
            float(row[1]) if len(row) > 1 else float(row[0]) for row in raw_probs
        ]
        predictions = [1 if prob >= cutoff else 0 for prob in probabilities]
    else:
        raw_preds = model.predict(X_scaled)
        predictions = [1 if int(val) == 1 else 0 for val in raw_preds]

    fraud_indices = [idx for idx, pred in enumerate(predictions) if pred == 1]
    fraud_transactions = cleaned.iloc[fraud_indices].copy()

    if probabilities is not None and len(fraud_indices) > 0:
        flagged_probs = [round(probabilities[idx], 6) for idx in fraud_indices]
        fraud_transactions["fraud_probability"] = flagged_probs
        fraud_transactions["risk_level"] = [
            classify_risk_level(prob) for prob in flagged_probs
        ]

    return len(fraud_transactions), fraud_transactions


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the fraud detection CLI."""
    parser = argparse.ArgumentParser(
        description="Run batch fraud detection on a CSV or Excel transaction file."
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="input_path",
        help="Path to the input CSV or Excel file (prompts interactively if omitted).",
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="model_path",
        help="Path to a trained joblib model artifact.",
    )
    parser.add_argument(
        "-s",
        "--scaler",
        dest="scaler_path",
        help="Path to a fitted joblib scaler artifact (defaults to scaler.pkl).",
    )
    parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=0.5,
        help=(
            "Fraud probability threshold in (0, 1] for models "
            "supporting predict_proba."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        help="Optional CSV path to export detected fraudulent transactions.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the CLI fraud detection workflow and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        threshold = validate_threshold(args.threshold)
        model, model_source = load_model(args.model_path)
        logger.info("Loaded model from %s", model_source)

        scaler, scaler_source = load_scaler(args.scaler_path)
        logger.info("Loaded scaler from %s", scaler_source)

        file_path = (args.input_path or input("Enter file path (CSV/Excel): ")).strip()
        if not file_path:
            raise ValueError("Input file path cannot be empty.")

        logger.info("Loading transaction data from %s...", file_path)
        data = load_transactions(file_path)

        logger.info("Detecting fraudulent transactions (threshold=%.2f)...", threshold)
        fraud_count, fraud_transactions = detect_fraud(
            model, scaler, data, threshold=threshold
        )

        print(f"Total Fraudulent Transactions Detected: {fraud_count}")
        if fraud_count > 0:
            preferred_cols = [
                col
                for col in (
                    "Time",
                    "Amount",
                    "Class",
                    "fraud_probability",
                    "risk_level",
                )
                if col in fraud_transactions.columns
            ]
            print("Fraudulent Transactions:")
            if preferred_cols:
                print(fraud_transactions[preferred_cols])
            else:
                print(fraud_transactions)

            if args.output_path:
                output_file = Path(args.output_path).expanduser()
                output_file.parent.mkdir(parents=True, exist_ok=True)
                fraud_transactions.to_csv(output_file, index=False)
                logger.info("Exported flagged transactions to %s", output_file)
        else:
            print("No fraudulent transactions detected.")
        return 0
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user.")
        return 130
    except Exception as exc:
        logger.error("Fraud detection failed: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
