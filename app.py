"""Flask web application for Real-Time Phishing URL Scanning."""

from __future__ import annotations

import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request

from feature_extractor import FEATURE_NAMES, extract_url_features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "phishing_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

app = Flask(__name__)


def load_model_and_metadata() -> tuple[Any, dict[str, Any]]:
    """Load the trained Random Forest classifier and optional metadata."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run 'python train_model.py' first."
        )

    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)

    metadata: dict[str, Any] = {
        "algorithm": "Random Forest Classifier",
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
    }
    if METADATA_PATH.exists():
        try:
            saved_meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            metadata.update(saved_meta)
        except json.JSONDecodeError:
            pass

    return model, metadata


MODEL, MODEL_METADATA = load_model_and_metadata()


def classify_risk_level(risk_probability: float) -> str:
    """Map risk percentage (0-100) to a human-readable severity tier."""
    if risk_probability >= 70.0:
        return "High"
    if risk_probability >= 40.0:
        return "Medium"
    return "Low"


@app.route("/", methods=["GET"])
def index():
    """Render the PhishGuard cybersecurity scanner dashboard."""
    accuracy_pct = (
        f"{MODEL_METADATA['accuracy'] * 100:.1f}%"
        if isinstance(MODEL_METADATA.get("accuracy"), (int, float))
        else None
    )
    return render_template("index.html", accuracy_pct=accuracy_pct)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint reporting server and model readiness."""
    return jsonify(
        {
            "status": "ok",
            "model_loaded": MODEL is not None,
            "model_info": {
                "algorithm": MODEL_METADATA.get("algorithm", "Random Forest Classifier"),
                "accuracy": MODEL_METADATA.get("accuracy"),
                "roc_auc": MODEL_METADATA.get("roc_auc"),
                "feature_count": len(FEATURE_NAMES),
            },
        }
    )


@app.route("/scan", methods=["POST"])
def scan_url():
    """Extract lexical URL features and return phishing prediction, risk score, and signals."""
    payload = request.get_json(silent=True)
    if payload is None:
        raw_url = request.form.get("url", "")
    else:
        raw_url = payload.get("url", "")

    if not isinstance(raw_url, str) or not raw_url.strip():
        return jsonify({"error": "Please provide a valid non-empty 'url' string."}), 400

    try:
        extracted = extract_url_features(raw_url)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    feature_frame = pd.DataFrame([extracted["values"]], columns=FEATURE_NAMES)
    probabilities = MODEL.predict_proba(feature_frame)[0]
    classes = list(MODEL.classes_)

    phish_idx = classes.index(1) if 1 in classes else 1
    legit_idx = classes.index(0) if 0 in classes else 0

    risk_prob = round(float(probabilities[phish_idx]) * 100.0, 1)
    legit_prob = round(float(probabilities[legit_idx]) * 100.0, 1)
    pred_label = int(MODEL.predict(feature_frame)[0])
    prediction = "Phishing" if pred_label == 1 else "Legitimate"

    return jsonify(
        {
            "url": raw_url.strip(),
            "normalized_url": extracted["normalized_url"],
            "hostname": extracted["hostname"],
            "prediction": prediction,
            "label": pred_label,
            "risk_probability": risk_prob,
            "legitimate_probability": legit_prob,
            "risk_level": classify_risk_level(risk_prob),
            "triggered_signals": extracted["triggered_signals"],
            "features": extracted["features"],
            "model_info": {
                "algorithm": MODEL_METADATA.get("algorithm", "Random Forest Classifier"),
                "accuracy": MODEL_METADATA.get("accuracy"),
                "feature_count": len(FEATURE_NAMES),
            },
            "scanned_at": datetime.now(timezone.utc).isoformat(),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
