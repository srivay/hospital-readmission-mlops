"""
app.py — Stage 4.1: FastAPI inference service.
Implement GET /health and POST /predict, then demonstrate it from the operations notebook.

Run:  uvicorn app:app --reload
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from typing import Any

import joblib
import mlflow
import mlflow.sklearn





import config as cfg


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
THRESHOLD = 0.5



import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.pkl"
INPUT_COLUMNS_PATH = ARTIFACTS / "input_columns.json"
PREDICTION_LOG_PATH = ARTIFACTS / "predictions.log"

THRESHOLD = 0.5


app = FastAPI(title="Hospital Readmission Predictor", version="1.0")


class PredictRequest(BaseModel):
    features: dict = Field(..., description="Raw encounter features (column -> value)")


# TODO (Stage 4.1):
# - Lazily load artifacts/best_model.pkl and artifacts/input_columns.json.
# - GET  /health  -> {"status": ..., "model_loaded": bool}.
# - POST /predict -> align the incoming features to the training columns (missing -> NaN; the
#   pipeline imputes), return {"readmission_probability", "readmitted_30d", "threshold"}.
#   Validate the payload (reject an empty features dict with 422) and log every prediction to
#   artifacts/predictions.log (governance). Note: JSON has no NaN, so clients send null / omit fields.


@lru_cache(maxsize=1)
def load_artifacts():
    """
    Lazily load the fitted preprocessing + classifier pipeline and
    the exact input-column list created during Stage 3.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}"
        )

    if not INPUT_COLUMNS_PATH.exists():
        raise FileNotFoundError(
            f"Input-column artifact not found: {INPUT_COLUMNS_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    input_columns = json.loads(
        INPUT_COLUMNS_PATH.read_text(encoding="utf-8")
    )

    if not isinstance(input_columns, list) or len(input_columns) == 0:
        raise ValueError(
            "input_columns.json must contain a non-empty list."
        )

    return model, input_columns


@app.get("/health")
def health():
    """
    Confirm that the API can load the saved production model.
    """

    try:
        load_artifacts()

        return {
            "status": "ok",
            "model_loaded": True
        }

    except Exception as exc:
        return {
            "status": "error",
            "model_loaded": False,
            "detail": str(exc)
        }


@app.post("/predict")
def predict(request: PredictRequest):
    """
    Predict the probability and label for 30-day readmission.

    Missing or null fields are converted to NaN and handled by
    the imputers inside the fitted model pipeline.
    """

    # Reject a completely empty features dictionary
    if not request.features:
        raise HTTPException(
            status_code=422,
            detail="The features dictionary must not be empty."
        )

    try:
        model, input_columns = load_artifacts()

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifacts could not be loaded: {exc}"
        ) from exc

    # Align incoming fields to the exact training-column order.
    # Extra fields are ignored and omitted fields become NaN.
    aligned_features = {}

    for column in input_columns:
        value = request.features.get(column, np.nan)

        if value is None:
            value = np.nan

        aligned_features[column] = value

    # Object dtype allows categorical missing values to be imputed
    # with the fitted categorical pipeline.
    input_frame = pd.DataFrame(
        [aligned_features],
        columns=input_columns,
        dtype=object
    )

    try:
        probability = float(
            model.predict_proba(input_frame)[0, 1]
        )

        predicted_label = int(
            probability >= THRESHOLD
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {exc}"
        ) from exc

    response = {
        "readmission_probability": round(probability, 6),
        "readmitted_30d": predicted_label,
        "threshold": THRESHOLD
    }

    # Governance evidence: log every successful prediction
    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    log_record = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "readmission_probability": response[
            "readmission_probability"
        ],
        "readmitted_30d": predicted_label,
        "threshold": THRESHOLD,
        "received_feature_count": len(request.features),
        "expected_feature_count": len(input_columns)
    }

    with PREDICTION_LOG_PATH.open(
        "a",
        encoding="utf-8"
    ) as log_file:
        log_file.write(
            json.dumps(log_record) + "\n"
        )

    return response