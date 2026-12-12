from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = PROJECT_DIR / "models" / "churn_pipeline.joblib"
METADATA_FILE = PROJECT_DIR / "models" / "model_metadata.joblib"
DATABASE_FILE = PROJECT_DIR / "churn_history.db"

app = FastAPI(title="Telco Customer Churn API", version="1.1.0")

# Load the fitted preprocessing and classifier pipeline once when the API starts.
model = joblib.load(MODEL_FILE)
model_metadata = joblib.load(METADATA_FILE) if METADATA_FILE.exists() else {
    "model_name": "Trained classifier",
    "threshold": 0.5,
}


def initialize_database():
    with sqlite3.connect(DATABASE_FILE) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                churn_probability REAL NOT NULL,
                churn_risk TEXT NOT NULL,
                threshold REAL NOT NULL,
                model_name TEXT NOT NULL,
                customer_json TEXT NOT NULL
            )
            """
        )


initialize_database()


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=100)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():
    return {"message": "Telco Customer Churn API", "docs": "/docs", "ui": "/ui"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/ui")
def ui():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/predict")
def predict(customer: Customer):
    customer_data = customer.model_dump()
    customer_row = pd.DataFrame([customer_data])
    churn_probability = float(model.predict_proba(customer_row)[0][1])
    threshold = float(model_metadata["threshold"])
    churn_risk = "high" if churn_probability >= threshold else "low"
    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DATABASE_FILE) as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions (
                created_at, churn_probability, churn_risk, threshold, model_name, customer_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                churn_probability,
                churn_risk,
                threshold,
                model_metadata["model_name"],
                json.dumps(customer_data),
            ),
        )
        prediction_id = cursor.lastrowid

    return {
        "id": prediction_id,
        "created_at": created_at,
        "churn_probability": round(churn_probability, 4),
        "churn_risk": churn_risk,
        "threshold": threshold,
        "model": model_metadata["model_name"],
        "note": "Educational prediction using the IBM Telco sample dataset.",
    }


@app.get("/predictions")
def get_predictions(limit: int = Query(default=10, ge=1, le=100)):
    with sqlite3.connect(DATABASE_FILE) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, created_at, churn_probability, churn_risk, threshold,
                   model_name, customer_json
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    records = []
    for row in rows:
        record = dict(row)
        customer_data = json.loads(record.pop("customer_json"))
        record.update(
            {
                "tenure": customer_data["tenure"],
                "contract": customer_data["Contract"],
                "monthly_charges": customer_data["MonthlyCharges"],
            }
        )
        records.append(record)
    return records
