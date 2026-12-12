from fastapi.testclient import TestClient

from App.main import app

client = TestClient(app)

VALID_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
    "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 65.5, "TotalCharges": 786.0,
}


def test_health_reports_loaded_model():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_prediction_is_saved_and_returned_in_history():
    response = client.post("/predict", json=VALID_CUSTOMER)
    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["churn_risk"] in {"high", "low"}
    assert 0 <= result["threshold"] <= 1
    assert result["model"]
    assert result["id"]

    history_response = client.get("/predictions?limit=5")
    assert history_response.status_code == 200
    saved_record = next(item for item in history_response.json() if item["id"] == result["id"])
    assert saved_record["churn_risk"] == result["churn_risk"]
    assert saved_record["contract"] == VALID_CUSTOMER["Contract"]
    assert saved_record["tenure"] == VALID_CUSTOMER["tenure"]


def test_invalid_category_returns_422():
    customer = {**VALID_CUSTOMER, "Contract": "weekly"}
    response = client.post("/predict", json=customer)
    assert response.status_code == 422


def test_history_limit_validation():
    response = client.get("/predictions?limit=0")
    assert response.status_code == 422
