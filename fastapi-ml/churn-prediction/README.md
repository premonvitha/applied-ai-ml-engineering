# ChurnLens — Customer Churn Risk Explorer

ChurnLens is my learning project for understanding how a web interface, a FastAPI backend, and a machine learning model work together. A user enters a telecom customer profile; the API validates it, runs a saved classification pipeline, returns a churn estimate, and stores the assessment in SQLite.

This project is for learning and portfolio demonstration. It uses a public historical sample, not live telecom data, and its scores should not be used for real customer decisions.

## Problem statement

A telecom retention team wants to identify customers who may be more likely to leave and decide whom to contact first. The target column `Churn` contains `Yes` or `No`, so this is a supervised binary classification problem.

The dataset is a single snapshot with one row per customer. The project predicts a customer-level class probability; it does not perform time-series forecasting or recursive forecasts.

## Technology stack

- Python 3.11
- FastAPI for HTTP routes and request validation
- Uvicorn as the development web server
- Pydantic for validating JSON request bodies
- pandas for CSV and model input data
- scikit-learn, XGBoost, and LightGBM for model comparison
- joblib for saving/loading the fitted model pipeline and metadata
- SQLite for storing prediction history
- HTML, CSS, and JavaScript `fetch()` for the dashboard
- pytest and FastAPI `TestClient` for API tests
- Visual Studio Code on Windows for development

## User interface preview

### Model prediction

![ChurnLens model prediction output](docs/images/model_prediction_output.png)

### Prediction history database

![SQLite prediction history](docs/images/database.png)

## Request flow

1. The browser form collects 19 customer features and sends JSON to `POST /predict`.
2. FastAPI validates the values with the Pydantic `Customer` schema. Invalid values receive HTTP 422.
3. The endpoint turns the input into a one-row pandas DataFrame.
4. The saved scikit-learn pipeline applies its fitted preprocessing and produces a churn probability.
5. The API compares the probability with the saved threshold and returns JSON.
6. The API stores the assessment in SQLite. The dashboard reads recent records from `GET /predictions`.

Uvicorn listens for HTTP requests and passes them to the FastAPI application. FastAPI defines the routes and their behavior.

### Backend request lifecycle

```text
Browser UI
   │ HTTP request
   ▼
Uvicorn (ASGI server)
   │ ASGI scope, receive, send
   ▼
FastAPI middleware
   │
   ▼
Route matching
   │
   ▼
Pydantic request validation
   │
   ▼
Endpoint function
   ├── pandas row → saved ML pipeline → churn probability
   └── SQLite → save prediction / load history
   │
   ▼
JSON response → browser UI
```

This diagram shows the components this project currently uses. It runs locally with Uvicorn and SQLite. It does not currently include Nginx/load balancing, Redis, a separate repository/service layer, or production hosting. FastAPI supports middleware and dependency injection, but the current routes do not define custom middleware or dependencies. Those are useful next concepts to practice as the project grows.

### What happens inside FastAPI

1. The browser sends an HTTP request to the Uvicorn server.
2. Uvicorn speaks ASGI and passes the request into the FastAPI application.
3. FastAPI middleware, if configured, can process the request before and after the route. This project currently uses FastAPI's built-in middleware behavior and has no custom middleware.
4. FastAPI matches the HTTP method and URL to a route, such as `POST /predict`.
5. For `POST /predict`, FastAPI uses the `Customer` Pydantic model to parse and validate the JSON body. A wrong category or invalid type produces a 422 response before the endpoint function runs.
6. The endpoint converts the validated model into a pandas row, calls the already-loaded ML pipeline, and writes the result to SQLite.
7. FastAPI serializes the returned Python dictionary as JSON. Uvicorn sends the HTTP response back to the browser.

Dependency injection is a FastAPI feature for providing shared resources, such as a database connection or authenticated user, to endpoint functions through `Depends`. This version uses direct helper calls and SQLite contexts, so it does not yet use `Depends`.

### HTTP methods and CRUD

CRUD means Create, Read, Update, and Delete. HTTP methods usually map to these actions:

| CRUD action | Common HTTP method | Meaning |
|---|---|---|
| Create | `POST` | Submit data to create a resource or trigger processing |
| Read | `GET` | Retrieve a resource or collection |
| Update | `PUT` or `PATCH` | Replace a resource or update selected fields |
| Delete | `DELETE` | Remove a resource |

The current API implements **Create** and **Read** for prediction assessments. It does not yet implement update or delete routes.

## Dataset

The project uses IBM's public Telco Customer Churn sample:

- [IBM source repository](https://github.com/IBM/telco-customer-churn-on-icp4d)
- CSV path in this project: `data/Telco-Customer-Churn.csv`

The file has 7,043 customer records and 21 columns. The target is `Churn`; `customerID` is excluded from model features because it is only an identifier. Inspection found 11 blank `TotalCharges` values. Each row had `tenure = 0`, so the training code converts those blank charges to zero and leaves the source CSV unchanged.

## Model training and evaluation

Run `model/train_model.py` to compare Logistic Regression, Random Forest, Extra Trees, SVC, XGBoost, and LightGBM. It uses a stratified 80/20 train/test split. Candidate models are ranked by mean ROC-AUC from five-fold stratified cross-validation on the training portion. Preprocessing is inside each model pipeline, so each fold learns imputers, scaling, and category encoding from that fold's training rows.

The current run selected Logistic Regression:

- Mean training cross-validation ROC-AUC: **0.846**
- Held-out test ROC-AUC: **0.842**
- Test churn precision: **0.510**
- Test churn recall: **0.781**
- Threshold selected from out-of-fold training scores: **0.5032**, targeting at least 80% training out-of-fold recall

These results come from one random split of a historical sample. They do not show future-month performance. The selected threshold is a learning choice for this demo, not a validated business operating threshold.

The script writes generated artifacts to `models/`:

- `churn_pipeline.joblib`
- `model_metadata.joblib`

## Windows setup in VS Code

Open `E:\FAST_API\fast-api\Fast-Api-ML\churn-app` as a folder in Visual Studio Code. Open **Terminal → New Terminal** and use PowerShell.

Create and activate a virtual environment in the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for this terminal session, allow it for the current process and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the downloaded CSV at:

```text
data\Telco-Customer-Churn.csv
```

Train the model and create its artifacts:

```powershell
python .\model\train_model.py
```

Start the API from the project root:

```powershell
python -m uvicorn App.main:app --reload
```

Open the dashboard at [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui), or explore and call the endpoints in [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Stop Uvicorn with `Ctrl+C` in its terminal.

## API routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Welcome response and useful links |
| GET | `/health` | Check that the API and model are available |
| GET | `/ui` | Serve the dashboard |
| POST | `/predict` | Validate a customer, predict churn probability, and save the assessment |
| GET | `/predictions?limit=10` | Return recent assessments; limit must be 1–100 |

`POST /predict` is a create-style operation: its main purpose is to run inference, and it also creates a saved assessment record. The response contains the record ID, timestamp, probability, risk label, threshold, and model name. `GET /predictions` reads the newest stored assessments. The `limit` query parameter controls how many records are returned. There are currently no `PUT`, `PATCH`, or `DELETE` endpoints.

### HTTP concepts in this API

- **Path:** `/predictions` identifies the collection; `/health` identifies a health-check route.
- **Method:** `GET` reads; `POST` submits customer features for prediction and saves the result.
- **Request body:** JSON sent to `POST /predict`.
- **Query parameter:** `limit` in `/predictions?limit=10`.
- **Response body:** JSON returned by the endpoint.
- **Status code:** `200` means the request succeeded; `422` means request validation failed.
- **Endpoint/route:** a method + path pair, for example `POST /predict`.

Prediction history is stored locally in `churn_history.db` and is created automatically when the API starts.

## Tests

From the project root with the virtual environment active:

```powershell
python -m pytest .\tests\test_api.py -q
```

The tests cover the health route, prediction response and persistence, invalid categories, and history limit validation.

## What I learned

- An API lets programs exchange requests and responses over HTTP.
- FastAPI maps Python functions to routes and uses type hints/Pydantic models to validate incoming JSON.
- Uvicorn runs the app as a server; `python main.py` by itself would not keep a server listening.
- GET requests commonly retrieve information; POST requests commonly submit data for processing.
- A 200 status indicates a successful request; 422 indicates the submitted data failed validation.
- A scikit-learn pipeline keeps preprocessing and prediction together.
- A stratified split preserves class proportions, while cross-validation helps compare models using training data.
- SQLite persists records between API requests and server restarts.
- Browser JavaScript `fetch()` sends requests and updates the page with API responses.

## Project layout

```text
churn-app/
├── App/
│   ├── index.html
│   └── main.py
├── data/
│   └── Telco-Customer-Churn.csv
├── model/
│   ├── inspect_data.py
│   └── train_model.py
├── models/                 # Generated model artifacts; ignored by Git
├── tests/
│   └── test_api.py
├── requirements.txt
└── README.md
```

