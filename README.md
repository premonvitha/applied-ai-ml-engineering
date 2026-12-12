# Applied AI/ML Engineering

A hands-on workspace for learning applied AI/ML engineering through end-to-end projects. Projects may range from focused prototypes to production-style demos; each project README describes its scope and limitations.

## Current project

### [FastAPI Churn Prediction](fastapi-ml/churn-prediction/README.md)

A telecom churn classification app that combines a FastAPI backend, a trained scikit-learn pipeline, SQLite prediction history, and a browser dashboard. It uses the IBM Telco Customer Churn sample dataset.

**Current status:** pushed to GitHub on **December 12, 2026**. The project compares classifiers with stratified cross-validation, serves predictions through FastAPI, validates requests with Pydantic, and records assessments in SQLite.

## What I practiced

- API basics: HTTP requests, routes, JSON, status codes, and FastAPI validation
- Backend flow: Uvicorn/ASGI, endpoint handling, model inference, and SQLite persistence
- ML workflow: data inspection, cleaning, supervised binary classification, train/test splitting, cross-validation, model comparison, and threshold selection
- Frontend-to-backend requests with JavaScript `fetch()`
- API testing with pytest and FastAPI's `TestClient`
- Windows virtual environments and development in Visual Studio Code

See the [Churn Prediction project README](fastapi-ml/churn-prediction/README.md) for setup, architecture, dataset details, model results, screenshots, and test commands.
