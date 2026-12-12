from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "churn_pipeline.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.joblib"
TARGET = "Churn"
MIN_TARGET_RECALL = 0.80


def main():
    df = pd.read_csv(DATA_FILE)

    # Convert charge columns to numeric.
    # The 11 blank TotalCharges values become zero because their tenure is zero.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # Predict Churn from customer information. customerID is only an identifier,
    # so it should not be used as a model feature.
    X = df.drop(columns=[TARGET, "customerID"])
    y = df[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Churn contains missing or unexpected labels")

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Keep the test split untouched while comparing settings on training data.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )),
            ]
        ),
        "Extra Trees": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", ExtraTreesClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )),
            ]
        ),
        "SVC": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", SVC(
                    C=1.0,
                    class_weight="balanced",
                    probability=True,
                    random_state=42,
                )),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", XGBClassifier(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    scale_pos_weight=1.0,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                )),
            ]
        ),
        "LightGBM": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LGBMClassifier(
                    n_estimators=300,
                    max_depth=-1,
                    learning_rate=0.05,
                    class_weight="balanced",
                    random_state=42,
                    verbosity=-1,
                    n_jobs=-1,
                )),
            ]
        ),
    }
    scoring = {
        "roc_auc": "roc_auc",
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
    }
    candidate_results = []

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows held back until final evaluation: {len(X_test)}")
    print("\n5-fold stratified cross-validation on training data:")
    for name, candidate in candidates.items():
        if name == "XGBoost":
            # Calculate class weight separately from each fold's training labels.
            fold_scores = {metric: [] for metric in scoring}
            for fold_train_idx, fold_valid_idx in folds.split(X_train, y_train):
                fold_X_train = X_train.iloc[fold_train_idx]
                fold_X_valid = X_train.iloc[fold_valid_idx]
                fold_y_train = y_train.iloc[fold_train_idx]
                fold_y_valid = y_train.iloc[fold_valid_idx]
                positive = int(fold_y_train.sum())
                negative = len(fold_y_train) - positive
                fold_model = clone(candidate).set_params(
                    classifier__scale_pos_weight=negative / positive
                )
                fold_model.fit(fold_X_train, fold_y_train)
                fold_probabilities = fold_model.predict_proba(fold_X_valid)[:, 1]
                fold_predictions = (fold_probabilities >= 0.5).astype(int)
                fold_scores["roc_auc"].append(
                    roc_auc_score(fold_y_valid, fold_probabilities)
                )
                fold_scores["recall"].append(
                    recall_score(fold_y_valid, fold_predictions, zero_division=0)
                )
                fold_scores["precision"].append(
                    precision_score(fold_y_valid, fold_predictions, zero_division=0)
                )
                fold_scores["f1"].append(
                    f1_score(fold_y_valid, fold_predictions, zero_division=0)
                )
            means = {metric: sum(values) / len(values) for metric, values in fold_scores.items()}
        else:
            scores = cross_validate(candidate, X_train, y_train, cv=folds, scoring=scoring)
            means = {metric: scores[f"test_{metric}"].mean() for metric in scoring}
        candidate_results.append((name, candidate, means))
        print(
            f"{name}: ROC-AUC={means['roc_auc']:.3f}, "
            f"recall={means['recall']:.3f}, precision={means['precision']:.3f}, "
            f"F1={means['f1']:.3f}"
        )

    # Choose by cross-validated ROC-AUC, then fit only on the training split.
    best_name, model, best_cv = max(
        candidate_results, key=lambda result: result[2]["roc_auc"]
    )
    if best_name == "XGBoost":
        positive = int(y_train.sum())
        negative = len(y_train) - positive
        model.set_params(classifier__scale_pos_weight=negative / positive)

    # Generate out-of-fold scores using only training rows. Choose the highest
    # threshold that reaches the target churn recall, reducing unnecessary flags.
    if best_name == "XGBoost":
        oof_probabilities = pd.Series(index=y_train.index, dtype=float)
        for fold_train_idx, fold_valid_idx in folds.split(X_train, y_train):
            fold_X_train = X_train.iloc[fold_train_idx]
            fold_X_valid = X_train.iloc[fold_valid_idx]
            fold_y_train = y_train.iloc[fold_train_idx]
            positive = int(fold_y_train.sum())
            negative = len(fold_y_train) - positive
            fold_model = clone(model).set_params(
                classifier__scale_pos_weight=negative / positive
            )
            fold_model.fit(fold_X_train, fold_y_train)
            oof_probabilities.iloc[fold_valid_idx] = fold_model.predict_proba(fold_X_valid)[:, 1]
    else:
        oof_probabilities = cross_val_predict(
            model,
            X_train,
            y_train,
            cv=folds,
            method="predict_proba",
        )[:, 1]

    threshold_candidates = sorted(set(oof_probabilities))
    eligible_thresholds = [
        float(value)
        for value in threshold_candidates
        if recall_score(y_train, oof_probabilities >= value) >= MIN_TARGET_RECALL
    ]
    threshold = max(eligible_thresholds) if eligible_thresholds else 0.0
    oof_predictions = (oof_probabilities >= threshold).astype(int)
    print(
        f"\nTraining out-of-fold threshold selected for recall >= {MIN_TARGET_RECALL:.0%}: "
        f"{threshold:.4f} (OOF precision={precision_score(y_train, oof_predictions):.3f}, "
        f"recall={recall_score(y_train, oof_predictions):.3f})"
    )

    model.fit(X_train, y_train)
    print(f"\nSelected using training CV ROC-AUC: {best_name}")
    print(f"Selected CV ROC-AUC: {best_cv['roc_auc']:.3f}")

    # Majority-class baseline: predicts "No churn" for every test customer.
    baseline_predictions = pd.Series(0, index=y_test.index)
    print("\nMajority-class baseline on held-out test data:")
    print(f"Accuracy: {accuracy_score(y_test, baseline_predictions):.3f}")
    print(f"Churn recall: {recall_score(y_test, baseline_predictions, zero_division=0):.3f}")

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    print(f"\nSelected model on held-out test data (OOF-selected threshold {threshold:.4f}):")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Churn precision: {precision_score(y_test, predictions):.3f}")
    print(f"Churn recall: {recall_score(y_test, predictions):.3f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}")
    print("\nConfusion matrix (actual rows, predicted columns):")
    print(confusion_matrix(y_test, predictions))
    print("\nClassification report (1 means churn):")
    print(classification_report(y_test, predictions, target_names=["No churn", "Churn"]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(
        {
            "model_name": best_name,
            "threshold": threshold,
            "threshold_selection": f"highest threshold with OOF training recall >= {MIN_TARGET_RECALL:.2f}",
            "selection_metric": "5-fold CV ROC-AUC",
        },
        METADATA_FILE,
    )
    print(f"\nSaved model pipeline to: {MODEL_FILE}")
    print(f"Saved model metadata to: {METADATA_FILE}")


if __name__ == "__main__":
    main()
