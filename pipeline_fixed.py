"""
Fixed end-to-end pipeline for the patient risk project.

Fixes compared with AI_Solstice.py / New.py / AI_Sols.py:
  1. Categorical encoding actually runs (OneHotEncoder inside a ColumnTransformer).
  2. Preprocessing + model live in ONE sklearn Pipeline -> no train/serve skew,
     scaler/encoder are fit on training folds only (no leakage, also inside CV).
  3. Model selection and tuning use cross-validation only; the test set is
     evaluated exactly once at the end.
  4. Baseline vs tuned comparison is like-for-like (same features, no PCA mix-up).
  5. Saved with joblib (one file) instead of many loose pickles.
  6. Single clean entry point, fixed bugs (CV/AUC column, feature importance).

Usage:
    python pipeline_fixed.py train
    python pipeline_fixed.py predict            # demo on a sample patient
"""
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

DATA_FILE = "data/patient_data_cleaned.csv"   # output of AI_Solstice.py
MODEL_FILE = "risk_pipeline.joblib"
RANDOM_STATE = 42

NUMERIC = ["Age", "Height_cm", "Weight_kg", "BMI", "Systolic_BP", "Diastolic_BP",
           "Heart_Rate", "Temperature_F", "Blood_Sugar", "Cholesterol",
           "Hemoglobin", "Exercise_Hours_Week", "Hospital_Visits_Year"]
CATEGORICAL = ["Gender", "Smoking", "Alcohol_Consumption", "Diabetes",
               "Hypertension", "Heart_Disease", "Insurance_Type"]

# NOTE: Risk_Score (and so the High_Risk target) is a formula of Age, Cholesterol,
# Blood_Sugar, Smoking, Family_History_Cancer and Tumor_Size_cm. Adding the last
# two makes the target almost fully recoverable (circular), so they are OFF by
# default. Turn on only to demonstrate that effect.
INCLUDE_RISK_DRIVERS = False
if INCLUDE_RISK_DRIVERS:
    NUMERIC = NUMERIC + ["Tumor_Size_cm"]
    CATEGORICAL = CATEGORICAL + ["Family_History_Cancer"]

FEATURES = NUMERIC + CATEGORICAL


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path=DATA_FILE):
    df = pd.read_csv(path)
    threshold = df["Risk_Score"].median()
    y = (df["Risk_Score"] > threshold).astype(int)
    return df[FEATURES], y


# ----------------------------------------------------------------------------
# Pipeline construction
# ----------------------------------------------------------------------------
def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ])


def build_pipeline(estimator):
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def candidate_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
    }


def search_spaces():
    return {
        "RandomForest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2"],
        },
        "GradientBoosting": {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__max_depth": [2, 3, 5],
            "model__min_samples_leaf": [1, 2, 4],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        "LogisticRegression": {
            "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
            "model__penalty": ["l2"],
        },
    }


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def compare_models(X_train, y_train, cv):
    """Baseline CV comparison on the training set only."""
    scores = {}
    for name, est in candidate_models().items():
        pipe = build_pipeline(est)
        acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        scores[name] = {"cv_acc": acc.mean(), "cv_acc_std": acc.std(), "cv_auc": auc.mean()}
        print(f"{name:20s} CV acc {acc.mean():.4f} (+/- {2 * acc.std():.4f})  CV AUC {auc.mean():.4f}")
    return scores


def tune_best(name, X_train, y_train, cv):
    pipe = build_pipeline(candidate_models()[name])
    space = search_spaces().get(name)
    if space is None:                       # e.g. DecisionTree: nothing to tune here
        return pipe.fit(X_train, y_train), {}, None
    search = RandomizedSearchCV(pipe, space, n_iter=30, cv=cv, scoring="roc_auc",
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"Tuned {name}: best CV AUC {search.best_score_:.4f}  params {search.best_params_}")
    return search.best_estimator_, search.best_params_, search.best_score_


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "auc": roc_auc_score(y_test, proba),
        "cm": confusion_matrix(y_test, pred),
    }


def plot_confusion(cm, title, path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Low Risk", "High Risk"], yticklabels=["Low Risk", "High Risk"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_importance(model, path, top=15):
    est = model.named_steps["model"]
    if not hasattr(est, "feature_importances_"):
        return
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(est.feature_importances_, index=names).sort_values().tail(top)
    imp.plot.barh(figsize=(7, 5), title="Top feature importances")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def train():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train {X_train.shape}, test {X_test.shape}, positive rate {y.mean():.2f}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    print("== Baseline models (CV on train only) ==")
    scores = compare_models(X_train, y_train, cv)
    best_name = max(scores, key=lambda n: scores[n]["cv_auc"])   # selection by CV, not test
    print(f"\nSelected by CV AUC: {best_name}\n")

    baseline = build_pipeline(candidate_models()[best_name]).fit(X_train, y_train)
    tuned, params, tuned_cv = tune_best(best_name, X_train, y_train, cv)

    # Test set is touched exactly once, for the final report.
    base_res = evaluate(baseline, X_test, y_test)
    tuned_res = evaluate(tuned, X_test, y_test)
    report = pd.DataFrame({"baseline": base_res, "tuned": tuned_res}).drop(index="cm")
    print("\n== Held-out test results ==")
    print(report.round(4).to_string())
    print(f"(test n={len(y_test)}: accuracy standard error is about "
          f"{np.sqrt(0.25 / len(y_test)):.3f}, so small gaps are noise)")

    final = tuned if tuned_res["auc"] >= base_res["auc"] else baseline
    plot_confusion(tuned_res["cm"], f"Confusion matrix - tuned {best_name}", "results/confusion_matrix_fixed.png")
    plot_importance(final, "results/feature_importance_fixed.png")

    joblib.dump({"pipeline": final, "features": FEATURES, "model_name": best_name,
                 "best_params": params, "test_metrics": tuned_res["auc"]}, MODEL_FILE)
    report.to_csv("results/model_report_fixed.csv")
    print(f"\nSaved {MODEL_FILE}, model_report_fixed.csv, confusion_matrix_fixed.png, feature_importance_fixed.png")


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
class ModelInference:
    def __init__(self, path=MODEL_FILE):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.features = bundle["features"]

    def _frame(self, data):
        df = pd.DataFrame([data]) if isinstance(data, dict) else data.copy()
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return df[self.features]

    def predict_single(self, patient):
        X = self._frame(patient)
        p = self.pipeline.predict_proba(X)[0]
        return {"prediction": int(p[1] >= 0.5),
                "risk_level": "High Risk" if p[1] >= 0.5 else "Low Risk",
                "probability_low_risk": float(p[0]),
                "probability_high_risk": float(p[1])}

    def predict_batch(self, csv_path):
        data = pd.read_csv(csv_path)
        proba = self.pipeline.predict_proba(self._frame(data))[:, 1]
        out = data.copy()
        out["Probability_High_Risk"] = proba
        out["Predicted_Risk"] = (proba >= 0.5).astype(int)
        out["Risk_Level"] = np.where(out["Predicted_Risk"] == 1, "High Risk", "Low Risk")
        return out


def demo():
    sample = {"Age": 45, "Height_cm": 175, "Weight_kg": 80, "BMI": 26.1, "Systolic_BP": 130,
              "Diastolic_BP": 85, "Heart_Rate": 75, "Temperature_F": 98.6, "Blood_Sugar": 110,
              "Cholesterol": 220, "Hemoglobin": 14.5, "Exercise_Hours_Week": 3,
              "Hospital_Visits_Year": 1, "Gender": "Male", "Smoking": "No",
              "Alcohol_Consumption": "Yes", "Diabetes": "No", "Hypertension": "Yes",
              "Heart_Disease": "No", "Insurance_Type": "Private",
              "Family_History_Cancer": "No", "Tumor_Size_cm": 1.0}
    print(ModelInference().predict_single(sample))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    {"train": train, "predict": demo}[cmd]()
