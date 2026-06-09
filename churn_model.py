from pathlib import Path
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_SCHEMA_VERSION = 2
THRESHOLD_CANDIDATES = [threshold / 100 for threshold in range(5, 96)]

BINARY_COLUMNS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
ONE_HOT_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
CONTRACT_CATEGORIES = [["Month-to-month", "One year", "Two year"]]

FORM_DEFAULTS = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 70.0,
}


def _is_blank(value):
    return value is None or pd.isna(value) or str(value).strip() == ""


def normalize_customer_input(raw_customer):
    customer = FORM_DEFAULTS.copy()
    raw_customer = raw_customer or {}

    for key in customer:
        if key not in raw_customer:
            continue

        value = raw_customer[key]
        if key in ["SeniorCitizen", "tenure"]:
            if _is_blank(value):
                continue
            customer[key] = int(value)
        elif key in ["MonthlyCharges", "TotalCharges"]:
            if _is_blank(value):
                customer[key] = 0.0 if key == "TotalCharges" else FORM_DEFAULTS[key]
            else:
                customer[key] = float(value)
        else:
            customer[key] = str(value)

    return customer


def _fit_transform_training_data(data_path):
    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    df["gender"] = df["gender"].replace({"Male": 0, "Female": 1}).astype(int)
    for column in BINARY_COLUMNS + ["Churn"]:
        df[column] = df[column].replace({"No": 0, "Yes": 1}).astype(int)

    scaler = StandardScaler()
    df[NUMERIC_COLUMNS] = scaler.fit_transform(df[NUMERIC_COLUMNS])

    contract_encoder = OrdinalEncoder(categories=CONTRACT_CATEGORIES)
    df["Contract"] = contract_encoder.fit_transform(df[["Contract"]])

    one_hot_encoders = {}
    for column in ONE_HOT_COLUMNS:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")
        encoded_data = encoder.fit_transform(df[[column]])
        encoded_df = pd.DataFrame(
            encoded_data,
            columns=encoder.get_feature_names_out([column]),
            index=df.index,
        )
        df = pd.concat([df.drop(column, axis=1), encoded_df], axis=1)
        one_hot_encoders[column] = encoder

    df.drop("customerID", axis=1, inplace=True, errors="ignore")
    x = df.drop("Churn", axis=1)
    y = df["Churn"]

    return x, y, scaler, contract_encoder, one_hot_encoders


def classification_metrics(y_true, probabilities, threshold):
    predictions = probabilities >= threshold

    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "predicted_churn_rate": round(float(predictions.mean()), 4),
    }


def choose_decision_threshold(y_true, probabilities):
    actual_churn_rate = float(y_true.mean())

    def score(threshold):
        metrics = classification_metrics(y_true, probabilities, threshold)
        return (
            metrics["accuracy"],
            metrics["f1"],
            -abs(metrics["predicted_churn_rate"] - actual_churn_rate),
        )

    return max(THRESHOLD_CANDIDATES, key=score)


def build_model_bundle(data_path=DATA_PATH):
    x, y, scaler, contract_encoder, one_hot_encoders = _fit_transform_training_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    decision_threshold = choose_decision_threshold(y_test, probabilities)
    metrics = classification_metrics(y_test, probabilities, decision_threshold)
    metrics["roc_auc"] = round(float(roc_auc_score(y_test, probabilities)), 4)
    metrics["decision_threshold"] = round(float(decision_threshold), 4)

    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model": model,
        "scaler": scaler,
        "contract_encoder": contract_encoder,
        "one_hot_encoders": one_hot_encoders,
        "feature_columns": list(x.columns),
        "decision_threshold": decision_threshold,
        "metrics": metrics,
    }


def save_model_bundle(bundle, model_path=MODEL_PATH):
    with open(model_path, "wb") as file:
        pickle.dump(bundle, file)


def load_model_bundle(model_path=MODEL_PATH):
    with open(model_path, "rb") as file:
        bundle = pickle.load(file)

    if not isinstance(bundle, dict) or bundle.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("model.pkl is not a deployable churn model bundle")

    required_keys = {
        "model",
        "scaler",
        "contract_encoder",
        "one_hot_encoders",
        "feature_columns",
        "decision_threshold",
    }
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise ValueError(f"model bundle is missing: {', '.join(sorted(missing_keys))}")

    return bundle


def load_or_train_model_bundle(model_path=MODEL_PATH, data_path=DATA_PATH):
    try:
        return load_model_bundle(model_path)
    except (FileNotFoundError, ValueError, EOFError, pickle.UnpicklingError):
        if not data_path.exists():
            raise

        bundle = build_model_bundle(data_path)
        save_model_bundle(bundle, model_path)
        return bundle


def transform_customer(raw_customer, bundle):
    customer = pd.DataFrame([normalize_customer_input(raw_customer)])

    customer["gender"] = customer["gender"].replace({"Male": 0, "Female": 1}).astype(int)
    for column in BINARY_COLUMNS:
        customer[column] = customer[column].replace({"No": 0, "Yes": 1}).astype(int)

    customer["TotalCharges"] = pd.to_numeric(customer["TotalCharges"], errors="coerce").fillna(0)
    customer[NUMERIC_COLUMNS] = bundle["scaler"].transform(customer[NUMERIC_COLUMNS])
    customer["Contract"] = bundle["contract_encoder"].transform(customer[["Contract"]])

    for column, encoder in bundle["one_hot_encoders"].items():
        encoded_data = encoder.transform(customer[[column]])
        encoded_df = pd.DataFrame(
            encoded_data,
            columns=encoder.get_feature_names_out([column]),
            index=customer.index,
        )
        customer = pd.concat([customer.drop(column, axis=1), encoded_df], axis=1)

    return customer.reindex(columns=bundle["feature_columns"], fill_value=0)


def get_churn_probability(model, transformed_customer):
    class_labels = list(model.classes_)
    if 1 not in class_labels:
        raise ValueError("trained model does not contain churn class label 1")

    churn_class_index = class_labels.index(1)
    return float(model.predict_proba(transformed_customer)[0][churn_class_index])


def summarize_churn_probability(probability, threshold=0.5):
    is_likely_to_churn = probability >= threshold

    return {
        "prediction": "Yes" if is_likely_to_churn else "No",
        "label": "Likely to Churn" if is_likely_to_churn else "Not Likely to Churn",
        "probability": round(probability * 100, 2),
        "decision_threshold": round(threshold * 100, 2),
        "risk_class": "high-risk" if is_likely_to_churn else "low-risk",
    }


def predict_churn(raw_customer, bundle):
    transformed_customer = transform_customer(raw_customer, bundle)
    model = bundle["model"]
    probability = get_churn_probability(model, transformed_customer)
    threshold = bundle.get("decision_threshold", 0.5)

    return summarize_churn_probability(probability, threshold=threshold)
