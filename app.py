import os

from flask import Flask, jsonify, render_template, request

from churn_model import (
    FORM_DEFAULTS,
    MODEL_SCHEMA_VERSION,
    load_or_train_model_bundle,
    normalize_customer_input,
    predict_churn,
)


MODEL_BUNDLE = load_or_train_model_bundle()

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_schema_version": MODEL_SCHEMA_VERSION,
            "feature_count": len(MODEL_BUNDLE["feature_columns"]),
            "metrics": MODEL_BUNDLE.get("metrics", {}),
        }
    )


@app.route("/", methods=["GET", "POST"])
def index():
    form_data = FORM_DEFAULTS.copy()
    result = None
    error = None

    if request.method == "POST":
        try:
            form_data = normalize_customer_input(request.form)
            prediction = predict_churn(form_data, MODEL_BUNDLE)
            result = {
                "label": prediction["label"],
                "probability": prediction["probability"],
                "risk_class": prediction["risk_class"],
            }
        except (TypeError, ValueError, KeyError) as exc:
            error = str(exc)

    return render_template("index.html", form_data=form_data, result=result, error=error)


@app.post("/predict")
def predict():
    try:
        prediction = predict_churn(request.get_json(silent=True) or {}, MODEL_BUNDLE)
    except (TypeError, ValueError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(prediction)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
