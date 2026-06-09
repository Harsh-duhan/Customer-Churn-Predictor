import unittest

import numpy as np


class DeploymentSmokeTests(unittest.TestCase):
    def setUp(self):
        from app import FORM_DEFAULTS, app

        app.config["TESTING"] = True
        self.client = app.test_client()
        self.defaults = FORM_DEFAULTS

    def test_health_endpoint_reports_ready(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")

    def test_index_renders_prediction_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Customer Churn Predictor", response.data)
        self.assertIn(b"Predict Churn", response.data)

    def test_form_prediction_returns_result(self):
        response = self.client.post("/", data=self.defaults)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"churn probability", response.data)

    def test_json_prediction_returns_probability(self):
        response = self.client.post("/predict", json=self.defaults)
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertIn(payload["prediction"], ["Yes", "No"])
        self.assertGreaterEqual(payload["probability"], 0)
        self.assertLessEqual(payload["probability"], 100)

    def test_prediction_label_matches_churn_probability(self):
        response = self.client.post("/predict", json=self.defaults)
        payload = response.get_json()

        expected_prediction = "Yes" if payload["probability"] >= payload["decision_threshold"] else "No"
        expected_risk = "high-risk" if payload["probability"] >= payload["decision_threshold"] else "low-risk"

        self.assertEqual(payload["prediction"], expected_prediction)
        self.assertEqual(payload["risk_class"], expected_risk)

    def test_positive_class_probability_uses_model_classes(self):
        from churn_model import get_churn_probability

        class ReversedClassModel:
            classes_ = np.array([1, 0])

            def predict_proba(self, _customer):
                return np.array([[0.82, 0.18]])

        probability = get_churn_probability(ReversedClassModel(), object())

        self.assertEqual(probability, 0.82)

    def test_blank_total_charges_is_normalized_like_training_data(self):
        from app import MODEL_BUNDLE
        from churn_model import FORM_DEFAULTS, transform_customer

        customer = FORM_DEFAULTS.copy()
        customer["TotalCharges"] = " "

        transformed_customer = transform_customer(customer, MODEL_BUNDLE)

        self.assertFalse(np.isnan(transformed_customer.to_numpy()).any())

    def test_prediction_uses_model_decision_threshold(self):
        from churn_model import summarize_churn_probability

        prediction = summarize_churn_probability(0.6, threshold=0.7)

        self.assertEqual(prediction["prediction"], "No")
        self.assertEqual(prediction["risk_class"], "low-risk")
        self.assertEqual(prediction["decision_threshold"], 70.0)

    def test_model_bundle_contains_calibrated_threshold(self):
        from app import MODEL_BUNDLE

        self.assertIn("decision_threshold", MODEL_BUNDLE)
        self.assertGreater(MODEL_BUNDLE["decision_threshold"], 0.5)
        self.assertGreaterEqual(MODEL_BUNDLE["metrics"]["accuracy"], 0.79)

    def test_legacy_flask_files_use_canonical_app(self):
        import app as canonical
        import appM
        import appS

        self.assertIs(appM.app, canonical.app)
        self.assertIs(appS.app, canonical.app)


if __name__ == "__main__":
    unittest.main()
