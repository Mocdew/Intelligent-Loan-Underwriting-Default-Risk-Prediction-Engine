import sys
import os
import unittest
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predictor import LoanDefaultPredictor
from app import app

class TestCanIBorrowApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = LoanDefaultPredictor()
        cls.client = app.test_client()

    def test_both_models_loaded(self):
        self.assertIn("logistic_regression", self.predictor.models)
        self.assertIn("lightgbm", self.predictor.models)
        self.assertEqual(len(self.predictor.feature_cols), 22)

    def test_logistic_regression_prediction(self):
        low_risk = {
            "Age": 50, "Income": 130000, "LoanAmount": 20000, "CreditScore": 800,
            "MonthsEmployed": 120, "NumCreditLines": 2, "InterestRate": 4.5, "LoanTerm": 36,
            "DTIRatio": 0.15, "Education": "Master's", "EmploymentType": "Full-time",
            "MaritalStatus": "Married", "HasMortgage": "No", "HasDependents": "No",
            "LoanPurpose": "Home", "HasCoSigner": "Yes"
        }
        res_lr = self.predictor.predict_single(low_risk, model_key="logistic_regression")
        self.assertEqual(res_lr["prediction"], 0)
        self.assertIn("model_used", res_lr)
        self.assertEqual(res_lr["model_used"], "Logistic Regression")

    def test_lightgbm_prediction(self):
        high_risk = {
            "Age": 20, "Income": 18000, "LoanAmount": 150000, "CreditScore": 400,
            "MonthsEmployed": 1, "NumCreditLines": 4, "InterestRate": 25.0, "LoanTerm": 60,
            "DTIRatio": 0.88, "Education": "High School", "EmploymentType": "Unemployed",
            "MaritalStatus": "Single", "HasMortgage": "Yes", "HasDependents": "Yes",
            "LoanPurpose": "Business", "HasCoSigner": "No"
        }
        res_lgb = self.predictor.predict_single(high_risk, model_key="lightgbm")
        self.assertEqual(res_lgb["prediction"], 1)
        self.assertEqual(res_lgb["model_used"], "LightGBM")

    def test_api_model_switching(self):
        # Test model-info for LR
        res_lr_info = self.client.get("/api/model-info?model=logistic_regression")
        self.assertEqual(res_lr_info.status_code, 200)
        lr_json = json.loads(res_lr_info.data)
        self.assertEqual(lr_json["active_model"], "logistic_regression")

        # Test model-info for LightGBM
        res_lgb_info = self.client.get("/api/model-info?model=lightgbm")
        self.assertEqual(res_lgb_info.status_code, 200)
        lgb_json = json.loads(res_lgb_info.data)
        self.assertEqual(lgb_json["active_model"], "lightgbm")

        # Test predict with LR
        payload = {
            "model_type": "logistic_regression",
            "Age": 40, "Income": 80000, "LoanAmount": 25000, "CreditScore": 720,
            "MonthsEmployed": 50, "NumCreditLines": 3, "InterestRate": 7.0, "LoanTerm": 36,
            "DTIRatio": 0.22, "Education": "Bachelor's", "EmploymentType": "Full-time",
            "MaritalStatus": "Married", "HasMortgage": "No", "HasDependents": "No",
            "LoanPurpose": "Home", "HasCoSigner": "No"
        }
        res_pred = self.client.post("/api/predict", json=payload)
        self.assertEqual(res_pred.status_code, 200)
        pred_json = json.loads(res_pred.data)
        self.assertEqual(pred_json["result"]["model_used"], "Logistic Regression")

if __name__ == "__main__":
    unittest.main()
