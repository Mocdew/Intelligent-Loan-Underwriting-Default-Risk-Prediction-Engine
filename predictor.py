import os
import json
import joblib
import numpy as np
import pandas as pd

class LoanDefaultPredictor:
    def __init__(self, base_dir="."):
        self.base_dir = base_dir
        self.lgbm_path = os.path.join(base_dir, "loan_default_model.pkl")
        self.lr_path = os.path.join(base_dir, "logistic_regression_model.pkl")
        self.features_path = os.path.join(base_dir, "feature_columns.json")
        self.encoding_path = os.path.join(base_dir, "encoding_info.json")
        
        self.models = {}
        self.feature_cols = []
        self.encoding_info = {}
        self.model_metrics = {}
        
        self._load_artifacts()

    def _load_artifacts(self):
        # Load feature columns
        with open(self.features_path, "r", encoding="utf-8") as f:
            self.feature_cols = json.load(f)

        # Load encoding information
        with open(self.encoding_path, "r", encoding="utf-8") as f:
            self.encoding_info = json.load(f)

        # 1. Load LightGBM
        if os.path.exists(self.lgbm_path):
            try:
                self.models["lightgbm"] = joblib.load(self.lgbm_path)
            except Exception as e:
                print(f"Warning: Failed to load LightGBM model: {e}")

        # 2. Load Logistic Regression
        if os.path.exists(self.lr_path):
            try:
                self.models["logistic_regression"] = joblib.load(self.lr_path)
            except Exception as e:
                print(f"Warning: Failed to load Logistic Regression model: {e}")

    def get_model(self, model_key="logistic_regression"):
        if model_key in self.models:
            return self.models[model_key]
        if "logistic_regression" in self.models:
            return self.models["logistic_regression"]
        if "lightgbm" in self.models:
            return self.models["lightgbm"]
        raise ValueError("No machine learning models available.")

    def get_model_info(self, model_key="logistic_regression"):
        model = self.get_model(model_key)
        
        # Determine actual model instance if in Pipeline
        clf = model.named_steps['clf'] if hasattr(model, 'named_steps') else model

        info = {
            "key": model_key,
            "name": "Logistic Regression Classifier" if "logistic" in model_key.lower() else "LightGBM Gradient Boosting Classifier",
            "type": str(type(clf).__name__),
            "is_pipeline": hasattr(model, 'named_steps'),
            "features_count": len(self.feature_cols)
        }

        # Extract feature importances or coefficients
        if hasattr(clf, "coef_"):
            coefs = clf.coef_[0]
            info["weights"] = {
                col: {
                    "score": round(float(coefs[i]), 4),
                    "impact": "Increases Default Risk" if coefs[i] > 0 else "Reduces Default Risk"
                }
                for i, col in enumerate(self.feature_cols)
            }
        elif hasattr(clf, "feature_importances_"):
            raw_imp = clf.feature_importances_
            total = sum(raw_imp) if sum(raw_imp) > 0 else 1
            info["weights"] = {
                col: {
                    "score": int(raw_imp[i]),
                    "percentage": round(float(raw_imp[i] / total) * 100, 2)
                }
                for i, col in enumerate(self.feature_cols)
            }

        return info

    def preprocess_dict(self, data):
        """
        Transforms a dictionary of raw inputs into a 1-row DataFrame 
        with exact 22 one-hot / ordinal encoded columns in order.
        """
        edu_map = self.encoding_info.get("education_order", {})
        bin_map = self.encoding_info.get("binary_map", {})

        edu_raw = data.get("Education", "Bachelor's")
        edu_val = edu_map.get(edu_raw, edu_map.get("Bachelor's", 1))

        has_mortgage = bin_map.get(str(data.get("HasMortgage", "No")).title(), 0)
        has_dependents = bin_map.get(str(data.get("HasDependents", "No")).title(), 0)
        has_cosigner = bin_map.get(str(data.get("HasCoSigner", "No")).title(), 0)

        emp = str(data.get("EmploymentType", "Full-time"))
        marital = str(data.get("MaritalStatus", "Divorced"))
        purpose = str(data.get("LoanPurpose", "Auto"))

        row = {
            "Age": float(data.get("Age", 35)),
            "Income": float(data.get("Income", 50000)),
            "LoanAmount": float(data.get("LoanAmount", 20000)),
            "CreditScore": float(data.get("CreditScore", 650)),
            "MonthsEmployed": float(data.get("MonthsEmployed", 24)),
            "NumCreditLines": float(data.get("NumCreditLines", 2)),
            "InterestRate": float(data.get("InterestRate", 10.0)),
            "LoanTerm": float(data.get("LoanTerm", 36)),
            "DTIRatio": float(data.get("DTIRatio", 0.3)),
            "Education": edu_val,
            "HasMortgage": has_mortgage,
            "HasDependents": has_dependents,
            "HasCoSigner": has_cosigner,
            "EmploymentType_Part-time": 1 if emp == "Part-time" else 0,
            "EmploymentType_Self-employed": 1 if emp == "Self-employed" else 0,
            "EmploymentType_Unemployed": 1 if emp == "Unemployed" else 0,
            "MaritalStatus_Married": 1 if marital == "Married" else 0,
            "MaritalStatus_Single": 1 if marital == "Single" else 0,
            "LoanPurpose_Business": 1 if purpose == "Business" else 0,
            "LoanPurpose_Education": 1 if purpose == "Education" else 0,
            "LoanPurpose_Home": 1 if purpose == "Home" else 0,
            "LoanPurpose_Other": 1 if purpose == "Other" else 0,
        }

        df = pd.DataFrame([row])[self.feature_cols]
        return df, row

    def predict_single(self, data, model_key="logistic_regression"):
        model = self.get_model(model_key)
        df_processed, row_vals = self.preprocess_dict(data)
        
        prediction = int(model.predict(df_processed)[0])
        probabilities = model.predict_proba(df_processed)[0]
        
        safe_prob = float(probabilities[0])
        default_prob = float(probabilities[1])
        
        # Risk Category
        if default_prob < 0.25:
            risk_tier = "Low Risk"
            risk_color = "success"
            verdict = "Loan Approved"
            verdict_desc = "Applicant presents a strong credit profile with very low risk of default."
        elif default_prob < 0.50:
            risk_tier = "Moderate Risk"
            risk_color = "warning"
            verdict = "Conditional Approval"
            verdict_desc = "Applicant has acceptable metrics, but may require a co-signer or adjusted rate."
        elif default_prob < 0.70:
            risk_tier = "Elevated Risk"
            risk_color = "caution"
            verdict = "High Risk - Review Required"
            verdict_desc = "High probability of default. Secondary underwriting review recommended."
        else:
            risk_tier = "Critical Risk"
            risk_color = "danger"
            verdict = "Loan Declined"
            verdict_desc = "Excessive default risk based on income, interest rate, or debt ratio."

        # Financial metrics calculation
        income = float(data.get("Income", 50000))
        loan_amount = float(data.get("LoanAmount", 20000))
        rate_annual = float(data.get("InterestRate", 10.0)) / 100.0
        term_months = float(data.get("LoanTerm", 36))
        dti = float(data.get("DTIRatio", 0.3))

        r_monthly = rate_annual / 12.0
        if r_monthly > 0 and term_months > 0:
            est_monthly_payment = loan_amount * (r_monthly * (1 + r_monthly)**term_months) / ((1 + r_monthly)**term_months - 1)
        else:
            est_monthly_payment = loan_amount / (term_months if term_months > 0 else 1)

        monthly_income = income / 12.0 if income > 0 else 1
        payment_to_income_ratio = (est_monthly_payment / monthly_income) * 100.0
        loan_to_income_ratio = (loan_amount / income) * 100.0 if income > 0 else 0

        key_factors = self._generate_key_factors(data, row_vals, default_prob)

        return {
            "model_used": "Logistic Regression" if "logistic" in model_key.lower() else "LightGBM",
            "prediction": prediction,
            "default_probability": round(default_prob * 100, 2),
            "safe_probability": round(safe_prob * 100, 2),
            "risk_tier": risk_tier,
            "risk_color": risk_color,
            "verdict": verdict,
            "verdict_desc": verdict_desc,
            "financial_metrics": {
                "estimated_monthly_payment": round(est_monthly_payment, 2),
                "monthly_income": round(monthly_income, 2),
                "payment_to_income_ratio": round(payment_to_income_ratio, 1),
                "loan_to_income_ratio": round(loan_to_income_ratio, 1),
                "dti_ratio": round(dti * 100, 1),
            },
            "key_factors": key_factors,
            "processed_features": row_vals
        }

    def _generate_key_factors(self, raw_data, processed_vals, default_prob):
        factors = []
        income = processed_vals.get("Income", 50000)
        credit_score = processed_vals.get("CreditScore", 650)
        interest_rate = processed_vals.get("InterestRate", 10.0)
        dti = processed_vals.get("DTIRatio", 0.3)
        months_emp = processed_vals.get("MonthsEmployed", 24)
        has_cosigner = processed_vals.get("HasCoSigner", 0)
        emp_unemployed = processed_vals.get("EmploymentType_Unemployed", 0)

        if income >= 90000:
            factors.append({"type": "positive", "text": f"High annual income (${income:,.0f}) significantly reduces default risk."})
        elif income < 35000:
            factors.append({"type": "negative", "text": f"Low annual income (${income:,.0f}) increases repayment pressure."})

        if interest_rate < 8.0:
            factors.append({"type": "positive", "text": f"Favorable interest rate ({interest_rate}%) keeps monthly payments manageable."})
        elif interest_rate > 18.0:
            factors.append({"type": "negative", "text": f"High interest rate ({interest_rate}%) substantially increases debt burden."})

        if credit_score >= 720:
            factors.append({"type": "positive", "text": f"Strong credit score ({int(credit_score)}) indicates solid borrowing history."})
        elif credit_score < 550:
            factors.append({"type": "negative", "text": f"Low credit score ({int(credit_score)}) signals elevated risk."})

        if dti > 0.60:
            factors.append({"type": "negative", "text": f"High Debt-to-Income ratio ({dti*100:.0f}%) exceeds healthy leverage limits."})
        elif dti <= 0.30:
            factors.append({"type": "positive", "text": f"Low Debt-to-Income ratio ({dti*100:.0f}%) provides ample financial cushion."})

        if emp_unemployed == 1:
            factors.append({"type": "negative", "text": "Unemployed status strongly correlates with default likelihood."})
        elif months_emp >= 60:
            factors.append({"type": "positive", "text": f"Extensive employment tenure ({int(months_emp)} months) reflects income stability."})

        if has_cosigner == 1:
            factors.append({"type": "positive", "text": "Verified co-signer provides secondary loan guarantee."})

        return factors

    def predict_batch(self, records_list, model_key="logistic_regression"):
        model = self.get_model(model_key)
        results = []
        rows = []
        for r in records_list:
            df_proc, row_dict = self.preprocess_dict(r)
            rows.append(df_proc)

        if not rows:
            return {"count": 0, "results": [], "summary": {}}

        full_df = pd.concat(rows, ignore_index=True)
        predictions = model.predict(full_df)
        probabilities = model.predict_proba(full_df)

        default_count = 0
        safe_count = 0

        for i, r in enumerate(records_list):
            pred = int(predictions[i])
            prob_safe = round(float(probabilities[i][0]) * 100, 2)
            prob_default = round(float(probabilities[i][1]) * 100, 2)
            if pred == 1:
                default_count += 1
            else:
                safe_count += 1

            results.append({
                "id": r.get("LoanID", f"REC-{i+1:04d}"),
                "age": r.get("Age"),
                "income": r.get("Income"),
                "loan_amount": r.get("LoanAmount"),
                "credit_score": r.get("CreditScore"),
                "interest_rate": r.get("InterestRate"),
                "education": r.get("Education"),
                "prediction": pred,
                "status": "Default Risk" if pred == 1 else "Safe / Approved",
                "default_prob": prob_default,
                "safe_prob": prob_safe
            })

        return {
            "model_used": "Logistic Regression" if "logistic" in model_key.lower() else "LightGBM",
            "count": len(results),
            "summary": {
                "total": len(results),
                "safe_count": safe_count,
                "default_count": default_count,
                "default_rate": round((default_count / len(results)) * 100, 1) if results else 0
            },
            "results": results
        }
