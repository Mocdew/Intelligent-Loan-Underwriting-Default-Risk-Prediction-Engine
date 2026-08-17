import os
import io
import json
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from predictor import LoanDefaultPredictor

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
predictor = LoanDefaultPredictor(base_dir=BASE_DIR)

SAMPLE_RECORDS = []
DATASET_SUMMARY = {}

def load_dataset_metadata():
    global SAMPLE_RECORDS, DATASET_SUMMARY
    csv_path = os.path.join(BASE_DIR, "Loan_default.csv")
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, nrows=500)
            non_defaults = df[df['Default'] == 0].head(10)
            defaults = df[df['Default'] == 1].head(10)
            sample_df = pd.concat([non_defaults, defaults]).sample(frac=1, random_state=42)
            SAMPLE_RECORDS = sample_df.to_dict(orient="records")
            
            DATASET_SUMMARY = {
                "total_records_analyzed": len(df),
                "avg_income": round(float(df['Income'].mean()), 2),
                "avg_credit_score": round(float(df['CreditScore'].mean()), 1),
                "avg_interest_rate": round(float(df['InterestRate'].mean()), 2),
                "avg_loan_amount": round(float(df['LoanAmount'].mean()), 2),
                "default_rate": round(float(df['Default'].mean() * 100), 2)
            }
        except Exception as e:
            print(f"Error loading dataset summary: {e}")

load_dataset_metadata()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/model-info", methods=["GET"])
def model_info():
    model_key = request.args.get("model", "logistic_regression")
    info = predictor.get_model_info(model_key)
    return jsonify({
        "status": "online",
        "active_model": model_key,
        "available_models": list(predictor.models.keys()),
        "model_details": info,
        "feature_columns": predictor.feature_cols,
        "encoding_info": predictor.encoding_info,
        "dataset_summary": DATASET_SUMMARY
    })

@app.route("/api/sample-records", methods=["GET"])
def get_sample_records():
    return jsonify({
        "status": "success",
        "count": len(SAMPLE_RECORDS),
        "samples": SAMPLE_RECORDS
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No input JSON provided"}), 400
            
        model_key = data.get("model_type", "logistic_regression")
        result = predictor.predict_single(data, model_key=model_key)
        return jsonify({"status": "success", "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    try:
        model_key = "logistic_regression"
        if "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"error": "No selected file"}), 400
            
            stream = io.StringIO(file.stream.read().decode("UTF8"), newline=None)
            df = pd.read_csv(stream)
            records = df.to_dict(orient="records")
            records = records[:500]
            model_key = request.form.get("model_type", "logistic_regression")
        else:
            payload = request.get_json(force=True)
            records = payload.get("records", [])
            model_key = payload.get("model_type", "logistic_regression")

        if not records:
            return jsonify({"error": "No records found to predict"}), 400

        batch_result = predictor.predict_batch(records, model_key=model_key)
        return jsonify({"status": "success", **batch_result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
