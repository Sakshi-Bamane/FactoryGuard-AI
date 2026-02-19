from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import shap
import time
import os

app = Flask(__name__)

# Load Model
print("🚀 Starting FactoryGuard API...")
model = joblib.load("models/xgb_model.joblib")
explainer = shap.TreeExplainer(model)
print("✅ Server Ready!")

@app.route('/', methods=['GET', 'POST'])
def home():
    predictions = []
    
    # If user uploaded a file (POST request)
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file uploaded", 400
        
        file = request.files['file']
        if file.filename == '':
            return "No file selected", 400
            
        if file:
            # 1. Read the CSV
            df = pd.read_csv(file)
            
            # 2. Process first 10 rows (for demo speed)
            # Make sure to drop IDs if your CSV has them, or select specific columns
            # Here we assume the CSV *only* contains the 28 feature columns
            data_to_predict = df.iloc[:10, :] 
            
            for index, row in data_to_predict.iterrows():
                features = row.values.reshape(1, -1)
                
                # Predict
                prob = float(model.predict_proba(features)[0][1])
                risk = "CRITICAL" if prob > 0.5 else "NORMAL"
                
                # Explain
                shap_values = explainer.shap_values(features)
                top_feature = int(np.argmax(np.abs(shap_values[0])))
                
                predictions.append({
                    "id": index + 1,
                    "prob": f"{prob:.4f}",
                    "risk": risk,
                    "risk_class": "critical" if risk == "CRITICAL" else "normal",
                    "factor": f"Feature {top_feature}"
                })
    
    # Render the HTML page with the results (if any)
    return render_template('index.html', predictions=predictions)

# Keep the API endpoint for your Python scripts
@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        failure_prob = float(model.predict_proba(features)[0][1])
        shap_values = explainer.shap_values(features)
        top_feature_index = int(np.argmax(np.abs(shap_values[0])))
        shap_impact = float(shap_values[0][top_feature_index])
        latency_ms = (time.time() - start_time) * 1000
        
        return jsonify({
            "status": "success",
            "failure_probability": failure_prob,
            "risk_level": "CRITICAL" if failure_prob > 0.5 else "NORMAL",
            "explanation": {"top_risk_feature_index": top_feature_index, "shap_impact_value": shap_impact},
            "latency_ms": round(latency_ms, 2)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == '__main__':
    app.run(port=5000, debug=True)