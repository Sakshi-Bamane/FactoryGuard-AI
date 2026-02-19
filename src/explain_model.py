import shap
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from data_loader import get_train_test_data

# CONFIG
MODEL_PATH = "models/xgb_model.pkl"
OUTPUT_DIR = "reports/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def explain_model():
    print("\n🔍 Starting Model Interpretation (SHAP)...")
    
    # 1. Load Data (We only need X_test)
    # Note: SHAP is slow. We use a sample of 500 rows to keep it fast for your laptop.
    print("   Loading Test Data...")
    _, X_test, _, _ = get_train_test_data()
    
    # Convert to DataFrame for better labels in plots
    # (We need column names to know if it's 'Temperature' or 'Vibration')
    df = pd.read_csv("data/processed/final_modeling_data.csv")
    feature_names = df.drop(columns=['datetime', 'machineID', 'failure_next_24h']).columns
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    
    # Take a representative sample (500 random points)
    X_sample = X_test_df.sample(n=500, random_state=42)
    
    # 2. Load Champion Model
    print("   Loading XGBoost Model...")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    
    # 3. Calculate SHAP Values
    print("   Calculating SHAP Values (This explains the predictions)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # 4. Generate Task 1: Summary Plot (Global Importance)
    print("   generating Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("Feature Impact on Failure Prediction (SHAP Summary)")
    plt.savefig(f"{OUTPUT_DIR}/shap_summary.png", bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {OUTPUT_DIR}/shap_summary.png")
    
    # 5. Generate Task 2: Force Plot (Local Interpretation)
    # We pick ONE specific failure case to explain "Why did THIS machine fail?"
    print("   Generating Force Plot for a specific failure case...")
    
    # Find a high-risk example in our sample
    # (We cheat slightly to find a point where the model predicts 'Fail')
    probs = model.predict_proba(X_sample)[:, 1]
    riskiest_idx = np.argmax(probs) # The machine with highest failure risk
    
    # Create an HTML interactive plot
    force_plot = shap.force_plot(
        explainer.expected_value, 
        shap_values[riskiest_idx], 
        X_sample.iloc[riskiest_idx], 
        matplotlib=False
    )
    shap.save_html(f"{OUTPUT_DIR}/shap_force_plot.html", force_plot)
    print(f"   ✅ Saved: {OUTPUT_DIR}/shap_force_plot.html")

    print("\n🎉 Interpretation Complete! Check the 'reports/figures' folder.")

if __name__ == "__main__":
    explain_model()