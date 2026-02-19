import joblib  # UPDATED: Using joblib to match your saved model
import numpy as np
import pandas as pd
import sys
import os

# --- PATH FIX ---
# This adds the parent directory (src) to the path so we can import data_loader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import get_train_test_data

def run_real_world_test():
    print("\n🔍 Loading Unseen Data (The 20% Test Set)...")
    
    # 1. Get the data (We only need the Test set here)
    _, X_test, _, y_test = get_train_test_data()
    
    # FIX: Ensure we can access data by index (handles DataFrame vs Array)
    if isinstance(X_test, pd.DataFrame):
        X_test_vals = X_test.values
    else:
        X_test_vals = X_test

    # Convert y_test to numpy array for easy indexing
    if isinstance(y_test, pd.Series):
        y_test_arr = y_test.values
    else:
        y_test_arr = y_test
    
    # 2. Load your Champion XGBoost Model
    print("🤖 Loading Champion Model...")
    
    # FIX: Construct absolute path to models folder (2 levels up)
    current_dir = os.path.dirname(__file__)
    model_path = os.path.abspath(os.path.join(current_dir, '../../models/xgb_model.joblib'))
    
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        return

    model = joblib.load(model_path)
        
    # 3. Select 10 specific examples to simulate "Real Life"
    # We pick 5 actual Failures and 5 Normal cases to see how it handles both
    failure_indices = np.where(y_test_arr == 1)[0][:5] # First 5 failures
    normal_indices = np.where(y_test_arr == 0)[0][:5]  # First 5 normal
    
    # Combine them
    test_indices = np.concatenate([failure_indices, normal_indices])
    
    print(f"\n🧪 SIMULATION: Testing Model on {len(test_indices)} Real-World Scenarios")
    print("=" * 75)
    print(f"{'ACTUAL STATUS':<15} | {'MODEL PREDICTION':<18} | {'CONFIDENCE':<10} | {'OUTCOME'}")
    print("-" * 75)
    
    # 4. Run Predictions
    correct_count = 0
    for i in test_indices:
        # Get the sensor data for this machine (reshape for single prediction)
        sensor_data = X_test_vals[i].reshape(1, -1)
        real_status = y_test_arr[i]
        
        # Ask Model to Predict
        pred = model.predict(sensor_data)[0]
        probs = model.predict_proba(sensor_data)[0]
        confidence = probs[pred] * 100
        
        # Format Output
        status_txt = "⚠️ FAILURE" if real_status == 1 else "✅ Normal"
        pred_txt = "🚨 PREDICTED FAIL" if pred == 1 else "🟢 Predicted Normal"
        
        # Check if correct
        if real_status == pred:
            match_icon = "PASS ✅"
            correct_count += 1
        else:
            match_icon = "WRONG ❌"
            
        print(f"{status_txt:<15} | {pred_txt:<18} | {confidence:.1f}%      | {match_icon}")

    print("=" * 75)
    print(f"Final Score: {correct_count}/{len(test_indices)} Correct Predictions on Unseen Data.")

if __name__ == "__main__":
    run_real_world_test()