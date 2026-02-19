import sys
import os
import requests
import numpy as np
import pandas as pd  # Added for type checking
import time

# --- PATH FIX ---
# This adds the parent directory (src) to the path so we can import data_loader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import get_train_test_data

# 1. Load the "Real World" Data (Test Set)
print("🔄 Loading Historical Sensor Data...")
_, X_test, _, y_test = get_train_test_data()

# FIX: Robustly convert to NumPy arrays for easy indexing
# This prevents errors whether data_loader returns DataFrames or Arrays
if isinstance(X_test, pd.DataFrame):
    X_test = X_test.values

if isinstance(y_test, pd.Series):
    y_test = y_test.values

def simulate_machine():
    print("\n" + "="*50)
    print("🏭 FACTORY SIMULATION CONTROLLER")
    print("="*50)
    print("1. Simulate a NORMAL Machine (Safe)")
    print("2. Simulate a BROKEN Machine (Failure)")
    
    choice = input("\nSelect Scenario (1 or 2): ")
    
    # 2. Pick a real example based on choice
    if choice == '1':
        # Find indices where machine was Safe (0)
        indices = np.where(y_test == 0)[0]
        print("\n✅ Selected a Real Safe Machine from Database.")
    else:
        # Find indices where machine Failed (1)
        indices = np.where(y_test == 1)[0]
        print("\n⚠️ Selected a Real Failing Machine from Database.")
        
    # Pick one random machine from that group
    random_idx = np.random.choice(indices)
    real_sensor_data = X_test[random_idx].tolist()
    
    # 3. Send to API
    print(f"📡 Sending Sensor Readings to API (ID: {random_idx})...")
    start = time.time()
    
    try:
        # Note: Ensure your API is running (python src/app.py)
        response = requests.post(
            "http://127.0.0.1:5000/predict", 
            json={"features": real_sensor_data}
        )
        latency = (time.time() - start) * 1000
        
        if response.status_code == 200:
            result = response.json()
            
            # 4. Display Results
            print("\n🖥️  AI DASHBOARD RESPONSE:")
            print("-" * 30)
            print(f"Status:      {result['risk_level']}")
            print(f"Probability: {result['failure_probability']:.4f}")
            print(f"Latency:     {latency:.2f} ms")
            
            if 'explanation' in result:
                print(f"Root Cause:  Feature Index {result['explanation']['top_risk_feature_index']}")
                print(f"Impact:      {result['explanation']['shap_impact_value']:.4f}")
        else:
            print(f"❌ API Error: {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"❌ Error: Is the server running? {e}")

if __name__ == "__main__":
    while True:
        simulate_machine()
        run_again = input("\nRun another simulation? (y/n): ")
        if run_again.lower() != 'y':
            break