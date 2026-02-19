import pandas as pd
import numpy as np
import sys
import os

# --- PATH FIX: This lets Python find the 'src' folder correctly ---
# Get the path to the folder where this script is (src/)
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent folder (the project root)
project_root = os.path.dirname(current_dir)
# Add the project root to the system path
sys.path.append(project_root)
# ------------------------------------------------------------------

from src.data_loader import get_train_test_data

print("🔥 RUNNING FINAL src/create_demo_csv.py 🔥")

def create_demo_file():
    print("🔄 Loading processed data from data_loader...")
    
    # This fetches the 28-column processed data (features)
    _, X_test, _, _ = get_train_test_data()

    # Convert to DataFrame if it is a numpy array
    if isinstance(X_test, np.ndarray):
        X_test = pd.DataFrame(X_test)

    print("🎲 Selecting 10 random rows for the demo...")
    # We sample 10 rows so you have a small, clean file to upload
    demo_data = X_test.sample(10, random_state=42)

    # Save to CSV without the row numbers (index)
    # We save it to the PARENT directory (root) so it's easy to find
    output_file = os.path.join(project_root, "demo_sensor_data.csv")
    demo_data.to_csv(output_file, index=False)

    print("\n" + "="*40)
    print(f"✅ SUCCESS! Created file at: {output_file}")
    print(f"📊 Rows: {len(demo_data)}")
    print(f"📂 Columns: {len(demo_data.columns)} (Should be ~28 columns)")
    print("="*40)

if __name__ == "__main__":
    create_demo_file()