import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, recall_score, f1_score
from data_loader import get_train_test_data
import os

# CONFIG
os.makedirs("models", exist_ok=True) # Ensure folder exists
MODEL_SAVE_PATH = "models/rf_model.pkl"

def train_random_forest():
    print("\n🌲 Starting Random Forest Training Pipeline...")
    
    # 1. Get Data (Using our shared script)
    X_train, X_test, y_train, y_test = get_train_test_data()
    
    # 2. Initialize Model
    # n_jobs=-1 uses all CPU cores for speed
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    
    # 3. Train
    print("   Training Random Forest...")
    rf.fit(X_train, y_train)
    
    # 4. Evaluate
    print("   Evaluating...")
    y_pred = rf.predict(X_test)
    
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n📊 Random Forest Results:")
    print(f"   Recall:   {recall:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred))
    
    # 5. Save Model
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(rf, f)
    print(f"✅ Baseline Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_random_forest()