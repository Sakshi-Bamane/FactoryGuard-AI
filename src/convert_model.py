import pickle
import joblib
import os

# 1. Load your existing Champion Model (Pickle format)
print("🔄 Loading XGBoost model from Pickle...")
with open("models/xgb_model.pkl", "rb") as f:
    model = pickle.load(f)

# 2. Save it as Joblib (Requirement for Week 4)
print("💾 Saving model as .joblib format...")
joblib.dump(model, "models/xgb_model.joblib")

print("✅ Success! Model saved to 'models/xgb_model.joblib'")