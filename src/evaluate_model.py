import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from data_loader import get_train_test_data

def evaluate():
    print("📊 Loading Test Data...")
    # 1. Load Data (We only care about X_test and y_test)
    _, X_test, _, y_test = get_train_test_data()

    # 2. Load the Saved Model
    print("🤖 Loading Saved Model...")
    model = joblib.load("models/xgb_model.joblib")

    # 3. Make Predictions
    print("🔮 Predicting on Test Set...")
    y_pred = model.predict(X_test)

    # 4. Show Results
    print("\n" + "="*60)
    print("FINAL MODEL TEST RESULTS")
    print("="*60)
    print(classification_report(y_test, y_pred))
    
    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_test, y_pred))
    print("="*60)

if __name__ == "__main__":
    evaluate()