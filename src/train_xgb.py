import pickle
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import classification_report, recall_score, f1_score
from data_loader import get_train_test_data
import os

# CONFIG
os.makedirs("models", exist_ok=True)
MODEL_SAVE_PATH = "models/xgb_model.pkl"

def train_xgboost():
    print("\n🚀 Starting XGBoost Training Pipeline (with Tuning)...")
    
    # 1. Get Data
    X_train, X_test, y_train, y_test = get_train_test_data()
    
    # 2. Define Hyperparameter Grid (As requested by document)
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],           # Controls complexity
        'learning_rate': [0.01, 0.1],     # Controls step size
        'scale_pos_weight': [1, 10],      # Critical for Imbalanced Data
        'subsample': [0.8, 1.0]           # Prevents overfitting
    }
    
    # 3. Initialize Base Model (Optimized for Speed)
    xgb = XGBClassifier(
        tree_method='hist',      # 10x Faster on CPU
        eval_metric='logloss', 
        use_label_encoder=False
    )
    
    # 4. Setup Randomized Search
    # We strictly optimize for 'recall' to catch failures
    search = RandomizedSearchCV(
        xgb, 
        param_distributions=param_grid,
        n_iter=5,          # Tries 5 random combinations
        scoring='recall',  # Optimization Goal
        cv=3,              # 3-Fold Cross Validation
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    
    # 5. Train (Fit)
    print("   Tuning Hyperparameters (This may take a few minutes)...")
    search.fit(X_train, y_train)
    
    # Get the best model found
    best_model = search.best_estimator_
    print(f"   ✅ Best Parameters Found: {search.best_params_}")
    
    # 6. Evaluate Best Model
    print("   Evaluating Best Model...")
    y_pred = best_model.predict(X_test)
    
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n🏆 XGBoost Final Results:")
    print(f"   Recall:   {recall:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    print("\nDetailed Report:")
    print(classification_report(y_test, y_pred))
    
    # 7. Save Model
    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"✅ Champion Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_xgboost()