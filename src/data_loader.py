import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# CONFIG
DATA_PATH = "data/processed/final_modeling_data.csv"

def get_train_test_data():
    """
    Loads data, splits it, handles imbalance (SMOTE), and scales features.
    Returns: X_train_scaled, X_test_scaled, y_train_resampled, y_test
    """
    print("🔄 [Data Loader] Loading and Splitting Data...")
    
    # 1. Load Data
    df = pd.read_csv(DATA_PATH)
    
    # 2. Separate Features & Target
    # Drop IDs and Dates (Models can't use them)
    drop_cols = ['datetime', 'machineID', 'failure_next_24h']
    X = df.drop(columns=drop_cols)
    y = df['failure_next_24h']
    
    # 3. Split (80% Train, 20% Test)
    # stratify=y ensures we keep the same ratio of failures in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Handle Imbalance (SMOTE) - MANDATORY for Week 2
    # ONLY apply to Training Data (Prevent Data Leakage)
    print(f"   Original Train Failures: {sum(y_train==1)}")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"   Resampled Train Failures: {sum(y_train_resampled==1)}")
    
    # 5. Scaling (StandardScaler)
    # Recommended for consistent model performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train_resampled, y_test

if __name__ == "__main__":
    # Test run to verify it works
    get_train_test_data()