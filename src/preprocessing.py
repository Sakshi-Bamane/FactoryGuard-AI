import pandas as pd
import numpy as np

def run_preprocessing():
    print("🚀 Starting Feature Engineering...")
    
    # Load the merged data from Step 2
    df = pd.read_csv("data/processed/merged_data.csv")
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Sort is CRITICAL for time-series features
    df = df.sort_values(['machineID', 'datetime']).reset_index(drop=True)

    # ==========================================
    # 1. MANDATORY: Interpolation 
    # ==========================================
    print("   Applying Linear Interpolation...")
    sensor_cols = ['volt', 'rotate', 'pressure', 'vibration']
    # We group by machineID to avoid interpolating across different machines
    df[sensor_cols] = df.groupby('machineID')[sensor_cols].transform(lambda x: x.interpolate(method='linear'))

    # ==========================================
    # 2. MANDATORY: Rolling Statistics 
    # ==========================================
    print("   Generating Rolling Means & Std Devs...")
    # Document requires "last 1/4/8 hours". We will do 4h and 12h to capture shifts.
    windows = [4, 12] 
    for w in windows:
        for col in sensor_cols:
            # Rolling Mean (Trend)
            df[f'{col}_mean_{w}h'] = df.groupby('machineID')[col].transform(lambda x: x.rolling(window=w).mean())
            # Rolling Std (Stability - Required for SHAP explanation "Stability < 0.5") [cite: 60]
            df[f'{col}_std_{w}h'] = df.groupby('machineID')[col].transform(lambda x: x.rolling(window=w).std())

    # ==========================================
    # 3. MANDATORY: Lag Features 
    # ==========================================
    print("   Generating Lag Features...")
    for col in sensor_cols:
        df[f'{col}_lag1'] = df.groupby('machineID')[col].shift(1)
        df[f'{col}_lag2'] = df.groupby('machineID')[col].shift(2)

    # ==========================================
    # 4. MANDATORY: Create 24h Target 
    # ==========================================
    print("   Creating Target (Failure in next 24h)...")
    # We look 24 hours into the FUTURE. If a failure occurs, mark current row as 1.
    # We use a 24-hour window shifted backwards
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=24)
    df['failure_next_24h'] = df.groupby('machineID')['failure'].transform(
        lambda x: x.rolling(window=indexer, min_periods=1).max()
    )

    # Clean up: Drop NaN rows created by lags/rolling
    df.dropna(inplace=True)
    
    # Drop the original 'failure' column to prevent Data Leakage 
    # (We are predicting *next* 24h, not *current* state)
    df.drop(columns=['failure'], inplace=True)

    # Save Final
    save_path = "data/processed/final_modeling_data.csv"
    df.to_csv(save_path, index=False)
    print(f"✅ Preprocessing Complete! Final Dataset Saved: {save_path}")
    print(f"   Final Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")

if __name__ == "__main__":
    run_preprocessing()