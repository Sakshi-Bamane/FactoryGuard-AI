import pandas as pd
import os

# CONFIG
RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"

def run_ingestion():
    print("🚀 Starting Data Ingestion...")

    # 1. Load Telemetry (The Sensors)
    # This matches the "Ingest Raw Sensor Logs" requirement 
    telemetry_path = os.path.join(RAW_PATH, 'PdM_telemetry.csv')
    print(f"   Loading {telemetry_path}...")
    df_telemetry = pd.read_csv(telemetry_path)
    df_telemetry['datetime'] = pd.to_datetime(df_telemetry['datetime'])

    # 2. Load Failures (The Target)
    failure_path = os.path.join(RAW_PATH, 'PdM_failures.csv')
    print(f"   Loading {failure_path}...")
    df_failures = pd.read_csv(failure_path)
    df_failures['datetime'] = pd.to_datetime(df_failures['datetime'])

    # 3. Merge Them (The Critical Step)
    # We use a LEFT JOIN to keep all sensor readings.
    # If a failure happened, we get the failure detail. If not, we get NaN.
    print("   Merging datasets...")
    df_merged = pd.merge(df_telemetry, df_failures, on=['datetime', 'machineID'], how='left')

    # 4. Create Initial Binary Target
    # NaN means "No Failure" (0). Anything else means "Failure" (1).
    df_merged['failure'] = df_merged['failure'].fillna(0)
    df_merged['failure'] = df_merged['failure'].apply(lambda x: 0 if x == 0 else 1)

    # 5. Save
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    save_file = os.path.join(PROCESSED_PATH, "merged_data.csv")
    df_merged.to_csv(save_file, index=False)
    print(f"✅ Ingestion Complete! File saved to: {save_file}")
    print(f"   Shape: {df_merged.shape}")

if __name__ == "__main__":
    run_ingestion()