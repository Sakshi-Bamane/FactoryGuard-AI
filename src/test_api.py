import requests
import time
import numpy as np

# 1. Simulate Fake Sensor Data
# We generate 20 random numbers to mimic a real machine's input
fake_sensors = list(np.random.rand(28))
payload = {"features": fake_sensors}

print("📡 Sending Data to FactoryGuard API...")

# 2. Start Stopwatch
start = time.time()

try:
    # 3. Send Request to your running Server
    response = requests.post("http://127.0.0.1:5000/predict", json=payload)

    # 4. Stop Stopwatch
    end = time.time()
    latency = (end - start) * 1000

    # 5. Check Results
    print("\n✅ API RESPONSE:")
    print(response.json())
    print("-" * 30)
    print(f"⏱️  Total Latency: {latency:.2f} ms")

    if latency < 50:
        print("🏆 PASS: API is fast enough for Real-Time use (<50ms).")
    else:
        print(f"⚠️  WARNING: API took {latency:.2f}ms (Target: <50ms).")

except Exception as e:
    print(f"❌ Error: {e}")
    print("Make sure your other terminal is still running 'src/app.py'!")