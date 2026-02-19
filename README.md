# 🏭 FactoryGuard: IoT Predictive Maintenance System

**Group G-5 | Batch 2026**
*An End-to-End AI Solution for Real-Time Machine Failure Prediction*

---

## 📌 Project Overview
FactoryGuard is an AI-powered system designed to predict industrial machine failures before they happen. By analyzing sensor data (Temperature, Vibration, Voltage, etc.), the system identifies potential risks and provides actionable insights to maintenance teams.

### 💡 Why This Project Stands Out
Unlike standard predictive models, FactoryGuard addresses three critical challenges in Industrial IoT:
1.  **Black Box Problem:** We don't just predict failure; we explain *why* using SHAP (e.g., "Vibration > 45Hz").
2.  **Data Imbalance:** We handled the rarity of failures using SMOTE (Synthetic Minority Over-sampling), ensuring the model doesn't just guess "Safe" all the time.
3.  **Real-World Simulation:** We included a custom simulation tool (`live_simulation.py`) to prove the API works on live, unseen data streams.

### 🌟 Key Features
* **🔮 Predictive AI:** Uses XGBoost Classifier with 97% Recall to detect failures.
* **🔍 Explainable AI:** Integrated **SHAP (SHapley Additive exPlanations)** to identify the *root cause* of every prediction (e.g., "High Vibration").
* **⚡ Real-Time API:** Flask-based REST API capable of serving predictions in <50ms.
* **🌐 Web Dashboard:** User-friendly interface for uploading sensor data CSVs and viewing risk reports.
* **☁️ Cloud Ready:** Configured for deployment on Render/Heroku.

---

## 📊 Dataset Information
**Source:** (https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)

⚠️ **Note on Data Selection:**
The original dataset consists of multiple files (Telemetry, Errors, Maintenance, Failures, Machines).
For this specific project, **we focused exclusively on two key files:**
1.  **Telemetry Data:** Real-time sensor readings (Voltage, Rotation, Pressure, Vibration).
2.  **Failure Data:** Historical logs of machine breakdowns.

*We merged these two sources to create a labeled time-series dataset, allowing the model to learn the direct correlation between sensor fluctuations and machine failure.*

---

## 🛠️ Tech Stack
* **Language:** Python 3.9+
* **Machine Learning:** Scikit-Learn, XGBoost, SHAP, Imbalanced-Learn (SMOTE)
* **Web Framework:** Flask (Python)
* **Data Processing:** Pandas, NumPy
* **Deployment:** Gunicorn, Render

---

## 📂 Project Structure & File Descriptions
Here is a detailed breakdown of the codebase:

```text
IoT_Project/
│
├── data/                   # Raw and Processed Sensor Data
├── models/                 # Stores the trained AI model
│   └── xgb_model.joblib    # The saved XGBoost model file (created after training)
│
├── src/
│   ├── app.py              # 🧠 THE BRAIN: The main Flask web server. It loads the model,
│   │                       # handles web requests, and serves the dashboard.
│   │
│   ├── train_model.py      # 🏋️ TRAINING ENGINE: Runs the ML pipeline. It loads data,
│   │                       # handles class balancing (SMOTE), trains the XGBoost model,
│   │                       # and saves it to the 'models/' folder.
│   │
│   ├── data_loader.py      # ⚙️ DATA PIPELINE: Handles all preprocessing. It reads the
│   │                       # CSV files, calculates rolling averages, merges datasets,
│   │                       # and splits data into Train/Test sets.
│   │
│   ├── templates/
│   │   └── index.html      # 🎨 FRONTEND: The HTML user interface for the Web Dashboard.
│   │
│   └── utils/              # 🛠️ ENGINEERING TOOLS
│       ├── live_simulation.py  # Simulation Tool: Picks random real-world data points
│       │                       # and sends them to the API to test live predictions.
│       │
│       └── create_demo_csv.py  # Test Generator: Creates a 'demo_sensor_data.csv' file
│                               # containing 10 random rows for testing the upload feature.
│
├── requirements.txt        # 📦 DEPENDENCIES: Lists all Python libraries (Flask, SHAP, etc.)
│                           # required to run the project.
│
├── Procfile                # ☁️ CLOUD CONFIG: A special file telling Render/Heroku
│                           # to use Gunicorn to run 'app.py'.
│
└── README.md               # 📖 DOCUMENTATION: The file you are reading right now.