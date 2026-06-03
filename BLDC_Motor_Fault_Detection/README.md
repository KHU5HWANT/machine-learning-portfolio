# 🔬 Real-Time Fault Diagnosis in BLDC Motors using Hardware-in-the-Loop Simulation & Machine Learning

This repository contains the complete implementation of my **B.Tech Project (BTP)** focused on real-time fault detection and classification in Brushless DC (BLDC) motors. 

Because physical fault injection can catastrophically damage electrical machines, this project utilizes a **Hardware-in-the-Loop (HIL) Simulation framework**. High-fidelity motor dynamics are simulated inside **MATLAB/Simulink**, and transient current signatures are streamed in real time via **UDP sockets** to a live **Python Dash dashboard** driven by an optimized **XGBoost** classifier.

---

## 🛠️ System Architecture & Data Pipeline

The project establishes a continuous loop across three structural blocks:

    +-----------------------+                    +-------------------------+
    |   MATLAB / SIMULINK   |   UDP Stream       |  PYTHON LIVE DASHBOARD  |
    |  (BLDC Motor Model &  |  ------------->    | (Feature Extraction ->  |
    | Fault Injection GUI)  | (Port 5005, Double)|  XGBoost Classifier)    |
    +-----------------------+                    +-------------------------+

1. **Data Generation & Fault Injection:** A three-phase BLDC motor model runs inside Simulink. Specific electrical and mechanical faults are dynamically injected mid-simulation using step changes.
2. **Real-Time Data Streaming:** A MATLAB script extracts the three-phase stator currents (Ia, Ib, Ic) at high sampling rates, serializes them into system binary bytes, and broadcasts them over a local network using the **User Datagram Protocol (UDP)**.
3. **Feature Extraction & Inference Engine:** A dedicated listener thread in Python buffers incoming UDP packets into sliding frames. It extracts 15 time-and-frequency-domain current signatures (Motor Current Signature Analysis - MCSA) and feeds them to the ML model.
4. **Visual UI Layer:** An interactive Web Dashboard built with Plotly Dash displays live peak FFT amplitudes, three-phase RMS tracks, and instant fault alert metrics.

---

## 📁 Repository Directory Structure

    1_BTP_BLDC_Motor_Fault_Detection/
    │
    ├── README.md                          # Project landing page & documentation
    ├── requirements.txt                   # Local Python environment dependencies
    │
    ├── data_collection/                   # Data engineering layer
    │   └── data_extraction.m              # MATLAB script capturing & packing UDP signals
    │
    ├── simulink/                          # Simulation models
    │   └── bldc_motor_fault_sim.slx       # High-fidelity BLDC motor simulation model
    │
    ├── notebooks/                         # Model development scratchpad
    │   └── model_training_and_export.ipynb # Feature analysis, XGBoost training & export
    │
    ├── src/                               # Core dashboard application
    │   ├── app.py                         # Production dashboard code (Dash UI + UDP Listener)
    │   └── XGb_Motor.joblib               # Exported serial model weights (XGBoost v1.7.6)
    │
    └── assets/                            # Graphical documentation
        ├── waveforms/                     # Extracted fault phase current plots
        └── plots/                         # EDA results (Correlation, PCA separation)

---

## 📊 Feature Extraction & Machine Learning Pipeline

### 1. Motor Current Signature Analysis (MCSA)
Raw currents are windowed locally using a rolling queue configuration (`WINDOW_SIZE = 100`, `STRIDE_STEP = 20`). For every phase loop, five statistical and mathematical metrics are computed:
* **Average (Mean)** & **Root Mean Square (RMS)** for signal magnitude tracking.
* **Peak-to-Peak (P2P)** to monitor extreme voltage/current spikes.
* **Total Harmonic Distortion (THD)** via Fast Fourier Transforms to capture waveform distortion.
* **Peak FFT Amplitude** to extract the fundamental supply frequencies.

### 2. Evaluated Target Faults
The classification head maps current signatures into four operational conditions:
* **`0` - HEALTHY:** Balanced steady-state operation.
* **`1` - OPEN CIRCUIT FAULT:** Total loss of conduction in one of the primary phase lines.
* **`2` - STATOR UNBALANCED FAULT:** Asymmetrical phase impedance modeling internal winding insulation degradation.
* **`3` - UNBALANCED ROTOR LOAD FAULT:** Mechanical load eccentricities manifesting as low-frequency stator modulations.

---

## 🚀 Step-by-Step Execution Guide

### 1. Python Environment Setup
Install the fixed package versions to align with the pre-compiled serialization file:
    pip install dash plotly pandas numpy xgboost==1.7.6 joblib

### 2. Launching the Live Dashboard
Execute the server core file to open the socket binding framework (`port 8050`):
    python src/app.py

*(Note: The script initializes a background socket listening at address `127.0.0.1:5005` awaiting active streams.)*

### 3. Starting the HIL Simulation Loop
1. Open MATLAB and load the simulation model inside `/simulink/bldc_motor_fault_sim.slx`.
2. Execute the tracking matrix routine inside `/data_collection/data_extraction.m`.
3. Hit **Run** in Simulink. Toggle manual switches within the simulation interface to inject unexpected open-phase conditions and inspect the real-time classification changes instantly on your browser at `http://127.0.0.1:8050/`.