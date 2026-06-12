"""
PID-DFS configuration — edit this file to match your deployment.
All runtime parameters are centralised here so no other file needs touching.
"""

# ── MQTT ──────────────────────────────────────────────────────────────────────
MQTT_BROKER  = "192.168.0.19"   # IP of the MQTT broker
MQTT_PORT    = 1883
MQTT_TOPIC_IN  = "planta/sensores/valvula"   # topic the Jetson subscribes to
MQTT_TOPIC_OUT = "planta/inferencia/resultado"  # topic where predictions are published

# ── Inference model ───────────────────────────────────────────────────────────
# Choose one of: gru | lstm | cnn | mlp
MODEL_NAME   = "gru"
MODEL_PATHS  = {
    "gru":  "Model_onnx/model_gru_onnx_01.onnx",
    "lstm": "Model_onnx/model_lstm_onnx_01.onnx",
    "cnn":  "Model_onnx/model_cnn_onnx_01.onnx",
    "mlp":  "Model_onnx/model_mlp_onnx_01.onnx",
}
SCALER_JSON  = "scaler_params.json"
SEQ_LEN      = 10     # number of consecutive MQTT messages that form one inference input

# ── Sensor feature list (must match the JSON keys published by the PLC) ───────
FEATURE_NAMES = [
    "PT100", "PT101", "PT102",
    "LT100", "LT101",
    "FT100", "DT101",
    "VT101", "OT101", "HT101", "CT101",
    "TT100", "TT101", "TT102",
    "AG101",
    "B100",  "B101",  "B102",
    "XV101", "XV102", "XV103", "XV104", "XV105", "XV117", "XV118",
    "Actual_speed_value_B101",
    "Current_actual_value_B101",
    "Actual_active_power_B101",
    "Energy_consumption_B101",
    "Actual_Torque_B101",
    "Motor_temperature_B101",
]
N_FEATURES = len(FEATURE_NAMES)   # must be 31

# ── PID-DFS gains (used by jetson_pid_dfs.py) ─────────────────────────────────
# Tuned empirically on Jetson AGX Xavier, JetPack 5.1.2 — Ts = 0.5 s
PID_GAINS = {
    #        Kp    Ki     Kd    scale_Hz_per_W
    "gpu": (1.2,  0.10,  0.05,  1e8),
    "emc": (0.3,  0.05,  0.02,  3e7),
    "cpu": (0.6,  0.20,  0.00,  8e7),   # CPU runs in race-to-idle; gains nominal
}
CASCADE_MODE = "GPU→CPU→EMC"
TS = 0.5    # sampling period (s)
SP_GPU_W = 2.0   # GPU power setpoint (W)
SP_EMC_W = 2.0   # EMC power setpoint (W)

# ── Jetson sysfs paths (AGX Xavier defaults) ──────────────────────────────────
GPU_DEVFREQ = "/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b"
CPU_DEVFREQ = "/sys/devices/system/cpu/cpu0/cpufreq"
EMC_BPMP    = "/sys/kernel/debug/bpmp/debug/clk/emc"
GPU_MIN_HZ  = 114_750_000;  GPU_MAX_HZ  = 1_377_000_000
CPU_MIN_KHZ = 115_200;       CPU_MAX_KHZ = 2_265_600
EMC_MIN_HZ  = 204_000_000;  EMC_MAX_HZ  = 2_133_000_000
