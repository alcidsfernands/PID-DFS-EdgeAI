# PID-DFS: PID-Driven Dynamic Frequency Scaling for Edge AI Inference

> **Companion code and data for:**  
> F. A. de Araújo, S. H. Landaluce, M. I. Angulo —  
> *"A PID-Driven Dynamic Frequency Scaling (PID-DFS) for Reducing Energy in Edge AI Inference on Embedded Systems"*  
> IEEE Embedded Systems Letters, 2026.

This repository contains the complete controller implementation, experimental logs, and figure-generation scripts to reproduce all results in the paper.

---

## Hardware & Software Requirements

| Item | Value |
|------|-------|
| Platform | NVIDIA Jetson AGX Xavier (32 GB) |
| JetPack | 5.1.2 |
| Python | 3.8 |
| Key packages | `numpy`, `pandas`, `matplotlib`, `paho-mqtt` |

> The `userspace` DVFS governor and sysfs write permissions must be enabled before running the controller. See [SETUP_DVFS.md](SETUP_DVFS.md).

---

## Repository Structure

```
PID-DFS-EdgeAI/
├── config.py               # ★ All parameters: MQTT, model, PID gains, sysfs paths
├── inference_worker.py     # ★ Standalone MQTT + ONNX inference worker
├── jetson_pid_dfs.py       # Full PID-DFS controller (GUI + tegrastats + MQTT)
├── run_experiments.py      # Automated baseline / PID-DFS experiment runner
├── plot_fig3_jitter.py     # Reproduces Fig. 3 (all 4 panels) from a CSV log
├── plot_panel_d.py         # Reproduces Fig. 3(d) (power vs latency) standalone
├── scaler_params.json      # MinMax scaler parameters for DNN inference
├── requirements.txt        # Python dependencies
│
├── Model_onnx/             # ONNX models for edge inference (no TF needed)
│   ├── model_gru_onnx_01.onnx
│   ├── model_lstm_onnx_01.onnx
│   ├── model_cnn_onnx_01.onnx
│   └── model_mlp_onnx_01.onnx
│
├── setup_dvfs.sh           # Enables userspace governor on Jetson
├── check_dvfs.sh           # Verifies DVFS governor state
├── setup_permisos.sh       # Grants non-root sysfs write access
├── SETUP_DVFS.md           # Step-by-step DVFS configuration guide
│
├── YOLO/
│   └── yolov4-tiny.cfg     # YOLOv4-tiny architecture config (weights: see below)
│
└── data/
    ├── pid_dfs_log_YOLO.csv   # YOLO v4-tiny — PID-DFS run (Fig. 3, Table I)
    ├── pid_dfs_log_GRU.csv    # GRU  — PID-DFS run
    ├── pid_dfs_log_LSTM.csv   # LSTM — PID-DFS run
    ├── pid_dfs_log_CNN.csv    # CNN  — PID-DFS run
    ├── pid_dfs_log_MLP.csv    # MLP  — PID-DFS run
    ├── exp_baseline.csv       # Default-governor baseline (120 s, same workload)
    ├── exp_piddfs.csv         # PID-DFS run matching baseline conditions
    └── exp_summary.txt        # Summary statistics: power, latency, overhead
```

---

## Configuration

All parameters are centralised in [`config.py`](config.py) — edit that file to adapt to your network and hardware. No other file needs changing.

```python
MQTT_BROKER   = "192.168.0.19"           # IP of your MQTT broker
MQTT_TOPIC_IN = "planta/sensores/valvula" # topic to subscribe (PLC → Jetson)
MODEL_NAME    = "gru"                     # gru | lstm | cnn | mlp
```

## PID Controller Parameters

All results in the paper use the following configuration (see [`config.py`](config.py)):

| Domain | Kp  | Ki   | Kd   | Freq. scale (Hz/W) | Mode |
|--------|-----|------|------|--------------------|------|
| GPU    | 1.2 | 0.10 | 0.05 | 1 × 10⁸ | PID active |
| CPU    | 0.6 | 0.20 | 0.00 | 8 × 10⁷ | Race-to-idle (RTI) |
| EMC    | 0.3 | 0.05 | 0.02 | 3 × 10⁷ | PID active |

- **Sampling period:** Ts = 0.5 s  
- **Cascade configuration:** `GPU → CPU → EMC`  
- **Anti-windup:** hard clip to `[f_min, f_max]` per domain after each update  
- **Control loop overhead:** ~169 µs (PID) + ~1.6 ms (sysfs writes) = **0.36 %** of Ts

---

## Quickstart

### 1. Configure the Jetson

```bash
sudo bash setup_dvfs.sh     # enable userspace governor
bash setup_permisos.sh      # allow non-root sysfs writes
bash check_dvfs.sh          # verify setup
```

### 2. Install Python dependencies

```bash
pip3 install -r requirements.txt
```

### 3. Configure MQTT broker and model

Edit [`config.py`](config.py):

```python
MQTT_BROKER = "192.168.0.19"   # ← your broker IP
MODEL_NAME  = "gru"            # ← gru | lstm | cnn | mlp
```

### 4. Start the MQTT inference worker (standalone)

```bash
python3 inference_worker.py
# or override via env vars:
MODEL_NAME=lstm MQTT_BROKER=10.0.0.5 python3 inference_worker.py
```

The worker subscribes to `MQTT_TOPIC_IN`, buffers 10 consecutive messages (SEQ_LEN), runs ONNX inference, and publishes predictions to `MQTT_TOPIC_OUT`.

### 5. Run the full PID-DFS controller with MQTT inference

```bash
sudo python3 jetson_pid_dfs.py
```

This starts the GUI, tegrastats telemetry, MQTT subscription, ONNX inference thread, and the PID-DFS control loop together.

### 6. Run baseline + PID-DFS comparison automatically

```bash
sudo python3 run_experiments.py
```

Outputs `exp_baseline.csv`, `exp_piddfs.csv`, and `exp_summary.txt`.

### 7. Reproduce Fig. 3 from the paper data

```bash
python3 plot_fig3_jitter.py data/pid_dfs_log_YOLO.csv
# outputs: fig3_jitter.pdf, fig3_jitter.png
# + individual panels: PID_CPU_SP.png, PID_GPU_SP.png, PID_EMC_SP.png

python3 plot_panel_d.py
# outputs: POWER_LATENCY.png (Fig. 3d)
```

---

## MQTT Interface

### Message format (PLC → Jetson)

The PLC or sensor gateway publishes JSON to `MQTT_TOPIC_IN` at every sampling instant. Each message must contain the 31 sensor keys listed in `config.py`:

```json
{
  "PT100": 25.3,  "PT101": 24.8,  "PT102": 25.1,
  "LT100": 0.42,  "LT101": 0.38,
  "FT100": 12.5,  "DT101": 0.05,
  "VT101": 220.1, "OT101": 0.87,  "HT101": 55.2,  "CT101": 0.91,
  "TT100": 23.4,  "TT101": 24.1,  "TT102": 23.9,
  "AG101": 1,
  "B100": 0,  "B101": 1,  "B102": 0,
  "XV101": 1, "XV102": 0, "XV103": 1, "XV104": 0, "XV105": 1,
  "XV117": 0, "XV118": 1,
  "Actual_speed_value_B101": 1450.0,
  "Current_actual_value_B101": 4.2,
  "Actual_active_power_B101": 0.92,
  "Energy_consumption_B101": 0.031,
  "Actual_Torque_B101": 6.1,
  "Motor_temperature_B101": 42.5
}
```

Missing keys default to `0.0`. The inference worker accumulates `SEQ_LEN = 10` consecutive messages before running the model (one prediction every 10 MQTT messages).

### Prediction output (Jetson → broker)

After each inference, the worker publishes to `MQTT_TOPIC_OUT`:

```json
{
  "model":      "gru",
  "prediction": [[0.12, 0.85, 0.03]],
  "latency_ms": 2.34,
  "ts":         1718123456.789
}
```

### Architecture overview

```
PLC / Sensor gateway
        │  JSON @ planta/sensores/valvula
        ▼
   MQTT Broker  ◄──────────────────────────────────────┐
        │                                               │
        ▼                                               │
 inference_worker.py                                    │
  ├── buffer 10 msgs → ONNX inference                  │
  └── publish prediction @ planta/inferencia/resultado  │
        │  latency_ms                                   │
        ▼                                               │
 jetson_pid_dfs.py                                      │
  ├── PID-DFS: adjust GPU/EMC frequency bands          │
  ├── tegrastats: read power                            │
  └── GUI + CSV log                                     │
                                                        │
  (optional: publish power/freq telemetry back) ────────┘
```

---

## Data Format

Each CSV log has one row per Ts = 0.5 s control cycle:

| Column | Description |
|--------|-------------|
| `t` | Elapsed time (s) |
| `PV_GPU_W`, `PV_CPU_W`, `PV_EMC_W` | Measured power per domain (W) |
| `PV_total_W` | Total system power (W) |
| `SP_GPU_manual` | User-defined GPU power setpoint (W) |
| `SP_CPU`, `SP_EMC` | Slave setpoints after cascade propagation (W) |
| `MV_GPU_Hz`, `MV_CPU_Hz`, `MV_EMC_Hz` | PID frequency command (Hz) |
| `cur_GPU_Hz`, `cur_CPU_Hz`, `cur_EMC_Hz` | Measured clock from sysfs (Hz) |
| `lat_p90_ms` | 90th-percentile inference latency (ms) |
| `cascade_type` | Active cascade configuration string |

---

## YOLOv4-tiny Weights

The weights file (24 MB) is not included. Download from the Darknet release:

```bash
wget https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights \
     -O YOLO/yolov4-tiny.weights
```

---

## Citation

```bibtex
@article{araujo2026piddfs,
  author  = {Fernandes Alcides de Ara{\'u}jo and Simon Hugo Landaluce and Martinez Ignacio Angulo},
  title   = {A {PID}-Driven Dynamic Frequency Scaling ({PID-DFS}) for Reducing Energy
             in Edge {AI} Inference on Embedded Systems},
  journal = {IEEE Embedded Systems Letters},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
