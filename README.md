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
├── jetson_pid_dfs.py       # Main PID-DFS controller (GUI + headless)
├── run_experiments.py      # Automated baseline / PID-DFS experiment runner
├── plot_fig3_jitter.py     # Reproduces Fig. 3 (all 4 panels) from a CSV log
├── plot_panel_d.py         # Reproduces Fig. 3(d) (power vs latency) standalone
├── scaler_params.json      # MinMax scaler parameters for DNN inference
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

## PID Controller Parameters

All results in the paper use the following configuration (see `jetson_pid_dfs.py` lines 531–533):

| Domain | Kp  | Ki  | Kd  | Freq. scale (Hz/W) | Mode |
|--------|-----|-----|-----|--------------------|------|
| GPU    | 0.6 | 0.2 | 0.0 | 1 × 10⁸ | PID active |
| CPU    | 0.6 | 0.2 | 0.0 | 8 × 10⁷ | Race-to-idle (RTI) |
| EMC    | 0.6 | 0.2 | 0.0 | 3 × 10⁷ | PID active |

- **Sampling period:** Ts = 0.5 s  
- **Cascade configuration used for all Table I results:** `GPU → CPU → EMC`  
- **Anti-windup:** hard clip to `[f_min, f_max]` per domain after each update  
- **Control loop overhead:** ~107 µs (PID compute) + ~17 ms (sysfs writes) ≈ 3.3 % of Ts

---

## Quickstart

### 1. Configure the Jetson

```bash
sudo bash setup_dvfs.sh     # enable userspace governor
bash setup_permisos.sh      # allow non-root sysfs writes
bash check_dvfs.sh          # verify setup
```

### 2. Run the PID-DFS controller (headless)

```bash
python3 jetson_pid_dfs.py
```

Set `CPU_CONTROL_MODE = "RTI"` (line 110) and `CASCADE_TYPE = "GPU→CPU→EMC"` (line 542) to match the paper configuration.

### 3. Run baseline + PID-DFS comparison automatically

```bash
python3 run_experiments.py
```

Outputs `exp_baseline.csv`, `exp_piddfs.csv`, and `exp_summary.txt`.

### 4. Reproduce Fig. 3 from the paper data

```bash
python3 plot_fig3_jitter.py data/pid_dfs_log_YOLO.csv
# outputs: fig3_jitter.pdf, fig3_jitter.png
# + individual panels: PID_CPU_SP.png, PID_GPU_SP.png, PID_EMC_SP.png

python3 plot_panel_d.py
# outputs: POWER_LATENCY.png (Fig. 3d)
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
