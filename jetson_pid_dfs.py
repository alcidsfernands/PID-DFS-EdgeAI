# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
Jetson PID-DFS + Energy Monitor + QoS(Latency) PID (Tkinter + tegrastats + MQTT)
Autor: Alcides (2025) + asistente

- Control PID-DFS (dual-band) sobre GPU, CPU y EMC
- Cascada configurable (master→slaves):
    GPU→EMC→CPU
    GPU→CPU→EMC
    EMC→GPU→CPU
    CPU→EMC→GPU
- Filtro 1er orden (opcional) sobre SP_CPU y SP_EMC (slaves)
- PID exterior de latencia: ajusta SP_GPU (boost) para evitar latencia excesiva
- tegrastats en tiempo real (sin retrasos): cmd=["tegrastats"], bufsize=1, lectura línea a línea
- Threads separados: tegrastats, mqtt, inferencia, control
- Inicializa siempre a clocks máximos
- CSV logging completo + GUI con gráficas PV y SP
"""

import os
import sys
import time
import csv
import re
import json
import math
import threading
import subprocess
from collections import deque
import queue
import traceback
import cv2
# ---- Keras "batch_shape" workaround (si tienes keras3 instalado) ----
# Esto fuerza a TF a usar "legacy keras" si está disponible en tu build.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import nvtx
import paho.mqtt.client as mqtt

# Tkinter + Matplotlib
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ===================== CONFIG =====================
# All parameters are loaded from config.py — edit that file instead of this one.
import config as _cfg

LOG_PATH    = "./pid_dfs_log_full.csv"
MODEL_PATH  = _cfg.MODEL_PATHS.get(_cfg.MODEL_NAME, _cfg.MODEL_PATHS["gru"])
SCALER_JSON = _cfg.SCALER_JSON
MQTT_BROKER = _cfg.MQTT_BROKER
MQTT_PORT   = _cfg.MQTT_PORT
MQTT_TOPIC  = _cfg.MQTT_TOPIC_IN
SEQ_LEN     = _cfg.SEQ_LEN

# Sampling
Ts = 0.02  # loop control
GUI_DT_MS = 500  # intervalo de refresco GUI en ms (200 ms -> 5 FPS)
HIST_SECONDS = 300  # duración de las gráficas en segundos (5 min)
MAX_PLOT_POINTS = 300  # puntos máximos a dibujar para mantener GUI responsiva
TEGR_STATS_DT_MS = 20  # refresco de tegrastats (ms)1

# Carbon intensity (kgCO2/J). (0.184 kg/kWh) / (3.6e6 J/kWh)
CARBON_INTENSITY = 0.184 / 3.6e6

# Split heurístico si solo aparece SYS5V
SPLIT_GPU, SPLIT_CPU, SPLIT_EMC = 0.5, 0.3, 0.2

# Rutas sysfs — from config.py
GPU_DEVFREQ  = _cfg.GPU_DEVFREQ
CPU_DEVFREQ  = _cfg.CPU_DEVFREQ
EMC_BPMP_DIR = _cfg.EMC_BPMP
EMC_RATE     = os.path.join(EMC_BPMP_DIR, "rate")

# Frequency limits — from config.py
GPU_MIN_ALLOWED     = _cfg.GPU_MIN_HZ
GPU_MAX_ALLOWED     = _cfg.GPU_MAX_HZ
CPU_MIN_ALLOWED_KHZ = _cfg.CPU_MIN_KHZ
CPU_MAX_ALLOWED_KHZ = _cfg.CPU_MAX_KHZ
EMC_MIN_ALLOWED     = _cfg.EMC_MIN_HZ
EMC_MAX_ALLOWED     = _cfg.EMC_MAX_HZ

# PID gains — from config.py (Kp, Ki, Kd, scale_Hz_per_W)
GAIN_GPU = _cfg.PID_GAINS["gpu"][3]
GAIN_CPU = _cfg.PID_GAINS["cpu"][3]
GAIN_EMC = _cfg.PID_GAINS["emc"][3]

# Anti-windup: saturación dura en [domain_MIN, domain_MAX].
# Previene acumulación integral cuando MV está saturada (rate-limiter implícito).
ANTIWINDUP_ENABLED = True  # siempre activo via np.clip en cada MV update
JITTER_WINDOW = 20          # muestras para calcular jitter (std rolling)

# Modo de control CPU:
#   "PID"  -> PID activo en CPU (puede causar oscilaciones a baja carga)
#   "RTI"  -> Race-to-idle: CPU a máxima frecuencia para terminar rápido y luego idle
# Ver Fig. 2 del paper: cuando PID CPU activa, freq baja a 115 MHz y utilización sube.
# RTI es más eficiente cuando carga CPU < ~30% (latencia corta).
CPU_CONTROL_MODE = "RTI"   # "PID" | "RTI"

# Modo baseline (sin PID): mantiene clocks a máximo para comparación con governor default
BASELINE_MODE = False

# Log de overhead del loop de control (microsegundos)
OVERHEAD_LOG_ENABLED = True

# Para evitar “hang” por saturación de cola
INFER_QUEUE_MAX = 10

# Features (de tu planta)
FEATURE_NAMES = [
    'PT100', 'PT101', 'PT102', 'LT100', 'LT101', 'FT100', 'DT101',
    'VT101', 'OT101', 'HT101', 'CT101', 'TT100', 'TT101', 'TT102',
    'AG101', 'B100', 'B101', 'B102', 'XV101', 'XV102', 'XV103', 'XV104',
    'XV105', 'XV117', 'XV118', 'Actual_speed_value_B101',
    'Current_actual_value_B101', 'Actual_active_power_B101',
    'Energy_consumption_B101', 'Actual_Torque_B101', 'Motor_temperature_B101'
]
assert len(FEATURE_NAMES) == 31
N_FEATURES = 31


#========================= YOLO SETUP =============================================
# --- YOLOv4 (Darknet) ---
USE_YOLOV4 = False  # si False, usa tu GRU como ahora

YOLO_CFG   = "YOLO/yolov4-tiny.cfg"
YOLO_WEIGHTS = "YOLO/yolov4-tiny.weights"
#YOLO_NAMES = "yolo/coco.names"   # opcional si quieres clases

YOLO_INP_SIZE = 416  # 416 o 608 (416 suele ir mejor en Jetson)
YOLO_CONF_TH = 0.25
YOLO_NMS_TH  = 0.45




def load_yolov4(cfg_path, weights_path, use_cuda_if_available=True):
    net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
    # Si tu OpenCV está compilado con CUDA, esto acelera mucho:
    if use_cuda_if_available:
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
        except Exception:
            # fallback CPU
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layer_names = net.getLayerNames()
    out_names = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, out_names

def yolov4_forward(net, out_names, frame_bgr, inp=416):
    import cv2
    import numpy as np

    if frame_bgr is None:
        raise ValueError("frame is None")

    frame = frame_bgr

    # (H,W) -> (H,W,3)
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # (H,W,1) -> (H,W,3)
    elif len(frame.shape) == 3 and frame.shape[2] == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # (H,W,4) -> (H,W,3)
    elif len(frame.shape) == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    if len(frame.shape) != 3 or frame.shape[2] != 3:
        raise ValueError(f"Frame inválido: shape={frame.shape}, dtype={frame.dtype}")

    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (inp, inp), swapRB=True, crop=False)
    net.setInput(blob)
    return net.forward(out_names)









# ===================== SYSFS UTILS =====================
def read_int(path, default=None):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except Exception:
        return default

def write_int(path, value):
    try:
        with open(path, "w") as f:
            f.write(str(int(value)))
        return True
    except PermissionError:
        print(f"❌ PERMISO DENEGADO escribiendo {path}. Necesitas ejecutar como root o dar permisos sysfs.")
        return False
    except Exception as e:
        print(f"⚠️  Error escribiendo {path}: {e}")
        return False

def list_ints_from_file(path):
    try:
        with open(path) as f:
            return [int(x) for x in f.read().split() if x.strip().isdigit()]
    except Exception:
        return []

def nearest(value, options):
    if not options:
        return int(value)
    return int(min(options, key=lambda x: abs(x - value)))

def get_available_freqs_gpu():
    return list_ints_from_file(os.path.join(GPU_DEVFREQ, "available_frequencies"))

def get_available_freqs_cpu():
    return list_ints_from_file(os.path.join(CPU_DEVFREQ, "scaling_available_frequencies"))

# ---------------- Current frequency readers (sysfs) ----------------
def read_current_gpu_freq_hz():
    # Try common devfreq cur_freq (usually in Hz)
    p = os.path.join(GPU_DEVFREQ, "cur_freq")
    v = read_int(p, None)
    if v is not None:
        return float(v)
    # fallback: try 'gpu_freq' or other names if present
    for name in ("gpuclk", "current_frequency"):
        p = os.path.join(GPU_DEVFREQ, name)
        v = read_int(p, None)
        if v is not None:
            return float(v)
    return 0.0

def read_current_cpu_freq_hz():
    # scaling_cur_freq usually in kHz
    p = os.path.join(CPU_DEVFREQ, "scaling_cur_freq")
    v = read_int(p, None)
    if v is not None:
        return float(v) * 1000.0
    # try cpuinfo_cur_freq
    p = os.path.join(CPU_DEVFREQ, "cpuinfo_cur_freq")
    v = read_int(p, None)
    if v is not None:
        return float(v) * 1000.0
    return 0.0

def read_current_emc_freq_hz():
    # EMC 'rate' typically reports Hz
    v = read_int(EMC_RATE, None)
    if v is not None:
        return float(v)
    return 0.0

def autodetect_limits():
    global GPU_MIN_ALLOWED, GPU_MAX_ALLOWED
    global CPU_MIN_ALLOWED_KHZ, CPU_MAX_ALLOWED_KHZ
    global EMC_MIN_ALLOWED, EMC_MAX_ALLOWED

    g = get_available_freqs_gpu()
    if g:
        GPU_MIN_ALLOWED, GPU_MAX_ALLOWED = min(g), max(g)

    c = get_available_freqs_cpu()
    if c:
        CPU_MIN_ALLOWED_KHZ, CPU_MAX_ALLOWED_KHZ = min(c), max(c)

    if os.path.isdir(EMC_BPMP_DIR):
        emn = read_int(os.path.join(EMC_BPMP_DIR, "min_rate"), None)
        emx = read_int(os.path.join(EMC_BPMP_DIR, "max_rate"), None)
        if emn: EMC_MIN_ALLOWED = emn
        if emx: EMC_MAX_ALLOWED = emx

def check_and_set_dvfs_governors():
    """Verifica y configura gobernadores DVFS a userspace si es necesario."""
    print("\n🔍 Verificando gobernadores DVFS...")
    
    # CPU Governor
    cpu_gov_path = os.path.join(CPU_DEVFREQ, "scaling_governor")
    current_gov = read_int(cpu_gov_path, None)
    if current_gov is None:
        try:
            with open(cpu_gov_path) as f:
                current_gov = f.read().strip()
        except Exception:
            current_gov = "unknown"
    
    print(f"  CPU governor actual: {current_gov}")
    
    # GPU Governor (si existe)
    gpu_gov_path = os.path.join(GPU_DEVFREQ, "governor")
    if os.path.exists(gpu_gov_path):
        try:
            with open(gpu_gov_path) as f:
                gpu_gov = f.read().strip()
            print(f"  GPU governor actual: {gpu_gov}")
        except Exception as e:
            print(f"  ⚠️  No se pudo leer GPU governor: {e}")
    
    print("✅ DVFS check completado. Si hay permisos denegados, ejecuta setup_dvfs.sh primero.\n")

def set_max_clocks():
    # GPU band fijo en max
    write_int(os.path.join(GPU_DEVFREQ, "min_freq"), GPU_MAX_ALLOWED)
    write_int(os.path.join(GPU_DEVFREQ, "max_freq"), GPU_MAX_ALLOWED)
    # CPU max
    write_int(os.path.join(CPU_DEVFREQ, "scaling_min_freq"), CPU_MAX_ALLOWED_KHZ)
    write_int(os.path.join(CPU_DEVFREQ, "scaling_max_freq"), CPU_MAX_ALLOWED_KHZ)
    # EMC max (puede fallar sin ser crítico)
    #write_int(EMC_RATE, EMC_MAX_ALLOWED)

def set_default_clocks():
    # “automático” aquí lo devolvemos a rangos amplios (min..max)
    write_int(os.path.join(GPU_DEVFREQ, "min_freq"), GPU_MIN_ALLOWED)
    write_int(os.path.join(GPU_DEVFREQ, "max_freq"), GPU_MAX_ALLOWED)
    write_int(os.path.join(CPU_DEVFREQ, "scaling_min_freq"), CPU_MIN_ALLOWED_KHZ)
    write_int(os.path.join(CPU_DEVFREQ, "scaling_max_freq"), CPU_MAX_ALLOWED_KHZ)
    #write_int(EMC_RATE, EMC_MIN_ALLOWED)

# ===================== DVFS ACTUATORS =====================
# OPTIMIZACIÓN: Cache los últimos valores escritos para evitar I/O repetida
_dvfs_cache = {
    "gpu_min": None, "gpu_max": None,
    "cpu_min": None, "cpu_max": None,
    "emc": None
}

def set_gpu_band(mv_hz, error):
    mv_hz = int(np.clip(mv_hz, GPU_MIN_ALLOWED, GPU_MAX_ALLOWED))
    opts = get_available_freqs_gpu()
    mv_hz = nearest(mv_hz, opts) if opts else mv_hz

    # If pin mode enabled, set both min and max to MV (force exact freq)
    try:
        pin = bool(shared.dvfs_pin_mode)
    except Exception:
        pin = True

    if pin:
        mn, mx = mv_hz, mv_hz
    else:
        # original behaviour: expand/shrink a band depending on error sign
        if error < 0:
            mn, mx = GPU_MIN_ALLOWED, mv_hz
        else:
            mn, mx = mv_hz, GPU_MAX_ALLOWED

    # Solo escribir si cambió
    if _dvfs_cache["gpu_min"] != mn or _dvfs_cache["gpu_max"] != mx:
        ok1 = write_int(os.path.join(GPU_DEVFREQ, "min_freq"), mn)
        ok2 = write_int(os.path.join(GPU_DEVFREQ, "max_freq"), mx)
        if ok1 and ok2:
            _dvfs_cache["gpu_min"] = mn
            _dvfs_cache["gpu_max"] = mx
            return (ok1 and ok2), mn, mx
    
    return True, mn, mx

def set_cpu_band(mv_hz, error):
    # Convert to kHz and clip, then pin both scaling_min and scaling_max
    mv_khz = int(np.clip(mv_hz, CPU_MIN_ALLOWED_KHZ*1000, CPU_MAX_ALLOWED_KHZ*1000) // 1000)
    opts = get_available_freqs_cpu()
    mv_khz = nearest(mv_khz, opts) if opts else mv_khz

    try:
        pin = bool(shared.dvfs_pin_mode)
    except Exception:
        pin = True

    if pin:
        mn, mx = mv_khz, mv_khz
    else:
        # original behaviour: create a band towards min or max depending on error
        if error < 0:
            mn, mx = CPU_MIN_ALLOWED_KHZ, mv_khz
        else:
            mn, mx = mv_khz, CPU_MAX_ALLOWED_KHZ

    # Solo escribir si cambió
    if _dvfs_cache["cpu_min"] != mn or _dvfs_cache["cpu_max"] != mx:
        ok1 = write_int(os.path.join(CPU_DEVFREQ, "scaling_min_freq"), mn)
        ok2 = write_int(os.path.join(CPU_DEVFREQ, "scaling_max_freq"), mx)
        if ok1 and ok2:
            _dvfs_cache["cpu_min"] = mn
            _dvfs_cache["cpu_max"] = mx
            return (ok1 and ok2), mn*1000, mx*1000
    
    return True, mn*1000, mx*1000

def get_available_freqs_emc():
    # lee la tabla DVFS si existe
    return list_ints_from_file(os.path.join(EMC_BPMP_DIR, "dvfs_table"))

def emc_unlock():
    lockp = os.path.join(EMC_BPMP_DIR, "mrq_rate_locked")
    v = read_int(lockp, None)
    if v is None:
        return True
    if v != 0:
        return write_int(lockp, 0)
    return True

def set_emc_rate_band(mv_hz, error):
    # Asegura desbloqueo
    emc_unlock()

    mv_hz = int(np.clip(mv_hz, EMC_MIN_ALLOWED, EMC_MAX_ALLOWED))

    # cuantizar a DVFS steps si hay tabla
    opts = get_available_freqs_emc()
    mv_hz = nearest(mv_hz, opts) if opts else mv_hz

    # Solo escribir si cambia (para no meter jitter)
    if _dvfs_cache["emc"] is None or abs(_dvfs_cache["emc"] - mv_hz) > 0:
        ok = write_int(EMC_RATE, mv_hz)
        if ok:
            _dvfs_cache["emc"] = mv_hz
            # lee-back opcional para confirmar
            rb = read_int(EMC_RATE, None)
            if rb is not None:
                mv_hz = rb
        return ok, mv_hz, mv_hz

    return True, mv_hz, mv_hz


# ===================== POWER READERS =====================
def parse_tegrastats(line):
    def get(pattern):
        m = re.search(pattern, line)
        return float(m.group(1)) if m else 0.0

    P_GPU_mW = get(r"GPU\s+(\d+\.?\d*)mW")
    P_CPU_mW = get(r"CPU\s+(\d+\.?\d*)mW")
    P_SOC_mW = get(r"SOC\s+(\d+\.?\d*)mW")
    P_SYS5V_mW = get(r"SYS5V\s+(\d+\.?\d*)mW")

    return {
        "P_GPU_mW": P_GPU_mW,
        "P_CPU_mW": P_CPU_mW,
        "P_SOC_mW": P_SOC_mW,
        "P_SYS5V_W": P_SYS5V_mW/1000.0,
    }

def read_power_sysfs_ina3221():
    base = "/sys/bus/i2c/drivers/ina3221x"
    powers = []
    try:
        for root, _, files in os.walk(base):
            for f in files:
                if f.startswith("in_power") and f.endswith("_input"):
                    with open(os.path.join(root, f)) as ff:
                        powers.append(float(ff.read().strip()))
        if len(powers) >= 3:
            P_CPU_GPU = powers[0] / 1e3
            P_SOC = powers[1] / 1e3
            P_TOTAL = powers[2] / 1e3
            return {
                "P_CPU_W": P_CPU_GPU*0.6,
                "P_GPU_W": P_CPU_GPU*0.4,
                "P_SOC_W": P_SOC,
                "P_SYS5V_W": P_TOTAL,
            }
    except Exception:
        pass
    return {"P_CPU_W":0.0,"P_GPU_W":0.0,"P_SOC_W":0.0,"P_SYS5V_W":0.0}


# ===================== SCALER =====================
def load_scaler(path):
    try:
        with open(path, "r") as f:
            p = json.load(f)
        data_min = np.array(p["data_min"], dtype=np.float32)
        data_max = np.array(p["data_max"], dtype=np.float32)
        data_range = np.maximum(data_max - data_min, 1e-8)
        return (data_min, data_range)
    except Exception as e:
        print("⚠️ scaler_params.json no disponible, se usará identidad:", e)
        return (np.zeros((N_FEATURES,), dtype=np.float32), np.ones((N_FEATURES,), dtype=np.float32))

def transform(X, data_min, data_range):
    X = np.array(X, dtype=np.float32)
    return (X - data_min) / data_range


# ===================== GLOBAL SHARED STATE =====================
class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False

        # PV power
        self.pv_gpu = 0.0
        self.pv_cpu = 0.0
        self.pv_emc = 0.0
        self.pv_total = 0.0

        # Energy
        self.energy_j = 0.0
        self.co2_mg = 0.0

        # Manual SP
        self.sp_gpu = 2.0
        self.sp_cpu = 2.0
        self.sp_emc = 2.0

        # Effective SP (after latency PID)
        self.sp_gpu_eff = 2.0

        # PID gains (power) — tuned per domain (Ts=0.5s)
        # GPU: dominant domain, higher Kp for fast tracking; Kd=0.05 damps overshoot
        self.kp_gpu = 1.2;  self.ki_gpu = 0.10; self.kd_gpu = 0.05
        # CPU: race-to-idle mode; gains nominal but RTI overrides
        self.kp_cpu = 0.6;  self.ki_cpu = 0.20; self.kd_cpu = 0.0
        # EMC: conservative — limited direct authority due to CPU/GPU coupling
        self.kp_emc = 0.3;  self.ki_emc = 0.05; self.kd_emc = 0.02

        # Enable per PID
        self.enable_gpu = True
        self.enable_cpu = True
        self.enable_emc = True

        # Cascada
        self.cascade_enabled = False
        self.cascade_type = "GPU→EMC→CPU"
        self.factor1 = 0.8
        self.factor2 = 0.6

        # Filter for slaves
        self.filter_enabled = False
        self.alpha = 0.2
        self._sp_cpu_prev = None
        self._sp_emc_prev = None

        # Latency PID
        self.enable_latency_pid = False
        self.lat_target_ms = 50.0
        self.kp_lat = 0.1
        self.ki_lat = 0.01
        self.kd_lat = 0.0

        # Deadband (banda muerta)
        self.deadband_gpu = 0.1   
        self.deadband_cpu = 0.1
        self.deadband_emc = 0.1
        self.deadband_lat = 1.5   # reducido para que latency PID actúe más sensiblemente

        # DVFS MVs (Hz)
        self.u_gpu = float(GPU_MAX_ALLOWED)
        self.u_cpu = float(CPU_MAX_ALLOWED_KHZ*1000)
        self.u_emc = float(EMC_MAX_ALLOWED)

        # Bands
        self.band_gpu = (GPU_MIN_ALLOWED, GPU_MAX_ALLOWED)
        self.band_cpu = (CPU_MIN_ALLOWED_KHZ*1000, CPU_MAX_ALLOWED_KHZ*1000)
        self.band_emc = (EMC_MIN_ALLOWED, EMC_MIN_ALLOWED)

        # Latency stats
        self.latency_ms = None
        self.lat_p50 = None
        self.lat_p90 = None
        self.lat_last = None  # Last actual inference latency in ms

        # Jitter stats (ventana rolling JITTER_WINDOW muestras)
        self.lat_jitter_ms = None   # std de la ventana
        self.lat_cv_pct    = None   # coeficiente de variación (%)
        self.lat_max_ms    = None   # máximo absoluto de la ventana
        self.lat_min_ms    = None   # mínimo absoluto de la ventana

        # Current frequencies (Hz)
        self.cur_gpu_hz = 0.0
        self.cur_cpu_hz = 0.0
        self.cur_emc_hz = 0.0

        # Race-to-idle
        self.rti_enabled = False
        self.rti_latency_margin = 0.80   # si p90 < margin*target => puede “idle”
        self.rti_hold_s = 1.0            # hysteresis time

        # Modo de control CPU (refleja CPU_CONTROL_MODE global, ajustable en GUI)
        self.cpu_control_mode = CPU_CONTROL_MODE  # “PID” | “RTI”

        # Baseline (sin PID activo)
        self.baseline_mode = BASELINE_MODE

        # Overhead timing (us) - actualizados por control_thread_fn
        self.t_pid_compute_us = 0.0
        self.t_sysfs_write_us = 0.0
        self._rti_active = False
        self._rti_last_switch = 0.0

        # Last DVFS write status flags (True = last write succeeded)
        self.last_write_gpu_ok = True
        self.last_write_cpu_ok = True
        self.last_write_emc_ok = True

        # DVFS mode: if True, pin min==max to force exact frequency (userspace-like)
        # if False, write bands (min/max) as ranges (original behaviour)
        self.dvfs_pin_mode = True

shared = Shared()
# FLAGS: cambiar a multiprocesamiento si es True
USE_MULTIPROC = False

def replace_shared_with_manager():
    """Convierte el objeto `shared` en un Namespace gestionado por multiprocessing.Manager().
    Debe llamarse antes de lanzar procesos.
    """
    global shared
    mgr = mp.Manager()
    ns = mgr.Namespace()
    # copiar atributos desde Shared instance
    for k, v in shared.__dict__.items():
        try:
            setattr(ns, k, v)
        except Exception:
            pass
    # sustituir lock por un Lock multiproceso
    try:
        ns.lock = mgr.Lock()
    except Exception:
        ns.lock = mp.Lock()
    shared = ns

# History for plots
hist_len = int(HIST_SECONDS / Ts)
# limitar a un tamaño razonable para que la GUI no se bloquee
hist_len = min(max(hist_len, 100), 1000)
hist_t = deque(maxlen=hist_len)
hist_pv_gpu = deque(maxlen=hist_len)
hist_pv_cpu = deque(maxlen=hist_len)
hist_pv_emc = deque(maxlen=hist_len)
hist_sp_gpu = deque(maxlen=hist_len)
hist_sp_gpu_eff = deque(maxlen=hist_len)
hist_sp_cpu = deque(maxlen=hist_len)
hist_sp_emc = deque(maxlen=hist_len)
# Historiales de MV (actuadores)
hist_u_gpu = deque(maxlen=hist_len)
hist_u_cpu = deque(maxlen=hist_len)
hist_u_emc = deque(maxlen=hist_len)
# Historiales de frecuencias actuales (Hz -> guardamos en MHz para graficar)
hist_cur_u_gpu = deque(maxlen=hist_len)
hist_cur_u_cpu = deque(maxlen=hist_len)
hist_cur_u_emc = deque(maxlen=hist_len)
inference_queue = queue.Queue(maxsize=INFER_QUEUE_MAX)
latency_deque = deque(maxlen=80)
lat_lock = threading.Lock()

# MQTT buffer
seq_buffer = deque(maxlen=SEQ_LEN)


# ===================== THREAD: tegrastats realtime =====================
def tegrastats_thread_fn():
    """
    Lee tegrastats SIN --interval (tu fix) y actualiza PVs.
    """
    cmd = ["tegrastats", "--interval", "1"]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1,
            universal_newlines=True
        )
    except Exception as e:
        print("❌ No se pudo lanzar tegrastats:", e)
        return

    prev_t = time.time()
    while True:
        with shared.lock:
            if not shared.running:
                break

        line = proc.stdout.readline()
        if not line:
            time.sleep(0.01)
            continue

        stats = parse_tegrastats(line)
        p_gpu = stats["P_GPU_mW"]/1000.0
        p_cpu = stats["P_CPU_mW"]/1000.0
        p_soc = stats["P_SOC_mW"]/1000.0
        p_sys = stats["P_SYS5V_W"]

        if (p_gpu > 0) or (p_cpu > 0) or (p_soc > 0):
            pv_gpu, pv_cpu, pv_emc = p_gpu, p_cpu, p_soc
            pv_total = pv_gpu + pv_cpu + pv_emc
        elif p_sys > 0:
            pv_total = p_sys
            pv_gpu = pv_total*SPLIT_GPU
            pv_cpu = pv_total*SPLIT_CPU
            pv_emc = pv_total*SPLIT_EMC
        else:
            fall = read_power_sysfs_ina3221()
            pv_total = fall["P_SYS5V_W"]
            pv_gpu = fall["P_GPU_W"]
            pv_cpu = fall["P_CPU_W"]
            pv_emc = fall["P_SOC_W"]

        now = time.time()
        dt = now - prev_t
        prev_t = now

        with shared.lock:
            shared.pv_gpu = float(pv_gpu)
            shared.pv_cpu = float(pv_cpu)
            shared.pv_emc = float(pv_emc)
            shared.pv_total = float(pv_total)

            # energy integrate
            shared.energy_j += shared.pv_total * dt
            shared.co2_mg = shared.energy_j * CARBON_INTENSITY * 1e6

    try:
        proc.terminate()
    except Exception:
        pass


# ===================== THREAD: MQTT =====================
def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode(errors="ignore"))
        data.pop("timestamp", None)
        row = [float(data.get(k, 0.0)) for k in FEATURE_NAMES]
        seq_buffer.append(row)

        if len(seq_buffer) >= SEQ_LEN:
            # construye secuencia y empuja a cola (sin bloquear)
            X = np.array(seq_buffer, dtype=np.float32)
            try:
                inference_queue.put_nowait(X)
            except queue.Full:
                # drop si está llena (no bloquea)
                pass
    except Exception as e:
        print("⚠️ MQTT parse error:", e)

def mqtt_thread_fn():
    client = mqtt.Client(protocol=mqtt.MQTTv311)
    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
    client.subscribe(MQTT_TOPIC)
    # loop en este hilo
    while True:
        with shared.lock:
            if not shared.running:
                break
        try:
            client.loop(timeout=0.2)
        except Exception:
            time.sleep(0.1)
    try:
        client.disconnect()
    except Exception:
        pass


# ===================== THREAD: Inference =====================
def try_load_model(model_path):
    """
    Evita el crash por 'batch_shape' en Keras3:
    - fuerza TF legacy keras (env)
    - compile=False
    - si falla, devuelve None (se usa fallback carga sintética GPU)
    """
    try:
        m = tf.keras.models.load_model(model_path, compile=False)
        return m
    except Exception as e:
        print("⚠️ No se pudo cargar el modelo (se usará fallback GPU-load):", e)
        return None


def inference_thread_fn():



     # --- modo YOLOv4 ---
    if USE_YOLOV4:
        print("YOLO LOADED")
        try:
            net, out_names = load_yolov4(YOLO_CFG, YOLO_WEIGHTS, use_cuda_if_available=True)
            # warmup con frame dummy
            dummy = np.zeros((YOLO_INP_SIZE, YOLO_INP_SIZE, 3), dtype=np.uint8)
            for _ in range(3):
                _ = yolov4_forward(net, out_names, dummy, inp=YOLO_INP_SIZE)

            try:
                inference_queue.put_nowait(dummy)
            except queue.Full:
                pass

        except Exception as e:
            print("❌ No se pudo cargar YOLOv4 (fallback):", e)
            net, out_names = None, None

        while True:
            with shared.lock:
                if not shared.running:
                    break

            try:
                frame = inference_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                t0 = time.time()
                with nvtx.annotate("YOLOv4_inference"):
                    if net is not None:
                        _ = yolov4_forward(net, out_names, frame, inp=YOLO_INP_SIZE)
                    else:
                        # fallback ligero CPU
                        tmp = np.random.rand(64, 64).astype(np.float32)
                        _ = np.dot(tmp, tmp)
                lat_ms = (time.time() - t0) * 1000.0

                with lat_lock:
                    latency_deque.append(lat_ms)
                with shared.lock:
                    shared.lat_last = lat_ms

            except Exception as e:
                print("❌ Error YOLO inference:", e)
                traceback.print_exc()

            try:
                inference_queue.task_done()
            except Exception:
                pass

        return



    print("DNN LOADED")


    data_min, data_range = load_scaler(SCALER_JSON)
    model = try_load_model(MODEL_PATH)

    # warmup
    dummy = np.zeros((1, SEQ_LEN, N_FEATURES), dtype=np.float32)
    try:
        for _ in range(3):
            if model is not None:
                model.predict(dummy, verbose=0)
            else:
                # Fallback ligero en CPU (no generar carga GPU sintética)
                tmp = np.random.rand(16, 16).astype(np.float32)
                _ = np.dot(tmp, tmp)
    except Exception:
        pass

    while True:
        with shared.lock:
            if not shared.running:
                break

        try:
            X_seq = inference_queue.get(timeout=0.2)  # (10,31)
        except queue.Empty:
            continue

        try:
            X_scaled = transform(X_seq, data_min, data_range).reshape((1, SEQ_LEN, N_FEATURES))
            t0 = time.time()
            with nvtx.annotate("DNN_inference"):
                if model is not None:
                    _ = model.predict(X_scaled, verbose=0)
                else:
                    # Fallback ligero en CPU cuando no hay modelo
                    tmp = np.random.rand(16, 16).astype(np.float32)
                    _ = np.dot(tmp, tmp)
            lat_ms = (time.time() - t0) * 1000.0

            with lat_lock:
                latency_deque.append(lat_ms)
            
            # Store the actual inference latency in shared state
            with shared.lock:
                shared.lat_last = lat_ms

        except Exception as e:
            print("❌ Error inference:", e)
            traceback.print_exc()

        try:
            inference_queue.task_done()
        except Exception:
            pass


# ===================== THREAD: Control (PID + DVFS) =====================
def control_thread_fn():
    # PID memory
    e1g=e2g=0.0
    e1c=e2c=0.0
    e1e=e2e=0.0

    # Latency PID memory
    le1=le2=0.0
    lat_integral = 0.0

    # init MVs to max
    with shared.lock:
        shared.u_gpu = float(GPU_MAX_ALLOWED)
        shared.u_cpu = float(CPU_MAX_ALLOWED_KHZ*1000)
        shared.u_emc = float(EMC_MAX_ALLOWED)

    set_max_clocks()

    # CSV log with buffering to avoid excessive I/O
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    try:
        f = open(LOG_PATH, "w", newline="", buffering=1)  # line buffering
        wr = csv.writer(f)
        csv_ok = True
        print(f"📝 Logging to: {LOG_PATH}")
    except Exception as e:
        print(f"❌ Error abriendo log file: {e}")
        f = None
        wr = None
        csv_ok = False
    
    csv_buffer = []
    CSV_BUFFER_SIZE = 10  # flush every 10 rows
    wr.writerow([
        "t",
        "lat_last_ms","lat_p50_ms","lat_p90_ms",
        "PV_total_W","PV_GPU_W","PV_CPU_W","PV_EMC_W",
        "SP_GPU_manual","SP_GPU_eff","SP_CPU","SP_EMC",
        "MV_GPU_Hz","MV_CPU_Hz","MV_EMC_Hz",
        "cur_GPU_Hz","cur_CPU_Hz","cur_EMC_Hz",
        "GPU_band_min","GPU_band_max",
        "CPU_band_min","CPU_band_max",
        "EMC_rate",
        "cascade_enabled","cascade_type","filter_enabled","rti_enabled","lat_pid_enabled",
        "cpu_control_mode","baseline_mode",
        "last_write_gpu_ok","last_write_cpu_ok","last_write_emc_ok",
        "CPU_governor","GPU_governor",
        "t_pid_compute_us","t_sysfs_write_us",
        "lat_jitter_ms","lat_cv_pct","lat_max_ms","lat_min_ms",
        "Energy_J","CO2_mg"
    ])
    f.flush()

    t0 = time.time()
    prev = time.time()

    while True:
        time.sleep(Ts)

        with shared.lock:
            if not shared.running:
                break

            # snapshot PV + params
            pv_gpu = shared.pv_gpu
            pv_cpu = shared.pv_cpu
            pv_emc = shared.pv_emc
            pv_total = shared.pv_total

            sp_gpu_manual = float(shared.sp_gpu)
            sp_cpu_manual = float(shared.sp_cpu)
            sp_emc_manual = float(shared.sp_emc)

            kp_gpu,ki_gpu,kd_gpu = shared.kp_gpu,shared.ki_gpu,shared.kd_gpu
            kp_cpu,ki_cpu,kd_cpu = shared.kp_cpu,shared.ki_cpu,shared.kd_cpu
            kp_emc,ki_emc,kd_emc = shared.kp_emc,shared.ki_emc,shared.kd_emc

            enable_gpu = shared.enable_gpu
            enable_cpu = shared.enable_cpu
            enable_emc = shared.enable_emc

            cascade = shared.cascade_enabled
            ctype = shared.cascade_type
            f1 = float(shared.factor1)
            f2 = float(shared.factor2)

            filt = shared.filter_enabled
            alpha = float(shared.alpha)

            # latency PID params
            lat_pid = shared.enable_latency_pid
            lat_target = float(shared.lat_target_ms)
            kp_lat,ki_lat,kd_lat = shared.kp_lat,shared.ki_lat,shared.kd_lat

            # race-to-idle
            rti = shared.rti_enabled
            rti_margin = float(shared.rti_latency_margin)
            rti_hold = float(shared.rti_hold_s)
            rti_active = shared._rti_active
            rti_last = shared._rti_last_switch

            # current MVs
            u_gpu = shared.u_gpu
            u_cpu = shared.u_cpu
            u_emc = shared.u_emc

            cpu_mode = shared.cpu_control_mode   # "PID" | "RTI"
            baseline = shared.baseline_mode

        # ---- latency stats (p50/p90 + jitter) ----
        lat_p50 = lat_p90 = None
        lat_jitter = lat_cv = lat_max = lat_min = None
        with lat_lock:
            if len(latency_deque) >= 5:
                arr = np.array(latency_deque, dtype=np.float32)
                lat_p50 = float(np.percentile(arr, 50))
                lat_p90 = float(np.percentile(arr, 90))
                lat_max = float(np.max(arr))
                lat_min = float(np.min(arr))
                win = arr[-JITTER_WINDOW:] if len(arr) >= JITTER_WINDOW else arr
                if len(win) >= 3:
                    lat_jitter = float(np.std(win))
                    mean_win = float(np.mean(win))
                    lat_cv = (lat_jitter / mean_win * 100.0) if mean_win > 0 else 0.0

        with shared.lock:
            shared.lat_p50       = lat_p50
            shared.lat_p90       = lat_p90
            shared.latency_ms    = lat_p90 if lat_p90 is not None else None
            shared.lat_jitter_ms = lat_jitter
            shared.lat_cv_pct    = lat_cv
            shared.lat_max_ms    = lat_max
            shared.lat_min_ms    = lat_min

        # ---- latency PID: produce boost (en “W-equivalente”) ----
        lat_adjustment = 0.0
        sp_gpu_eff = sp_gpu_manual
        if lat_pid and (lat_p90 is not None):
            e_lat = lat_p90 - lat_target  # >0 => demasiado lento => subir
            # aplicar deadband (banda muerta) para evitar oscilaciones pequeñas
            if abs(e_lat) > shared.deadband_lat:  # Si error es significativo (positivo o negativo)
                # incremental-ish (con integral suave)
                lat_integral += e_lat * Ts
                d_lat = (e_lat - le1) / max(Ts, 1e-6)
                lat_adjustment = kp_lat * e_lat + ki_lat * lat_integral + kd_lat * d_lat
                
                # Clamp: permitir boost (0 a +50) y reducción suave (-10 a 0)
                if e_lat > 0:
                    # Latencia demasiado alta: boost para acelerar (aumentar frecuencia GPU)
                    lat_adjustment = float(np.clip(lat_adjustment, 0.0, 300e6))  # +300 MHz max
                else:
                    # Latencia muy baja: permitir reducción para ahorrar energía
                    lat_adjustment = float(np.clip(lat_adjustment, -300e6, 0.0))  # -300 MHz max
                
                le2, le1 = le1, e_lat
            else:
                # dentro de deadband: reset integral y errores
                lat_integral = 0.0
                le2, le1 = 0.0, 0.0

        with shared.lock:
            shared.sp_gpu_eff = sp_gpu_eff

        # ---- cascade compute (sobre SPs) ----
        sp_gpu = sp_gpu_eff
        sp_cpu_raw = sp_cpu_manual
        sp_emc_raw = sp_emc_manual

        if cascade:
            if ctype == "GPU→EMC→CPU":
                sp_emc_raw = sp_gpu * f1
                sp_cpu_raw = sp_emc_raw * f2
            elif ctype == "GPU→CPU→EMC":
                sp_cpu_raw = sp_gpu * f1
                sp_emc_raw = sp_cpu_raw * f2
            elif ctype == "EMC→GPU→CPU":
                sp_emc_raw = sp_emc_manual
                sp_gpu = sp_emc_raw * f1
                sp_cpu_raw = sp_gpu * f2
            elif ctype == "CPU→EMC→GPU":
                sp_cpu_raw = sp_cpu_manual
                sp_emc_raw = sp_cpu_raw * f2
                sp_gpu = sp_emc_raw * f1

        # ---- filter slaves (CPU/EMC) ----
        if filt:
            with shared.lock:
                if shared._sp_cpu_prev is None:
                    shared._sp_cpu_prev = sp_cpu_raw
                if shared._sp_emc_prev is None:
                    shared._sp_emc_prev = sp_emc_raw

                sp_cpu = alpha*sp_cpu_raw + (1.0-alpha)*shared._sp_cpu_prev
                sp_emc = alpha*sp_emc_raw + (1.0-alpha)*shared._sp_emc_prev

                shared._sp_cpu_prev = sp_cpu
                shared._sp_emc_prev = sp_emc
        else:
            sp_cpu, sp_emc = sp_cpu_raw, sp_emc_raw
            with shared.lock:
                shared._sp_cpu_prev = None
                shared._sp_emc_prev = None

        # ---- race-to-idle gating (hysteresis) ----
        # DISABLED: RTI I/O was causing blocking in control loop
        now = time.time()
        # if rti and (lat_p90 is not None):
        #     can_idle = (lat_p90 < rti_margin * lat_target)
        #     if (not rti_active) and can_idle and ((now - rti_last) > rti_hold):
        #         write_int(os.path.join(GPU_DEVFREQ, "min_freq"), GPU_MIN_ALLOWED)
        #         write_int(os.path.join(GPU_DEVFREQ, "max_freq"), GPU_MIN_ALLOWED)
        #         write_int(os.path.join(CPU_DEVFREQ, "scaling_min_freq"), CPU_MIN_ALLOWED_KHZ)
        #         write_int(os.path.join(CPU_DEVFREQ, "scaling_max_freq"), CPU_MIN_ALLOWED_KHZ)
        #         write_int(EMC_RATE, EMC_MIN_ALLOWED)
        #         with shared.lock:
        #             shared._rti_active = True
        #             shared._rti_last_switch = now
        #         continue
        #
        #     if rti_active and (not can_idle) and ((now - rti_last) > rti_hold):
        #         set_default_clocks()
        #         with shared.lock:
        #             shared._rti_active = False
        #             shared._rti_last_switch = now

        # ---- power PIDs -> DVFS ----
        band_gpu = (GPU_MIN_ALLOWED, GPU_MAX_ALLOWED)
        band_cpu = (CPU_MIN_ALLOWED_KHZ*1000, CPU_MAX_ALLOWED_KHZ*1000)
        band_emc = (EMC_MIN_ALLOWED, EMC_MIN_ALLOWED)

        # Baseline mode: no PID, mantiene clocks a máximo (equivale a governor default sin ajuste)
        if baseline:
            set_max_clocks()
            with shared.lock:
                shared.t_pid_compute_us = 0.0
                shared.t_sysfs_write_us = 0.0
            # log y continuar sin PID
            tr = time.time() - t0
            with shared.lock:
                hist_t.append(tr)
                hist_pv_gpu.append(shared.pv_gpu)
                hist_pv_cpu.append(shared.pv_cpu)
                hist_pv_emc.append(shared.pv_emc)
                hist_sp_gpu.append(sp_gpu_manual)
                hist_sp_gpu_eff.append(sp_gpu_eff)
                hist_sp_cpu.append(sp_cpu)
                hist_sp_emc.append(sp_emc)
                hist_u_gpu.append(GPU_MAX_ALLOWED / 1e6)
                hist_u_cpu.append(CPU_MAX_ALLOWED_KHZ * 1000 / 1e6)
                hist_u_emc.append(EMC_MAX_ALLOWED / 1e6)
                hist_cur_u_gpu.append(shared.cur_gpu_hz / 1e6)
                hist_cur_u_cpu.append(shared.cur_cpu_hz / 1e6)
                hist_cur_u_emc.append(shared.cur_emc_hz / 1e6)
            continue

        _t_pid_start = time.perf_counter()

        if enable_gpu:
            e = sp_gpu - pv_gpu
            # aplicar deadband (banda muerta) para evitar oscilaciones pequeñas
            if abs(e) > shared.deadband_gpu:
                du = (kp_gpu*(e - e1g) + ki_gpu*Ts*e + (kd_gpu/max(Ts,1e-6))*(e - 2*e1g + e2g))
                u_gpu = float(np.clip(u_gpu + du*GAIN_GPU, GPU_MIN_ALLOWED, GPU_MAX_ALLOWED))
                e2g, e1g = e1g, e
                # debug print removed
            else:
                # Reset error history when inside deadband to avoid stale values
                e2g, e1g = 0.0, 0.0
            
            # Apply latency PID adjustment directly to u_gpu (if enabled)
            if lat_pid and lat_adjustment != 0.0:
                u_gpu = float(np.clip(u_gpu + lat_adjustment, GPU_MIN_ALLOWED, GPU_MAX_ALLOWED))
            
            ok_gpu, mn, mx = set_gpu_band(u_gpu, e)
            band_gpu = (mn, mx)
            if not ok_gpu:
                print(f"❌ GPU band write failed (target {int(u_gpu)} Hz). Comprueba permisos/gobernador.")
                sys.stdout.flush()

        if enable_cpu:
            if cpu_mode == "RTI":
                # Race-to-idle: fija CPU a máxima frecuencia para completar la tarea
                # rápidamente y reducir energía total (más eficiente que PID a baja carga).
                # Activo cuando utilización CPU < ~30% (Fig. 2 del paper).
                u_cpu = float(CPU_MAX_ALLOWED_KHZ * 1000)
                e1c = e2c = 0.0   # reset error history
                e = 0.0
                ok_cpu, mn, mx = set_cpu_band(u_cpu, 1)  # error>0 => raise min
                band_cpu = (mn, mx)
            else:
                # PID mode: reduce CPU freq para ahorrar energía.
                # Nota: puede causar oscilaciones y aumento de latencia si
                # la carga CPU es variable (ver Fig. 2). Usar solo con carga estable.
                e = sp_cpu - pv_cpu
                if abs(e) > shared.deadband_cpu:
                    du = (kp_cpu*(e - e1c) + ki_cpu*Ts*e + (kd_cpu/max(Ts,1e-6))*(e - 2*e1c + e2c))
                    # Anti-windup: saturación dura [CPU_MIN, CPU_MAX] (ANTIWINDUP_ENABLED)
                    u_cpu = float(np.clip(u_cpu + du*GAIN_CPU, CPU_MIN_ALLOWED_KHZ*1000, CPU_MAX_ALLOWED_KHZ*1000))
                    e2c, e1c = e1c, e
                else:
                    e2c, e1c = 0.0, 0.0
                ok_cpu, mn, mx = set_cpu_band(u_cpu, e)
                band_cpu = (mn, mx)
            if not ok_cpu:
                print(f"❌ CPU band write failed (target {int(u_cpu)} Hz). Comprueba permisos/gobernador/scaling_* archivos.")
                sys.stdout.flush()

        if enable_emc:
            e = sp_emc - pv_emc
            # aplicar deadband (banda muerta) para evitar oscilaciones pequeñas
            if abs(e) > shared.deadband_emc:
                du = (kp_emc*(e - e1e) + ki_emc*Ts*e + (kd_emc/max(Ts,1e-6))*(e - 2*e1e + e2e))
                u_emc = float(np.clip(u_emc + du*GAIN_EMC, EMC_MIN_ALLOWED, EMC_MAX_ALLOWED))
                e2e, e1e = e1e, e
                # debug print removed
            else:
                # Reset error history when inside deadband to avoid stale values
                e2e, e1e = 0.0, 0.0
            ok_emc, mn, mx = set_emc_rate_band(u_emc, e)
            band_emc = (mn, mx)
            if not ok_emc:
                print(f"❌ EMC rate write failed (target {int(u_emc)} Hz). Comprueba permisos o existencia de {EMC_BPMP_DIR}.")
                sys.stdout.flush()

        _t_pid_end = time.perf_counter()
        _t_pid_us = (_t_pid_end - _t_pid_start) * 1e6  # microseconds

        # store state (MVs y bandas)
        with shared.lock:
            shared.u_gpu, shared.u_cpu, shared.u_emc = u_gpu, u_cpu, u_emc
            shared.band_gpu, shared.band_cpu, shared.band_emc = band_gpu, band_cpu, band_emc
            # store last-write statuses for diagnostics
            try:
                shared.last_write_gpu_ok = bool(ok_gpu)
            except Exception:
                shared.last_write_gpu_ok = True
            try:
                shared.last_write_cpu_ok = bool(ok_cpu)
            except Exception:
                shared.last_write_cpu_ok = True
            try:
                shared.last_write_emc_ok = bool(ok_emc)
            except Exception:
                shared.last_write_emc_ok = True

        # Leer frecuencias actuales desde sysfs (incluido en overhead de sysfs)
        _t_sysfs_start = time.perf_counter()
        cur_gpu = read_current_gpu_freq_hz()
        cur_cpu = read_current_cpu_freq_hz()
        cur_emc = read_current_emc_freq_hz()
        _t_sysfs_us = (time.perf_counter() - _t_sysfs_start) * 1e6

        with shared.lock:
            shared.cur_gpu_hz = cur_gpu
            shared.cur_cpu_hz = cur_cpu
            shared.cur_emc_hz = cur_emc
            shared.t_pid_compute_us = _t_pid_us
            shared.t_sysfs_write_us = _t_sysfs_us

        # history for plots
        tr = time.time() - t0
        with shared.lock:
            hist_t.append(tr)
            hist_pv_gpu.append(shared.pv_gpu)
            hist_pv_cpu.append(shared.pv_cpu)
            hist_pv_emc.append(shared.pv_emc)
            hist_sp_gpu.append(sp_gpu_manual)
            hist_sp_gpu_eff.append(sp_gpu_eff)
            hist_sp_cpu.append(sp_cpu)
            hist_sp_emc.append(sp_emc)
            # Historiales de MVs (actuadores, escalados correctamente)
            # GPU en Hz -> MHz
            # CPU en Hz (internally stored) but cap at kHz scale -> MHz  
            # EMC en Hz -> MHz
            hist_u_gpu.append(shared.u_gpu / 1e6)  # u_gpu está en Hz, convertir a MHz
            hist_u_cpu.append(shared.u_cpu / 1e6)  # u_cpu está en Hz (CPU_*_KHZ*1000), convertir a MHz
            hist_u_emc.append(shared.u_emc / 1e6)  # u_emc está en Hz, convertir a MHz

            # Historiales de frecuencias actuales (convertir a MHz)
            hist_cur_u_gpu.append(shared.cur_gpu_hz / 1e6)
            hist_cur_u_cpu.append(shared.cur_cpu_hz / 1e6)
            hist_cur_u_emc.append(shared.cur_emc_hz / 1e6)

            # buffer log (flush every CSV_BUFFER_SIZE rows to reduce I/O)
            csv_buffer.append([
                tr,
                shared.lat_last if shared.lat_last is not None else -1.0,
                lat_p50 if lat_p50 is not None else -1.0,
                lat_p90 if lat_p90 is not None else -1.0,
                shared.pv_total, shared.pv_gpu, shared.pv_cpu, shared.pv_emc,
                sp_gpu_manual, sp_gpu_eff, sp_cpu, sp_emc,
                int(shared.u_gpu), int(shared.u_cpu), int(shared.u_emc),
                int(shared.cur_gpu_hz), int(shared.cur_cpu_hz), int(shared.cur_emc_hz),
                int(shared.band_gpu[0]), int(shared.band_gpu[1]),
                int(shared.band_cpu[0]), int(shared.band_cpu[1]),
                int(shared.band_emc[0]),
                int(cascade), ctype, int(filt), int(shared.rti_enabled), int(lat_pid),
                shared.cpu_control_mode, int(shared.baseline_mode),
                int(shared.last_write_gpu_ok), int(shared.last_write_cpu_ok), int(shared.last_write_emc_ok),
                # governor strings (try read; may be 'unknown')
                (lambda: (open(os.path.join(CPU_DEVFREQ, "scaling_governor")).read().strip() if os.path.exists(os.path.join(CPU_DEVFREQ, "scaling_governor")) else "unknown"))(),
                (lambda: (open(os.path.join(GPU_DEVFREQ, "governor")).read().strip() if os.path.exists(os.path.join(GPU_DEVFREQ, "governor")) else "unknown"))(),
                round(shared.t_pid_compute_us, 2), round(shared.t_sysfs_write_us, 2),
                round(shared.lat_jitter_ms, 3) if shared.lat_jitter_ms is not None else -1,
                round(shared.lat_cv_pct,    2) if shared.lat_cv_pct    is not None else -1,
                round(shared.lat_max_ms,    3) if shared.lat_max_ms    is not None else -1,
                round(shared.lat_min_ms,    3) if shared.lat_min_ms    is not None else -1,
                shared.energy_j, shared.co2_mg
            ])
            
            if csv_ok and len(csv_buffer) >= CSV_BUFFER_SIZE:
                try:
                    for row in csv_buffer:
                        wr.writerow(row)
                    f.flush()
                    csv_buffer = []
                except Exception as e:
                    print(f"❌ Error escribiendo CSV: {e}")

    # flush remaining buffer
    if csv_ok and csv_buffer:
        try:
            for row in csv_buffer:
                wr.writerow(row)
            f.flush()
        except Exception as e:
            print(f"❌ Error flushing CSV: {e}")
    
    if csv_ok and f:
        f.close()
        print("✅ Log file cerrado")


# ===================== GUI APP =====================
class JetsonPIDApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Jetson PID-DFS + Latency PID (Full)")

        # ---- Controls vars ----
        self.v_enable_gpu = tk.BooleanVar(value=True)
        self.v_enable_cpu = tk.BooleanVar(value=True)
        self.v_enable_emc = tk.BooleanVar(value=True)
        self.v_enable_lat = tk.BooleanVar(value=False)

        # DVFS pin mode toggle
        self.v_pin_mode = tk.BooleanVar(value=True)

        self.v_cascade = tk.BooleanVar(value=False)
        self.v_cascade_type = tk.StringVar(value="GPU→EMC→CPU")

        self.v_filter = tk.BooleanVar(value=False)
        self.v_rti = tk.BooleanVar(value=False)

        # parámetros de rendimiento ajustables en tiempo de ejecución
        self.gui_dt_ms = GUI_DT_MS
        self.max_plot_points = MAX_PLOT_POINTS

        self._build_ui()

        # contador para reducir llamadas costosas a autoscale
        self._autoscale_counter = 0
        self._autoscale_interval = 3
        self.root.after(int(self.gui_dt_ms), self.refresh_gui)

    def _build_ui(self):
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        top = ttk.Frame(main)
        top.pack(fill="x", pady=5)

        self.btn_start = ttk.Button(top, text="Start", command=self.on_start)
        self.btn_stop  = ttk.Button(top, text="Stop", command=self.on_stop, state="disabled")
        self.btn_start.pack(side="left", padx=5)
        self.btn_stop.pack(side="left", padx=5)

        ttk.Button(top, text="Init MAX clocks", command=set_max_clocks).pack(side="left", padx=10)
        ttk.Button(top, text="Restore bands", command=set_default_clocks).pack(side="left", padx=5)

        # ---- PID frame ----
        pid = ttk.LabelFrame(main, text="PIDs (Power + Latency) + Cascade")
        pid.pack(fill="x", pady=5)

        # Power PID rows
        def add_pid_row(row, name, sp, kp, ki, kd):
            ttk.Label(pid, text=name).grid(row=row, column=0, sticky="w")
            e_sp = ttk.Entry(pid, width=6); e_sp.insert(0, str(sp)); e_sp.grid(row=row, column=1)
            ttk.Label(pid, text="Kp").grid(row=row, column=2, sticky="e")
            e_kp = ttk.Entry(pid, width=6); e_kp.insert(0, str(kp)); e_kp.grid(row=row, column=3)
            ttk.Label(pid, text="Ki").grid(row=row, column=4, sticky="e")
            e_ki = ttk.Entry(pid, width=6); e_ki.insert(0, str(ki)); e_ki.grid(row=row, column=5)
            ttk.Label(pid, text="Kd").grid(row=row, column=6, sticky="e")
            e_kd = ttk.Entry(pid, width=6); e_kd.insert(0, str(kd)); e_kd.grid(row=row, column=7)
            return e_sp, e_kp, e_ki, e_kd

        ttk.Label(pid, text="SP(W)").grid(row=0, column=1)
        self.e_sp_gpu, self.e_kp_gpu, self.e_ki_gpu, self.e_kd_gpu = add_pid_row(1,"GPU",2.0,1.2,0.10,0.05)
        self.e_sp_cpu, self.e_kp_cpu, self.e_ki_cpu, self.e_kd_cpu = add_pid_row(2,"CPU",2.0,0.6,0.20,0.0)
        self.e_sp_emc, self.e_kp_emc, self.e_ki_emc, self.e_kd_emc = add_pid_row(3,"EMC",2.0,0.3,0.05,0.02)

        # Enable checkbuttons for each PID
        ttk.Checkbutton(pid, text="Enable GPU PID", variable=self.v_enable_gpu, command=self._sync_flags)\
            .grid(row=1, column=8, padx=8, sticky="w")
        ttk.Checkbutton(pid, text="Enable CPU PID", variable=self.v_enable_cpu, command=self._sync_flags)\
            .grid(row=2, column=8, padx=8, sticky="w")
        ttk.Checkbutton(pid, text="Enable EMC PID", variable=self.v_enable_emc, command=self._sync_flags)\
            .grid(row=3, column=8, padx=8, sticky="w")

        # Latency PID controls
        ttk.Label(pid, text="Latency target (ms)").grid(row=4, column=0, sticky="w")
        self.e_lat_target = ttk.Entry(pid, width=8); self.e_lat_target.insert(0, "50.0"); self.e_lat_target.grid(row=4, column=1)

        ttk.Label(pid, text="Kp_lat").grid(row=4, column=2, sticky="e")
        self.e_kp_lat = ttk.Entry(pid, width=6); self.e_kp_lat.insert(0, "0.1"); self.e_kp_lat.grid(row=4, column=3)
        ttk.Label(pid, text="Ki_lat").grid(row=4, column=4, sticky="e")
        self.e_ki_lat = ttk.Entry(pid, width=6); self.e_ki_lat.insert(0, "0.01"); self.e_ki_lat.grid(row=4, column=5)
        ttk.Label(pid, text="Kd_lat").grid(row=4, column=6, sticky="e")
        self.e_kd_lat = ttk.Entry(pid, width=6); self.e_kd_lat.insert(0, "0.0"); self.e_kd_lat.grid(row=4, column=7)

        ttk.Checkbutton(pid, text="Enable Latency PID", variable=self.v_enable_lat, command=self._sync_flags)\
            .grid(row=4, column=8, padx=8, sticky="w")

        # Cascade controls
        ttk.Separator(pid, orient="horizontal").grid(row=5, column=0, columnspan=9, sticky="ew", pady=6)

        ttk.Checkbutton(pid, text="Enable Cascade", variable=self.v_cascade, command=self._sync_flags)\
            .grid(row=6, column=0, sticky="w")

        ttk.Label(pid, text="Cascade type").grid(row=6, column=1, sticky="e")
        self.cb_cascade = ttk.Combobox(
            pid, textvariable=self.v_cascade_type,
            values=["GPU→EMC→CPU","GPU→CPU→EMC","EMC→GPU→CPU","CPU→EMC→GPU"],
            width=15, state="readonly"
        )
        self.cb_cascade.grid(row=6, column=2, columnspan=2, sticky="w")

        ttk.Label(pid, text="Factor 1").grid(row=6, column=4, sticky="e")
        self.e_f1 = ttk.Entry(pid, width=6); self.e_f1.insert(0, "0.8"); self.e_f1.grid(row=6, column=5)
        ttk.Label(pid, text="Factor 2").grid(row=6, column=6, sticky="e")
        self.e_f2 = ttk.Entry(pid, width=6); self.e_f2.insert(0, "0.6"); self.e_f2.grid(row=6, column=7)

        # Filter + alpha
        ttk.Checkbutton(pid, text="Filter slaves", variable=self.v_filter, command=self._sync_flags)\
            .grid(row=7, column=0, sticky="w")
        ttk.Label(pid, text="alpha").grid(row=7, column=1, sticky="e")
        self.e_alpha = ttk.Entry(pid, width=6); self.e_alpha.insert(0, "0.2"); self.e_alpha.grid(row=7, column=2, sticky="w")

        # Race-to-idle (legacy toggle)
        ttk.Checkbutton(pid, text="Race-to-idle", variable=self.v_rti, command=self._sync_flags)\
            .grid(row=7, column=4, sticky="w")

        # CPU control mode: PID vs RTI (explicit, para paper)
        ttk.Separator(pid, orient="horizontal").grid(row=8, column=0, columnspan=9, sticky="ew", pady=4)
        ttk.Label(pid, text="CPU mode:").grid(row=9, column=0, sticky="w")
        self.v_cpu_mode = tk.StringVar(value=CPU_CONTROL_MODE)
        ttk.Radiobutton(pid, text="PID (reduce freq)", variable=self.v_cpu_mode,
                        value="PID", command=self._sync_flags).grid(row=9, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(pid, text="Race-to-Idle (max freq, recommended)", variable=self.v_cpu_mode,
                        value="RTI", command=self._sync_flags).grid(row=9, column=3, columnspan=3, sticky="w")

        # Baseline mode toggle (para experimentos de comparación)
        self.v_baseline = tk.BooleanVar(value=BASELINE_MODE)
        ttk.Checkbutton(pid, text="Baseline (no PID, max clocks)", variable=self.v_baseline,
                        command=self._sync_flags).grid(row=9, column=6, columnspan=3, sticky="w")

        # ---- Plots removed: simplified GUI (no heavy plotting) ----
        # To keep the UI minimal we no longer create matplotlib figures/canvas.
        # A simple placeholder frame is used instead.
        placeholder = ttk.Frame(main)
        ttk.Label(placeholder, text="Plots disabled — using prints and CSV for visualization").pack(padx=6, pady=6)
        placeholder.pack(fill="both", expand=True)

        # ---- Dashboard ----
        dash = ttk.LabelFrame(main, text="Realtime")
        dash.pack(fill="x", pady=6)

        self.lbl = ttk.Label(dash, text="---", justify="left")
        self.lbl.pack(side="left", padx=6)

        # Performance controls (ajustables en caliente)
        perf = ttk.Frame(dash)
        perf.pack(side="right", padx=6)

        ttk.Label(perf, text="GUI ms:").pack(side="left")
        self.spin_gui_dt = ttk.Spinbox(perf, from_=20, to=2000, increment=10, width=6)
        self.spin_gui_dt.set(str(self.gui_dt_ms))
        self.spin_gui_dt.pack(side="left", padx=(4,8))

        ttk.Label(perf, text="Max pts:").pack(side="left")
        self.spin_max_pts = ttk.Spinbox(perf, from_=100, to=5000, increment=100, width=6)
        self.spin_max_pts.set(str(self.max_plot_points))
        self.spin_max_pts.pack(side="left", padx=(4,8))

        ttk.Button(perf, text="Apply", command=self._apply_perf).pack(side="left")
        ttk.Button(perf, text="Restore", command=self._restore_perf).pack(side="left", padx=4)
        ttk.Checkbutton(perf, text="Pin DVFS (min=max)", variable=self.v_pin_mode, command=self._sync_flags).pack(side="left", padx=(8,0))

    def _f(self, entry, default):
        try:
            return float(entry.get())
        except Exception:
            entry.delete(0, tk.END)
            entry.insert(0, str(default))
            return float(default)

    def _sync_flags(self):
        with shared.lock:
            shared.enable_gpu = bool(self.v_enable_gpu.get())
            shared.enable_cpu = bool(self.v_enable_cpu.get())
            shared.enable_emc = bool(self.v_enable_emc.get())
            shared.enable_latency_pid = bool(self.v_enable_lat.get())

            shared.cascade_enabled = bool(self.v_cascade.get())
            shared.cascade_type = self.v_cascade_type.get()
            shared.filter_enabled = bool(self.v_filter.get())
            shared.rti_enabled = bool(self.v_rti.get())
            # DVFS pin mode
            try:
                shared.dvfs_pin_mode = bool(self.v_pin_mode.get())
            except Exception:
                shared.dvfs_pin_mode = True
            # CPU control mode
            try:
                shared.cpu_control_mode = self.v_cpu_mode.get()
            except Exception:
                shared.cpu_control_mode = CPU_CONTROL_MODE
            # Baseline mode
            try:
                shared.baseline_mode = bool(self.v_baseline.get())
            except Exception:
                shared.baseline_mode = BASELINE_MODE

    def _apply_perf(self):
        try:
            v = int(self.spin_gui_dt.get())
            self.gui_dt_ms = max(10, min(v, 5000))
        except Exception:
            pass
        try:
            p = int(self.spin_max_pts.get())
            self.max_plot_points = max(50, min(p, 10000))
        except Exception:
            pass

    def _restore_perf(self):
        self.gui_dt_ms = GUI_DT_MS
        self.max_plot_points = MAX_PLOT_POINTS
        self.spin_gui_dt.set(str(self.gui_dt_ms))
        self.spin_max_pts.set(str(self.max_plot_points))

    def _pull_entries(self):
        with shared.lock:
            shared.sp_gpu = self._f(self.e_sp_gpu, shared.sp_gpu)
            shared.kp_gpu = self._f(self.e_kp_gpu, shared.kp_gpu)
            shared.ki_gpu = self._f(self.e_ki_gpu, shared.ki_gpu)
            shared.kd_gpu = self._f(self.e_kd_gpu, shared.kd_gpu)

            shared.sp_cpu = self._f(self.e_sp_cpu, shared.sp_cpu)
            shared.kp_cpu = self._f(self.e_kp_cpu, shared.kp_cpu)
            shared.ki_cpu = self._f(self.e_ki_cpu, shared.ki_cpu)
            shared.kd_cpu = self._f(self.e_kd_cpu, shared.kd_cpu)

            shared.sp_emc = self._f(self.e_sp_emc, shared.sp_emc)
            shared.kp_emc = self._f(self.e_kp_emc, shared.kp_emc)
            shared.ki_emc = self._f(self.e_ki_emc, shared.ki_emc)
            shared.kd_emc = self._f(self.e_kd_emc, shared.kd_emc)

            shared.lat_target_ms = self._f(self.e_lat_target, shared.lat_target_ms)
            shared.kp_lat = self._f(self.e_kp_lat, shared.kp_lat)
            shared.ki_lat = self._f(self.e_ki_lat, shared.ki_lat)
            shared.kd_lat = self._f(self.e_kd_lat, shared.kd_lat)

            shared.factor1 = self._f(self.e_f1, shared.factor1)
            shared.factor2 = self._f(self.e_f2, shared.factor2)
            shared.alpha = self._f(self.e_alpha, shared.alpha)

            # type from combobox
            shared.cascade_type = self.v_cascade_type.get()

    def on_start(self):
        with shared.lock:
            if shared.running:
                return
            shared.running = True
            # reset energy & histories (opcional)
            shared.energy_j = 0.0
            shared.co2_mg = 0.0
            shared._sp_cpu_prev = None
            shared._sp_emc_prev = None
            shared._rti_active = False
            shared._rti_last_switch = time.time()

        # siempre arrancar a max clocks
        set_max_clocks()

        self._sync_flags()
        self._pull_entries()
        
        print(f"\n✅ INICIANDO CONTROL PID")
        print(f"   GPU: SP={shared.sp_gpu}W, Kp={shared.kp_gpu}, Ki={shared.ki_gpu}, Kd={shared.kd_gpu}")
        print(f"   CPU: SP={shared.sp_cpu}W, Kp={shared.kp_cpu}, Ki={shared.ki_cpu}, Kd={shared.kd_cpu}")
        print(f"   EMC: SP={shared.sp_emc}W, Kp={shared.kp_emc}, Ki={shared.ki_emc}, Kd={shared.kd_emc}")
        print(f"   Cascade: {shared.cascade_enabled} ({shared.cascade_type})")
        print(f"   Filter: {shared.filter_enabled}, RTI: {shared.rti_enabled}, LatPID: {shared.enable_latency_pid}\n")

        # launch threads
        threading.Thread(target=tegrastats_thread_fn, daemon=True).start()
        threading.Thread(target=mqtt_thread_fn, daemon=True).start()
        threading.Thread(target=inference_thread_fn, daemon=True).start()
        threading.Thread(target=control_thread_fn, daemon=True).start()

        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")

    def on_stop(self):
        with shared.lock:
            shared.running = False

        # restore
        set_default_clocks()

        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def refresh_gui(self):
        # pull entries continuously (para ajustar en caliente)
        if shared.running:
            self._pull_entries()
            self._sync_flags()

        # OPTIMIZACIÓN: Copiar datos rápidamente y liberar lock INMEDIATAMENTE
        with shared.lock:
            t = list(hist_t)
            pvg = list(hist_pv_gpu)
            pvc = list(hist_pv_cpu)
            pve = list(hist_pv_emc)
            spg = list(hist_sp_gpu)
            spg2= list(hist_sp_gpu_eff)
            spc = list(hist_sp_cpu)
            spe = list(hist_sp_emc)
            uvg = list(hist_u_gpu)
            uvc = list(hist_u_cpu)
            uve = list(hist_u_emc)
            # Frecuencias actuales
            uvg_cur = list(hist_cur_u_gpu)
            uvc_cur = list(hist_cur_u_cpu)
            uve_cur = list(hist_cur_u_emc)

            st = {
                "pv_gpu": shared.pv_gpu, "pv_cpu": shared.pv_cpu, "pv_emc": shared.pv_emc,
                "u_gpu": shared.u_gpu, "u_cpu": shared.u_cpu, "u_emc": shared.u_emc,
                "cur_gpu_hz": shared.cur_gpu_hz, "cur_cpu_hz": shared.cur_cpu_hz, "cur_emc_hz": shared.cur_emc_hz,
                "band_gpu": shared.band_gpu, "band_cpu": shared.band_cpu, "band_emc": shared.band_emc,
                "lat_last": shared.lat_last, "lat_p50": shared.lat_p50, "lat_p90": shared.lat_p90,
                "lat_jitter": shared.lat_jitter_ms, "lat_cv": shared.lat_cv_pct,
                "lat_max": shared.lat_max_ms, "lat_min": shared.lat_min_ms,
                "energy": shared.energy_j, "co2": shared.co2_mg,
                "cascade": shared.cascade_enabled, "ctype": shared.cascade_type,
                "filt": shared.filter_enabled, "rti": shared.rti_enabled, "latpid": shared.enable_latency_pid,
                "spg_eff": shared.sp_gpu_eff
            }
        # Lock liberado aquí - plotting sin lock

        # No plotting: simply print state to stdout for quick visibility
        # and keep the dashboard label updated.
        try:
            ts = time.time()
            lat_last_str = f"{st.get('lat_last', -1.0):.2f}" if st.get('lat_last') is not None else "--"
            print(f"[{ts:.1f}] PV: GPU={st['pv_gpu']:.2f}W CPU={st['pv_cpu']:.2f}W EMC={st['pv_emc']:.2f}W | "
                  f"MV: GPU={st['u_gpu']:.0f}Hz CPU={st['u_cpu']:.0f}Hz EMC={st['u_emc']:.0f}Hz | "
                  f"Lat last/p50/p90={lat_last_str}/{st['lat_p50']}/{st['lat_p90']}")
            sys.stdout.flush()
        except Exception:
            pass

        lat50 = st["lat_p50"] if st["lat_p50"] is not None else -1.0
        lat90 = st["lat_p90"] if st["lat_p90"] is not None else -1.0

        # keep minimal dashboard label text
        try:
            lat_last_str   = f"{st['lat_last']:.2f}"   if st['lat_last']   is not None else "--"
            lat_jitter_str = f"{st['lat_jitter']:.2f}" if st['lat_jitter'] is not None else "--"
            lat_cv_str     = f"{st['lat_cv']:.1f}"     if st['lat_cv']     is not None else "--"
            lat_max_str    = f"{st['lat_max']:.2f}"    if st['lat_max']    is not None else "--"
            lat_min_str    = f"{st['lat_min']:.2f}"    if st['lat_min']    is not None else "--"
            cur_gpu_mhz = st['cur_gpu_hz'] / 1e6
            cur_cpu_mhz = st['cur_cpu_hz'] / 1e6
            cur_emc_mhz = st['cur_emc_hz'] / 1e6
            self.lbl.config(text=(
                f"GPU={st['pv_gpu']:.2f}W ({cur_gpu_mhz:.0f}MHz) | "
                f"CPU={st['pv_cpu']:.2f}W ({cur_cpu_mhz:.0f}MHz) | "
                f"EMC={st['pv_emc']:.2f}W ({cur_emc_mhz:.0f}MHz)\n"
                f"Lat last={lat_last_str}ms  p50={st['lat_p50']}  p90={st['lat_p90']}\n"
                f"Jitter(std)={lat_jitter_str}ms  CV={lat_cv_str}%  "
                f"[min={lat_min_str} max={lat_max_str}]ms"
            ))
        except Exception:
            pass

        # programar siguiente refresco usando valor dinámico
        self.root.after(int(self.gui_dt_ms), self.refresh_gui)


# ===================== MAIN =====================
if __name__ == "__main__":
    autodetect_limits()
    check_and_set_dvfs_governors()

    if os.geteuid() == 0:
        print("⚠️ Estás como root. Mejor SIN sudo y dar permisos a /sys (min/max/rate).")
    else:
        print("💡 Ejecutando sin sudo. Asegúrate que los permisos /sys estén configurados.")
        print("   O ejecuta: sudo python3 jetson_pid_dfs.py")
        print("   O configure permisos con: bash setup_dvfs.sh")
    
    # init max clocks always (antes incluso de start)
    set_max_clocks()

    root = tk.Tk()
    app = JetsonPIDApp(root)
    root.mainloop()

    # stop if GUI closed
    with shared.lock:
        shared.running = False
    set_default_clocks()
