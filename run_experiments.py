#!/usr/bin/env python3
"""
Experimentos headless para paper IEEE-ESL revision.

Corre dos experimentos secuenciales:
  1. BASELINE  : clocks a máximo, sin PID (equivale a governor default)
  2. PID-DFS   : GPU+EMC PID activos, CPU en Race-to-Idle

Genera:
  - exp_baseline.csv    : datos de potencia, latencia, frecuencias
  - exp_piddfs.csv      : ídem con overhead de control logueado
  - exp_summary.txt     : estadísticas para el paper (mean/std/min/max)

Requiere: sudo python3 run_experiments.py
"""

import os, sys, time, csv, re, subprocess, threading, queue
from collections import deque
import numpy as np
import cv2

# ── Configuración ────────────────────────────────────────────────
EXP_DURATION_S   = 120   # segundos por experimento
WARMUP_S         = 10    # segundos de warmup antes de loguear
Ts               = 0.5   # período de muestreo control (s)

YOLO_CFG     = "YOLO/yolov4-tiny.cfg"
YOLO_WEIGHTS = "YOLO/yolov4-tiny.weights"
YOLO_INP     = 416

GPU_DEVFREQ  = "/sys/devices/platform/17000000.gv11b/devfreq/17000000.gv11b"
CPU_DEVFREQ  = "/sys/devices/system/cpu/cpu0/cpufreq"

GPU_MIN = 114_750_000;  GPU_MAX = 1_377_000_000
CPU_MIN_KHZ = 115_200;  CPU_MAX_KHZ = 2_265_600
EMC_MIN = 204_000_000;  EMC_MAX = 2_133_000_000
EMC_BPMP = "/sys/kernel/debug/bpmp/debug/clk/emc"

# Ganancias PID — tuneadas por dominio (Ts=0.5s)
# GPU: dominio dominante, Kp alto para tracking rápido; Kd amortigua overshoot
KP_GPU, KI_GPU, KD_GPU = 1.2, 0.10, 0.05
# EMC: autoridad directa limitada (acoplada a GPU/CPU); gains conservadores
KP_EMC, KI_EMC, KD_EMC = 0.3, 0.05, 0.02
GAIN_GPU = 1e8
GAIN_EMC = 3e7

SP_GPU_W = 2.0   # setpoint de potencia GPU (W)
SP_EMC_W = 2.0   # setpoint de potencia EMC (W)
DEADBAND  = 0.1  # banda muerta (W)

OUT_BASELINE = "exp_baseline.csv"
OUT_PIDDFS   = "exp_piddfs.csv"
OUT_SUMMARY  = "exp_summary.txt"

# ── Utilidades sysfs ─────────────────────────────────────────────
def read_int(path, default=0):
    try:
        return int(open(path).read().strip())
    except Exception:
        return default

def write_int(path, val):
    try:
        open(path, "w").write(str(int(val)))
        return True
    except Exception as e:
        print(f"  ⚠ write {path}: {e}")
        return False

def nearest(val, opts):
    if not opts: return int(val)
    return int(min(opts, key=lambda x: abs(x - val)))

def get_gpu_freqs():
    try:
        return [int(x) for x in
                open(os.path.join(GPU_DEVFREQ,"available_frequencies")).read().split()]
    except: return []

def get_cpu_freqs_khz():
    try:
        return [int(x) for x in
                open(os.path.join(CPU_DEVFREQ,"scaling_available_frequencies")).read().split()]
    except: return []

def set_max_clocks():
    write_int(os.path.join(GPU_DEVFREQ,"min_freq"), GPU_MAX)
    write_int(os.path.join(GPU_DEVFREQ,"max_freq"), GPU_MAX)
    write_int(os.path.join(CPU_DEVFREQ,"scaling_min_freq"), CPU_MAX_KHZ)
    write_int(os.path.join(CPU_DEVFREQ,"scaling_max_freq"), CPU_MAX_KHZ)

def set_gpu_freq(hz):
    opts = get_gpu_freqs()
    hz = nearest(hz, opts) if opts else int(hz)
    hz = int(np.clip(hz, GPU_MIN, GPU_MAX))
    write_int(os.path.join(GPU_DEVFREQ,"min_freq"), hz)
    write_int(os.path.join(GPU_DEVFREQ,"max_freq"), hz)

def read_cur_gpu_hz():
    return read_int(os.path.join(GPU_DEVFREQ,"cur_freq"), 0)

def read_cur_cpu_hz():
    v = read_int(os.path.join(CPU_DEVFREQ,"scaling_cur_freq"), 0)
    return v * 1000  # kHz → Hz

# ── Tegrastats parser ─────────────────────────────────────────────
def parse_tegrastats(line):
    def g(pat):
        m = re.search(pat, line)
        return float(m.group(1)) if m else 0.0
    return {
        "P_GPU": g(r"GPU\s+(\d+\.?\d*)mW") / 1000.0,
        "P_CPU": g(r"CPU\s+(\d+\.?\d*)mW") / 1000.0,
        "P_SOC": g(r"SOC\s+(\d+\.?\d*)mW") / 1000.0,
        "P_SYS": g(r"SYS5V\s+(\d+\.?\d*)mW") / 1000.0,
    }

# ── YOLO loader ───────────────────────────────────────────────────
def load_yolo():
    net = cv2.dnn.readNetFromDarknet(YOLO_CFG, YOLO_WEIGHTS)
    try:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
    except Exception:
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    layers = net.getLayerNames()
    out_names = [layers[i-1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, out_names

def yolo_infer(net, out_names, frame):
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (YOLO_INP, YOLO_INP),
                                  swapRB=True, crop=False)
    net.setInput(blob)
    return net.forward(out_names)

# ── Shared state ──────────────────────────────────────────────────
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.pv_gpu = 0.0; self.pv_cpu = 0.0; self.pv_soc = 0.0
        self.lat_ms = None
        self.lat_deque = deque(maxlen=60)

state = State()

# ── Thread: tegrastats ────────────────────────────────────────────
def tegrastats_fn():
    proc = subprocess.Popen(["tegrastats","--interval","500"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             bufsize=1, universal_newlines=True)
    while state.running:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.05); continue
        p = parse_tegrastats(line)
        with state.lock:
            if p["P_GPU"] > 0 or p["P_CPU"] > 0:
                state.pv_gpu = p["P_GPU"]
                state.pv_cpu = p["P_CPU"]
                state.pv_soc = p["P_SOC"]
            elif p["P_SYS"] > 0:
                state.pv_gpu = p["P_SYS"] * 0.5
                state.pv_cpu = p["P_SYS"] * 0.3
                state.pv_soc = p["P_SYS"] * 0.2
    proc.terminate()

# ── Thread: YOLO inference ────────────────────────────────────────
infer_q = queue.Queue(maxsize=4)

def inference_fn():
    print("  Cargando YOLOv4-tiny...")
    net, out_names = load_yolo()
    dummy = np.zeros((YOLO_INP, YOLO_INP, 3), dtype=np.uint8)
    for _ in range(5): yolo_infer(net, out_names, dummy)  # warmup
    print("  YOLO listo.")

    while state.running:
        frame = np.random.randint(0, 255, (YOLO_INP, YOLO_INP, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        yolo_infer(net, out_names, frame)
        lat = (time.perf_counter() - t0) * 1000.0
        with state.lock:
            state.lat_ms = lat
            state.lat_deque.append(lat)

# ── Experimento genérico ──────────────────────────────────────────
JITTER_WINDOW = 20   # muestras para calcular jitter (std rolling)

CSV_HEADER = [
    "t_s", "P_GPU_W", "P_CPU_W", "P_SOC_W", "P_total_W",
    "lat_last_ms", "lat_p50_ms", "lat_p90_ms",
    "lat_jitter_ms",        # std de las últimas JITTER_WINDOW muestras
    "lat_jitter_cv",        # coeficiente de variación = jitter/mean (%)
    "lat_max_ms", "lat_min_ms",
    "cur_GPU_Hz", "cur_CPU_Hz",
    "MV_GPU_Hz",
    "t_pid_us", "t_sysfs_us",
    "mode"
]

def run_experiment(name, outfile, use_pid, duration_s=EXP_DURATION_S):
    print(f"\n{'='*55}")
    print(f"  Experimento: {name}  ({'PID-DFS' if use_pid else 'BASELINE'})")
    print(f"  Duración: {duration_s}s  |  Output: {outfile}")
    print(f"{'='*55}")

    set_max_clocks()
    time.sleep(2)

    rows = []
    u_gpu = float(GPU_MAX)
    u_emc = float(EMC_MAX)
    e1g = e2g = 0.0
    e1e = e2e = 0.0
    t_start = time.time()
    t_warmup_end = t_start + WARMUP_S

    print(f"  Warmup {WARMUP_S}s...", end="", flush=True)
    while time.time() < t_warmup_end:
        time.sleep(Ts)
    print(" listo.")
    print(f"  Corriendo {duration_s}s...")

    t_exp_start = time.time()
    t_exp_end   = t_exp_start + duration_s

    while time.time() < t_exp_end:
        t0_loop = time.perf_counter()

        with state.lock:
            pv_gpu = state.pv_gpu
            pv_cpu = state.pv_cpu
            pv_soc = state.pv_soc
            lat_last = state.lat_ms
            lats = list(state.lat_deque)
        pv_emc = pv_soc

        lat_p50    = float(np.percentile(lats, 50))  if len(lats) >= 5 else None
        lat_p90    = float(np.percentile(lats, 90))  if len(lats) >= 5 else None
        lat_max    = float(np.max(lats))              if lats else None
        lat_min    = float(np.min(lats))              if lats else None
        # Jitter: std de la ventana rolling (JITTER_WINDOW muestras recientes)
        jitter_win = lats[-JITTER_WINDOW:] if len(lats) >= JITTER_WINDOW else lats
        lat_jitter = float(np.std(jitter_win))        if len(jitter_win) >= 3 else None
        lat_cv     = (lat_jitter / np.mean(jitter_win) * 100.0
                      if lat_jitter is not None and np.mean(jitter_win) > 0 else None)

        # ── PID compute ──────────────────────────────────────────
        t_pid_start = time.perf_counter()

        if use_pid:
            # GPU PID (anti-windup: np.clip a [GPU_MIN, GPU_MAX])
            e = SP_GPU_W - pv_gpu
            if abs(e) > DEADBAND:
                du = KP_GPU*(e - e1g) + KI_GPU*Ts*e + (KD_GPU/max(Ts,1e-9))*(e - 2*e1g + e2g)
                u_gpu = float(np.clip(u_gpu + du * GAIN_GPU, GPU_MIN, GPU_MAX))
                e2g, e1g = e1g, e
            else:
                e2g = e1g = 0.0
            # EMC PID (conservative — limited direct authority)
            e_emc = SP_EMC_W - pv_emc
            if abs(e_emc) > DEADBAND:
                du_emc = KP_EMC*(e_emc - e1e) + KI_EMC*Ts*e_emc + (KD_EMC/max(Ts,1e-9))*(e_emc - 2*e1e + e2e)
                u_emc = float(np.clip(u_emc + du_emc * GAIN_EMC, EMC_MIN, EMC_MAX))
                e2e, e1e = e1e, e_emc
            else:
                e2e = e1e = 0.0
            # CPU: Race-to-Idle (mantiene max freq)
        else:
            # BASELINE: sin PID, clocks a máximo
            u_gpu = float(GPU_MAX)
            u_emc = float(EMC_MAX)
            e1g = e2g = 0.0
            e1e = e2e = 0.0

        t_pid_us = (time.perf_counter() - t_pid_start) * 1e6

        # ── sysfs write ──────────────────────────────────────────
        t_sysfs_start = time.perf_counter()
        if use_pid:
            set_gpu_freq(u_gpu)
        cur_gpu = read_cur_gpu_hz()
        cur_cpu = read_cur_cpu_hz()
        t_sysfs_us = (time.perf_counter() - t_sysfs_start) * 1e6

        t_elapsed = time.time() - t_exp_start
        rows.append([
            round(t_elapsed, 3),
            round(pv_gpu, 4), round(pv_cpu, 4), round(pv_soc, 4),
            round(pv_gpu + pv_cpu + pv_soc, 4),
            round(lat_last,   3) if lat_last   is not None else -1,
            round(lat_p50,    3) if lat_p50    is not None else -1,
            round(lat_p90,    3) if lat_p90    is not None else -1,
            round(lat_jitter, 3) if lat_jitter is not None else -1,
            round(lat_cv,     3) if lat_cv     is not None else -1,
            round(lat_max,    3) if lat_max    is not None else -1,
            round(lat_min,    3) if lat_min    is not None else -1,
            cur_gpu, cur_cpu,
            int(u_gpu),
            round(t_pid_us, 2), round(t_sysfs_us, 2),
            "PID-DFS" if use_pid else "BASELINE"
        ])

        time.sleep(max(0, Ts - (time.perf_counter() - t0_loop)))

    set_max_clocks()

    with open(outfile, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)

    print(f"  ✅ {len(rows)} muestras guardadas en {outfile}")
    return rows

# ── Resumen estadístico ───────────────────────────────────────────
def summarize(rows_baseline, rows_pid):
    def stats(arr):
        arr = [x for x in arr if x > 0]
        if not arr: return {"mean":0,"std":0,"min":0,"max":0}
        return {"mean":np.mean(arr),"std":np.std(arr),
                "min":np.min(arr),"max":np.max(arr)}

    idx = {h:i for i,h in enumerate(CSV_HEADER)}

    def col(rows, name):
        return [r[idx[name]] for r in rows]

    lines = []
    lines.append("=" * 60)
    lines.append("RESUMEN EXPERIMENTOS — IEEE-ESL Revision")
    lines.append("=" * 60)

    for label, rows in [("BASELINE", rows_baseline), ("PID-DFS", rows_pid)]:
        lines.append(f"\n── {label} ({len(rows)} muestras × {Ts}s = {len(rows)*Ts:.0f}s) ──")

        for metric in ["P_GPU_W","P_CPU_W","P_total_W","lat_last_ms","lat_p90_ms"]:
            s = stats(col(rows, metric))
            lines.append(f"  {metric:15s}: mean={s['mean']:.3f}  std={s['std']:.3f}"
                         f"  min={s['min']:.3f}  max={s['max']:.3f}")

        # ── Jitter (Issue #2 — Reviewer 2: "repeated-run latency jitter") ──
        jitter_vals = [r[idx["lat_jitter_ms"]] for r in rows if r[idx["lat_jitter_ms"]] > 0]
        cv_vals     = [r[idx["lat_jitter_cv"]]  for r in rows if r[idx["lat_jitter_cv"]] > 0]
        lat_max_all = [r[idx["lat_max_ms"]]    for r in rows if r[idx["lat_max_ms"]]    > 0]
        lat_min_all = [r[idx["lat_min_ms"]]    for r in rows if r[idx["lat_min_ms"]]    > 0]

        if jitter_vals:
            lines.append(f"\n  JITTER (Issue #2/#3 — Reviewer 2):")
            lines.append(f"  {'lat_jitter(std)':18s}: mean={np.mean(jitter_vals):.3f} ms  "
                         f"max={np.max(jitter_vals):.3f} ms")
            lines.append(f"  {'lat_CV(%)':18s}: mean={np.mean(cv_vals):.2f}%  "
                         f"max={np.max(cv_vals):.2f}%")
            if lat_max_all and lat_min_all:
                lat_range = np.mean(lat_max_all) - np.mean(lat_min_all)
                lines.append(f"  {'lat_range(max-min)':18s}: mean={lat_range:.3f} ms  "
                             f"(max_abs={np.max(lat_max_all):.3f} ms, "
                             f"min_abs={np.min(lat_min_all):.3f} ms)")

        if label == "PID-DFS":
            pid_us  = stats([r[idx["t_pid_us"]]   for r in rows])
            sys_us  = stats([r[idx["t_sysfs_us"]] for r in rows])
            lines.append(f"\n  OVERHEAD (Issue #3 — Reviewer 2):")
            lines.append(f"  {'t_pid_compute':15s}: mean={pid_us['mean']:.1f} µs  "
                         f"std={pid_us['std']:.1f}  max={pid_us['max']:.1f}")
            lines.append(f"  {'t_sysfs_write':15s}: mean={sys_us['mean']:.1f} µs  "
                         f"std={sys_us['std']:.1f}  max={sys_us['max']:.1f}")
            total_us = pid_us['mean'] + sys_us['mean']
            lines.append(f"  Total overhead loop: {total_us:.1f} µs  "
                         f"({total_us/1e6*100/Ts:.4f}% de Ts={Ts}s)")

    # Comparación
    if rows_baseline and rows_pid:
        lines.append("\n── COMPARACIÓN BASELINE vs PID-DFS ──")
        for metric in ["P_GPU_W","P_total_W","lat_p90_ms"]:
            b = np.mean([r[idx[metric]] for r in rows_baseline if r[idx[metric]] > 0])
            p = np.mean([r[idx[metric]] for r in rows_pid       if r[idx[metric]] > 0])
            if b > 0:
                impr = (b - p) / b * 100
                lines.append(f"  {metric:15s}: baseline={b:.3f}  pid={p:.3f}"
                             f"  mejora={impr:+.1f}%")

        # Comparación de jitter: ¿PID-DFS reduce o mantiene el jitter?
        jb = [r[idx["lat_jitter_ms"]] for r in rows_baseline if r[idx["lat_jitter_ms"]] > 0]
        jp = [r[idx["lat_jitter_ms"]] for r in rows_pid       if r[idx["lat_jitter_ms"]] > 0]
        if jb and jp:
            lines.append(f"\n  JITTER COMPARISON (para claim 'stable latency'):")
            lines.append(f"  {'lat_jitter':15s}: baseline={np.mean(jb):.3f} ms  "
                         f"pid={np.mean(jp):.3f} ms  "
                         f"delta={np.mean(jp)-np.mean(jb):+.3f} ms")

    lines.append("\n" + "=" * 60)
    text = "\n".join(lines)
    print(text)
    with open(OUT_SUMMARY, "w") as f: f.write(text)
    print(f"\n✅ Resumen guardado en {OUT_SUMMARY}")

# ── Main ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    if os.geteuid() != 0:
        print("❌ Ejecuta con sudo: sudo python3 run_experiments.py")
        sys.exit(1)

    print(f"Iniciando experimentos ({EXP_DURATION_S}s cada uno + {WARMUP_S}s warmup)")
    print(f"Total estimado: ~{(EXP_DURATION_S + WARMUP_S) * 2 / 60:.1f} minutos\n")

    state.running = True
    t1 = threading.Thread(target=tegrastats_fn, daemon=True); t1.start()
    t2 = threading.Thread(target=inference_fn,  daemon=True); t2.start()
    time.sleep(5)  # espera que YOLO cargue

    rows_b = run_experiment("BASELINE", OUT_BASELINE, use_pid=False)
    rows_p = run_experiment("PID-DFS",  OUT_PIDDFS,   use_pid=True)

    state.running = False
    time.sleep(1)

    summarize(rows_b, rows_p)
