#!/usr/bin/env python3
"""
MQTT inference worker for PID-DFS edge pipeline.

Subscribes to MQTT_TOPIC_IN, accumulates SEQ_LEN sensor messages,
runs ONNX inference, and publishes the result to MQTT_TOPIC_OUT.

Can run standalone (python3 inference_worker.py) or be imported by
jetson_pid_dfs.py to feed latency measurements to the PID controller.

Usage:
    python3 inference_worker.py                    # uses config.py defaults
    MODEL_NAME=lstm python3 inference_worker.py    # override model via env var
    MQTT_BROKER=10.0.0.5 python3 inference_worker.py
"""

import os
import json
import time
import threading
import queue
from collections import deque

import numpy as np
import onnxruntime as ort
import paho.mqtt.client as mqtt

import config

# ── Runtime config (env vars override config.py) ──────────────────────────────
BROKER     = os.environ.get("MQTT_BROKER",   config.MQTT_BROKER)
PORT       = int(os.environ.get("MQTT_PORT", config.MQTT_PORT))
TOPIC_IN   = os.environ.get("MQTT_TOPIC_IN",  config.MQTT_TOPIC_IN)
TOPIC_OUT  = os.environ.get("MQTT_TOPIC_OUT", config.MQTT_TOPIC_OUT)
MODEL_NAME = os.environ.get("MODEL_NAME",     config.MODEL_NAME)
MODEL_PATH = config.MODEL_PATHS.get(MODEL_NAME, config.MODEL_PATHS["gru"])


# ── Scaler ────────────────────────────────────────────────────────────────────
def load_scaler(path):
    try:
        p = json.load(open(path))
        data_min   = np.array(p["data_min"],   dtype=np.float32)
        data_range = np.maximum(
            np.array(p["data_max"], dtype=np.float32) - data_min, 1e-8
        )
        return data_min, data_range
    except Exception as e:
        print(f"  ⚠ scaler not found ({e}), using identity")
        return (
            np.zeros(config.N_FEATURES, dtype=np.float32),
            np.ones( config.N_FEATURES, dtype=np.float32),
        )


def scale(X, data_min, data_range):
    return ((np.array(X, dtype=np.float32) - data_min) / data_range)


# ── ONNX session ──────────────────────────────────────────────────────────────
def load_model(path):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        sess = ort.InferenceSession(path, providers=providers)
        used = sess.get_providers()[0]
        print(f"  ✅ ONNX model loaded: {path}  [{used}]")
        return sess
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
        return None


def run_inference(sess, X_scaled, seq_len, n_features):
    """
    X_scaled: numpy array (seq_len, n_features) already normalised.
    Returns (prediction, latency_ms).
    """
    inp_name = sess.get_inputs()[0].name

    # Determine input shape from model metadata
    shape = sess.get_inputs()[0].shape   # e.g. [None, 10, 31] or [None, 31]
    if len(shape) == 3:
        X = X_scaled.reshape(1, seq_len, n_features)
    else:
        X = X_scaled[-1:].reshape(1, n_features)   # MLP/CNN: last timestep

    t0  = time.perf_counter()
    out = sess.run(None, {inp_name: X})
    lat = (time.perf_counter() - t0) * 1000.0
    return out[0], lat


# ── Shared state (used when embedded in jetson_pid_dfs.py) ───────────────────
class InferenceState:
    def __init__(self):
        self.lock        = threading.Lock()
        self.lat_ms      = None      # last inference latency (ms)
        self.prediction  = None      # last raw model output
        self.n_inferences = 0

state = InferenceState()

# Queue for passing raw sequences from MQTT thread to inference thread
_infer_queue = queue.Queue(maxsize=8)


# ── MQTT callbacks ────────────────────────────────────────────────────────────
_seq_buf = deque(maxlen=config.SEQ_LEN)

def _on_connect(client, userdata, flags, rc):
    if rc == 0:
        client.subscribe(TOPIC_IN)
        print(f"  ✅ MQTT connected to {BROKER}:{PORT}  |  topic: {TOPIC_IN}")
    else:
        print(f"  ❌ MQTT connection failed (rc={rc})")

def _on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode(errors="ignore"))
        row  = [float(data.get(k, 0.0)) for k in config.FEATURE_NAMES]
        _seq_buf.append(row)

        if len(_seq_buf) >= config.SEQ_LEN:
            X = np.array(_seq_buf, dtype=np.float32)   # (SEQ_LEN, N_FEATURES)
            try:
                _infer_queue.put_nowait(X)
            except queue.Full:
                pass   # drop oldest if consumer is behind
    except Exception as e:
        print(f"  ⚠ MQTT parse error: {e}")

def _on_disconnect(client, userdata, rc):
    if rc != 0:
        print(f"  ⚠ MQTT unexpected disconnect (rc={rc}) — will reconnect")


# ── Worker threads ────────────────────────────────────────────────────────────
_running = threading.Event()

def mqtt_thread(client):
    client.loop_forever()

def inference_thread(sess, data_min, data_range, pub_client):
    while _running.is_set():
        try:
            X_raw = _infer_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        X_scaled = scale(X_raw, data_min, data_range)
        pred, lat = run_inference(sess, X_scaled, config.SEQ_LEN, config.N_FEATURES)

        with state.lock:
            state.lat_ms     = lat
            state.prediction = pred
            state.n_inferences += 1

        # Publish result
        payload = json.dumps({
            "model":      MODEL_NAME,
            "prediction": pred.tolist(),
            "latency_ms": round(lat, 3),
            "ts":         time.time(),
        })
        try:
            pub_client.publish(TOPIC_OUT, payload, qos=0)
        except Exception:
            pass

        _infer_queue.task_done()


# ── Public API ────────────────────────────────────────────────────────────────
def start(blocking=True):
    """
    Start the MQTT inference worker.

    blocking=True  → runs forever (standalone mode).
    blocking=False → starts background threads and returns immediately
                     (embedded mode; call stop() to shut down).
    """
    print(f"\nPID-DFS Inference Worker")
    print(f"  Model  : {MODEL_NAME}  ({MODEL_PATH})")
    print(f"  Broker : {BROKER}:{PORT}  →  {TOPIC_IN}")
    print(f"  Output : {TOPIC_OUT}")
    print(f"  SeqLen : {config.SEQ_LEN}  |  Features: {config.N_FEATURES}")

    data_min, data_range = load_scaler(config.SCALER_JSON)
    sess = load_model(MODEL_PATH)
    if sess is None:
        raise RuntimeError("Cannot start inference worker without a valid model.")

    # Warmup
    dummy = np.zeros((config.SEQ_LEN, config.N_FEATURES), dtype=np.float32)
    for _ in range(3):
        run_inference(sess, dummy, config.SEQ_LEN, config.N_FEATURES)
    print("  Warmup complete.")

    # MQTT subscriber client
    sub = mqtt.Client(protocol=mqtt.MQTTv311)
    sub.on_connect    = _on_connect
    sub.on_message    = _on_message
    sub.on_disconnect = _on_disconnect
    sub.connect(BROKER, PORT, keepalive=60)

    # MQTT publisher client (separate to avoid thread-safety issues)
    pub = mqtt.Client(protocol=mqtt.MQTTv311)
    pub.connect(BROKER, PORT, keepalive=60)
    pub.loop_start()

    _running.set()

    t_infer = threading.Thread(
        target=inference_thread, args=(sess, data_min, data_range, pub),
        daemon=True, name="InferWorker"
    )
    t_infer.start()

    if blocking:
        try:
            sub.loop_forever()
        except KeyboardInterrupt:
            print("\nStopping inference worker…")
            stop(sub, pub)
    else:
        t_mqtt = threading.Thread(
            target=mqtt_thread, args=(sub,), daemon=True, name="MQTTLoop"
        )
        t_mqtt.start()
        return sub, pub   # caller can call stop(sub, pub) later


def stop(sub_client=None, pub_client=None):
    _running.clear()
    if sub_client:
        try: sub_client.disconnect()
        except Exception: pass
    if pub_client:
        try: pub_client.loop_stop(); pub_client.disconnect()
        except Exception: pass


# ── Standalone entry point ────────────────────────────────────────────────────
if __name__ == "__main__":
    start(blocking=True)
