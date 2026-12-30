#!/usr/bin/env python3
"""
live_predict.py — Real-time Wi-Fi CSI Occupancy Detection (ESP-32S / ESP32-D0WD-V3)

Streams live CSI_DATA frames from espressif/esp-csi (csi_recv_router) over USB-UART,
applies the exact offline sanitization pipeline (subcarrier masking + L2 norm),
extracts the 2 drift-invariant features (amp_corr_eig_1, amp_motion_mean) over a
100-packet (~1 s) sliding buffer, and runs causal temporal smoothing on a
Logistic Regression classifier.

Usage examples:
  # 1. Train 2-feature model from dataset_features.csv, save it, and start live inference
  python live_predict.py --port COM9 --train-csv dataset_features.csv

  # 2. Reuse the saved 2-feature model directly
  python live_predict.py --port COM9 --model csi_2feat_model.joblib --smooth-k 5

  # 3. Log live predictions for a timed accuracy / latency test
  python live_predict.py --port COM9 --model csi_2feat_model.joblib --smooth-k 9 --log-csv live_run.csv
"""

import argparse
import csv
import os
import re
import sys
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import serial
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. Signal Processing Constants (must match extract_features.py exactly)
# ---------------------------------------------------------------------------
EXPECTED_FIELDS = 25          # Standard espressif/esp-csi CSI_DATA field count
EXPECTED_IQ_BYTES = 128       # 64 complex subcarriers * 2 signed int8 values
NUM_SUBCARRIERS = 64

# Mask out:
#   - SC 0..1   : Corrupted by ESP32 first_word_invalid erratum (Issues #4, #45)
#   - SC 27..37 : 11 OFDM null/guard bins
VALID_SC_INDICES = np.array(
    [i for i in range(NUM_SUBCARRIERS) if i not in (0, 1) and not (27 <= i <= 37)],
    dtype=np.int32,
)
assert len(VALID_SC_INDICES) == 51, f"Expected 51 valid subcarriers, got {len(VALID_SC_INDICES)}"

FEATURE_COLS = ["amp_corr_eig_1", "amp_motion_mean"]
POSITIVE_CLASS = "1person"


# ---------------------------------------------------------------------------
# 2. Model Loading / Training (2-Feature Pipeline)
# ---------------------------------------------------------------------------
def load_or_train_model(model_path: str, train_csv: str | None) -> Pipeline:
    """
    Loads an existing 2-feature joblib Pipeline, or trains a fresh
    StandardScaler + LogisticRegression pipeline from dataset_features.csv.
    """
    if os.path.exists(model_path) and not train_csv:
        model = joblib.load(model_path)
        n_expected = getattr(model, "n_features_in_", None)
        if n_expected != len(FEATURE_COLS):
            raise ValueError(
                f"Loaded model '{model_path}' expects {n_expected} features, "
                f"but live_predict.py uses {len(FEATURE_COLS)} features {FEATURE_COLS}. "
                f"Pass --train-csv dataset_features.csv to train and save a 2-feature model."
            )
        print(f"[MODEL] Loaded 2-feature pipeline from: {model_path}")
        return model

    if not train_csv or not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"Model '{model_path}' not found and --train-csv not provided or missing. "
            f"Run with: python live_predict.py --port COM9 --train-csv dataset_features.csv"
        )

    df = pd.read_csv(train_csv)
    missing = [c for c in FEATURE_COLS + ["label"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {train_csv}: {missing}")

    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y = df["label"].astype(str).to_numpy()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X, y)

    joblib.dump(model, model_path)
    print(f"[MODEL] Trained on {len(df)} windows from '{train_csv}' and saved to '{model_path}'")
    return model


def print_model_parameters(model: Pipeline) -> int:
    """Prints the exact learned scaler stats and Logistic Regression weights (w1, w2, b)."""
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    classes = list(clf.classes_)

    if POSITIVE_CLASS not in classes:
        raise ValueError(f"Expected class '{POSITIVE_CLASS}' in model classes {classes}")

    pos_idx = classes.index(POSITIVE_CLASS)
    # In binary sklearn LogisticRegression, coef_[0] points toward classes_[1]
    sign = 1.0 if pos_idx == 1 else -1.0
    w = sign * clf.coef_[0]
    b = sign * clf.intercept_[0]

    print("-" * 78)
    print("LEARNED 2-FEATURE LOGISTIC REGRESSION PARAMETERS")
    print(f"  Classes            : {classes}  (positive = '{POSITIVE_CLASS}')")
    print(f"  Scaler mean (mu)   : eig_1 = {scaler.mean_[0]:.4f}, motion = {scaler.mean_[1]:.6f}")
    print(f"  Scaler std  (sigma): eig_1 = {scaler.scale_[0]:.4f}, motion = {scaler.scale_[1]:.6f}")
    print(f"  Weights & bias     : w1 = {w[0]:+.4f}, w2 = {w[1]:+.4f}, b = {b:+.4f}")
    print("  Decision equation  : P(1person) = sigmoid(w1 * z1 + w2 * z2 + b)")
    print("-" * 78)
    return pos_idx


# ---------------------------------------------------------------------------
# 3. Packet Parsing & Per-Packet Sanitization
# ---------------------------------------------------------------------------
def parse_csi_line(raw_line: str) -> np.ndarray | None:
    """
    Parses a single raw CSI_DATA line from espressif/esp-csi.
    Returns a 51-element L2-normalized amplitude vector, or None if invalid/malformed.
    """
    if not raw_line.startswith("CSI_DATA,"):
        return None

    try:
        fields = next(csv.reader([raw_line]))
    except csv.Error:
        return None

    if len(fields) != EXPECTED_FIELDS:
        return None

    try:
        csi_len = int(fields[22])
    except ValueError:
        return None

    if csi_len != EXPECTED_IQ_BYTES:
        return None

    # Field 25 (index 24) holds the bracketed array of 128 signed int8 I/Q values
    iq_str = fields[24].strip().strip("[]")
    tokens = re.split(r"[,\s]+", iq_str.strip())
    if len(tokens) != EXPECTED_IQ_BYTES:
        return None

    try:
        iq = np.array(tokens, dtype=np.float64)
    except ValueError:
        return None

    # Reconstruct 64 complex subcarriers: pairs of (imag, real)
    imag = iq[0::2]
    real = iq[1::2]
    amplitudes = np.sqrt(real * real + imag * imag)

    # Mask invalid SC 0..1 and OFDM guard band SC 27..37 -> 51 active subcarriers
    amp_valid = amplitudes[VALID_SC_INDICES]

    # Per-packet L2 normalization removes sudden ESP32 AGC gain steps
    l2_norm = np.linalg.norm(amp_valid)
    if l2_norm <= 1e-12 or not np.isfinite(l2_norm):
        return None

    return amp_valid / l2_norm


# ---------------------------------------------------------------------------
# 4. Windowed Feature Extraction (100 packets x 51 subcarriers -> 2 numbers)
# ---------------------------------------------------------------------------
def extract_two_features(window_matrix: np.ndarray) -> tuple[float, float]:
    """
    Given a (100, 51) matrix of L2-normalized amplitudes:
      1. amp_motion_mean : Mean temporal standard deviation across the 51 subcarriers.
      2. amp_corr_eig_1  : Largest eigenvalue of the 51x51 subcarrier correlation matrix.
    """
    # Temporal standard deviation down time (axis=0) for each of the 51 subcarriers
    sc_stds = np.std(window_matrix, axis=0)
    amp_motion_mean = float(np.mean(sc_stds))

    # 51x51 Pearson correlation matrix between subcarriers over the 1-second window
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_mat = np.corrcoef(window_matrix, rowvar=False)

    # Guard against zero-variance subcarriers producing NaN entries
    if not np.all(np.isfinite(corr_mat)):
        corr_mat = np.nan_to_num(corr_mat, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr_mat, 1.0)

    # eigvalsh is fast and exact for symmetric matrices; returns ascending order
    eigenvalues = np.linalg.eigvalsh(corr_mat)
    amp_corr_eig_1 = float(eigenvalues[-1])

    return amp_corr_eig_1, amp_motion_mean


# ---------------------------------------------------------------------------
# 5. Live Serial Streaming & Causal Inference Loop
# ---------------------------------------------------------------------------
def format_prob_bar(prob: float, width: int = 20) -> str:
    filled = int(round(max(0.0, min(1.0, prob)) * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def run_live(args: argparse.Namespace) -> None:
    model = load_or_train_model(args.model, args.train_csv)
    pos_idx = print_model_parameters(model)

    # Sliding window of L2-normalized amplitude vectors (100 pkts ~ 1.0 s)
    packet_buf: deque[np.ndarray] = deque(maxlen=args.window)
    # Causal trailing buffer of recent raw probabilities (no peeking into the future!)
    prob_buf: deque[float] = deque(maxlen=args.smooth_k)

    approx_span_s = 1.0 + (args.smooth_k - 1) * (args.step / 100.0)
    print(
        f"[SERIAL] Opening {args.port} @ {args.baud} baud | "
        f"window={args.window} pkts, step={args.step} pkts, "
        f"causal smooth_k={args.smooth_k} (~{approx_span_s:.1f} s span), "
        f"threshold={args.threshold:.2f}"
    )

    log_file = None
    log_writer = None
    if args.log_csv:
        log_file = open(args.log_csv, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow([
            "pc_time", "pkt_rate_hz", "amp_corr_eig_1", "amp_motion_mean",
            "prob_raw", "prob_smooth", "prediction"
        ])
        print(f"[LOG] Saving live predictions to: {args.log_csv}")

    ser = serial.Serial(port=args.port, baudrate=args.baud, timeout=1.0)

    # Match csi_reader.py fix for espressif/esp-csi Issue #244 on Windows
    try:
        ser.set_buffer_size(rx_size=131072, tx_size=16384)
        print("[SERIAL] Expanded Windows RX buffer to 128 KB (Issue #244 protection)")
    except AttributeError:
        pass

    ser.reset_input_buffer()
    print("[LIVE] Filling initial 100-packet buffer... Press Ctrl+C to stop.\n")
    print(
        f"{'TIME':<10} | {'RATE':>6} | {'EIG_1':>6} | {'MOTION':>8} | "
        f"{'P_RAW':>5} | {'P_SMTH':>6} | {'PROBABILITY BAR':<22} | STATE"
    )
    print("-" * 92)

    valid_pkts = 0
    bad_lines = 0
    pkts_since_infer = 0
    rate_window_start = time.perf_counter()
    rate_pkt_count = 0

    try:
        while True:
            raw_bytes = ser.readline()
            if not raw_bytes:
                continue

            raw_line = raw_bytes.decode("utf-8", errors="ignore").strip()
            amp_norm = parse_csi_line(raw_line)
            if amp_norm is None:
                if raw_line.startswith("CSI_DATA,"):
                    bad_lines += 1
                continue

            packet_buf.append(amp_norm)
            valid_pkts += 1
            pkts_since_infer += 1
            rate_pkt_count += 1

            # Wait until we have a full 100-packet window, then predict every `step` packets
            if len(packet_buf) == args.window and pkts_since_infer >= args.step:
                pkts_since_infer = 0
                now = time.perf_counter()
                elapsed = max(now - rate_window_start, 1e-6)
                pkt_rate = rate_pkt_count / elapsed
                rate_window_start = now
                rate_pkt_count = 0

                window_mat = np.asarray(packet_buf, dtype=np.float64)  # shape (100, 51)
                eig_1, motion = extract_two_features(window_mat)

                X_live = np.array([[eig_1, motion]], dtype=np.float64)
                prob_raw = float(model.predict_proba(X_live)[0, pos_idx])

                # Causal smoothing: average only current + past (k-1) windows
                prob_buf.append(prob_raw)
                prob_smooth = float(np.mean(prob_buf))

                is_occupied = prob_smooth >= args.threshold
                state = "OCCUPIED (1person)" if is_occupied else "EMPTY"
                ts_str = datetime.now().strftime("%H:%M:%S.%f")[:-5]
                bar = format_prob_bar(prob_smooth)

                print(
                    f"{ts_str:<10} | {pkt_rate:5.1f}Hz | {eig_1:6.2f} | {motion:8.5f} | "
                    f"{prob_raw:5.2f} | {prob_smooth:6.2f} | {bar:<22} | {state}",
                    flush=True,
                )

                if log_writer is not None:
                    log_writer.writerow([
                        datetime.now().isoformat(timespec="milliseconds"),
                        round(pkt_rate, 2),
                        round(eig_1, 4),
                        round(motion, 6),
                        round(prob_raw, 4),
                        round(prob_smooth, 4),
                        "1person" if is_occupied else "empty",
                    ])
                    log_file.flush()

    except KeyboardInterrupt:
        print(f"\n[STOP] Stopped cleanly. Valid packets: {valid_pkts} | Dropped/malformed CSI lines: {bad_lines}")
    finally:
        ser.close()
        if log_file is not None:
            log_file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Wi-Fi CSI Occupancy Predictor (2-feature Logistic Regression + Causal Smoothing)"
    )
    parser.add_argument("--port", default="COM9", help="ESP32 serial port (default: COM9)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baud rate (default: 921600)")
    parser.add_argument(
        "--model",
        default="csi_2feat_model.joblib",
        help="Path to save/load the 2-feature joblib model (default: csi_2feat_model.joblib)",
    )
    parser.add_argument(
        "--train-csv",
        default=None,
        help="Path to dataset_features.csv to train & save a fresh 2-feature model before live inference",
    )
    parser.add_argument("--window", type=int, default=100, help="Sliding window size in packets (default: 100)")
    parser.add_argument("--step", type=int, default=50, help="Inference hop size in packets (default: 50)")
    parser.add_argument(
        "--smooth-k",
        type=int,
        default=5,
        help="Causal trailing probability buffer size: 1=raw (~1s), 5=~3s, 9=~5s (default: 5)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Probability cutoff for predicting 1person (default: 0.50)",
    )
    parser.add_argument(
        "--log-csv",
        default=None,
        help="Optional CSV path to log live timestamps, features, probabilities, and predictions",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_live(parse_args())
