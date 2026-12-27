import argparse
import glob
import os
import numpy as np
import pandas as pd

# 51 clean active ESP32 subcarriers ordered monotonically from -26 to +26
ACTIVE_IDX = list(range(38, 64)) + list(range(2, 27))
K_IDX = np.array(list(range(-26, 0)) + list(range(2, 27)), dtype=np.float32)
K_CENTERED = K_IDX - K_IDX.mean()
K_DENOM = float(np.sum(K_CENTERED ** 2))


def parse_csi_matrices(df: pd.DataFrame):
    """Extract L2-normalized amplitude and linearly sanitized phase for 51 active SCs."""
    iq_rows = []
    valid_mask = []
    for s in df["iq_raw"].astype(str):
        arr = np.fromstring(s, sep=",", dtype=np.float32)
        if len(arr) == 128:
            iq_rows.append(arr)
            valid_mask.append(True)
        else:
            valid_mask.append(False)

    valid_mask = np.array(valid_mask, dtype=bool)
    df_clean = df.loc[valid_mask].reset_index(drop=True)
    if len(df_clean) == 0:
        return df_clean, None, None

    iq = np.vstack(iq_rows)
    imag = iq[:, 0::2][:, ACTIVE_IDX]
    real = iq[:, 1::2][:, ACTIVE_IDX]

    # 1. Per-packet L2-normalized amplitude (eliminates ESP32 AGC gain steps)
    amp_raw = np.hypot(real, imag)
    norms = np.linalg.norm(amp_raw, axis=1, keepdims=True)
    amp_norm = amp_raw / np.where(norms == 0, 1.0, norms)

    # 2. Linearly sanitized phase (unwrap + subtract per-packet OLS slope & intercept)
    raw_phase = np.arctan2(imag, real)
    unwrapped = np.unwrap(raw_phase, axis=1)
    p_mean = unwrapped.mean(axis=1, keepdims=True)
    slopes = np.sum((unwrapped - p_mean) * K_CENTERED[None, :], axis=1, keepdims=True) / K_DENOM
    phase_san = unwrapped - (slopes * K_CENTERED[None, :] + p_mean)

    return df_clean, amp_norm, phase_san


def top_corr_eigenvalues(mat: np.ndarray, k: int = 5) -> np.ndarray:
    """Top-k eigenvalues of the (51 x 51) subcarrier correlation matrix across a window."""
    std = mat.std(axis=0)
    centered = mat - mat.mean(axis=0, keepdims=True)
    denom = np.where(std < 1e-8, 1.0, std)
    z = centered / denom
    corr = (z.T @ z) / max(len(mat) - 1, 1)

    zero_mask = std < 1e-8
    if np.any(zero_mask):
        corr[zero_mask, :] = 0.0
        corr[:, zero_mask] = 0.0

    eigvals = np.linalg.eigvalsh(corr)[::-1]
    return np.maximum(eigvals[:k], 0.0)


def top_cov_eigenvalues(mat: np.ndarray, k: int = 3) -> np.ndarray:
    """Top-k eigenvalues of the (51 x 51) subcarrier covariance matrix across a window."""
    centered = mat - mat.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(mat) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    return np.maximum(eigvals[:k], 0.0)


def infer_meta_from_filename(filepath: str):
    """Fallback metadata parser for room_label_session.csv filenames."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    parts = stem.split("_")
    room = parts[0] if len(parts) >= 1 else "unknown"
    label = parts[1] if len(parts) >= 2 else "unknown"
    session = parts[2] if len(parts) >= 3 else "s1"
    return room, label, session


def extract_file_windows(filepath: str, window: int, step: int) -> list:
    df = pd.read_csv(filepath)
    if "iq_raw" not in df.columns:
        print(f"  [SKIP] {os.path.basename(filepath)}: missing 'iq_raw' column.")
        return []

    df, amp_norm, phase_san = parse_csi_matrices(df)
    if len(df) < window:
        print(f"  [SKIP] {os.path.basename(filepath)}: only {len(df)} valid packets (< window={window}).")
        return []

    fallback_room, fallback_label, fallback_session = infer_meta_from_filename(filepath)
    room = str(df["room"].iloc[0]) if "room" in df.columns else fallback_room
    label = str(df["label"].iloc[0]) if "label" in df.columns else fallback_label
    session = str(df["session"].iloc[0]) if "session" in df.columns else fallback_session

    t_sec = (df["esp_timestamp"].values - df["esp_timestamp"].values[0]) / 1e6
    rssi = df["rssi"].values.astype(np.float32)
    noise = df["noise_floor"].values.astype(np.float32) if "noise_floor" in df.columns else np.full_like(rssi, -96.0)
    snr = rssi - noise

    records = []
    source_name = os.path.basename(filepath)

    for w_idx, start in enumerate(range(0, len(df) - window + 1, step)):
        end = start + window
        a_win = amp_norm[start:end]
        p_win = phase_san[start:end]
        r_win = rssi[start:end]
        s_win = snr[start:end]
        dt = max(float(t_sec[end - 1] - t_sec[start]), 1e-6)

        rec = {
            "source_file": source_name,
            "room": room,
            "label": label,
            "session": session,
            "window_idx": w_idx,
            "t_start_sec": round(float(t_sec[start]), 3),
            "t_end_sec": round(float(t_sec[end - 1]), 3),
            "pkt_rate_hz": round((window - 1) / dt, 2),
        }

        # --- Group 1: L2-Normalized Amplitude Features (amp_*) ---
        a_mean = a_win.mean(axis=0)
        a_std = a_win.std(axis=0)
        a_iqr = np.percentile(a_win, 75, axis=0) - np.percentile(a_win, 25, axis=0)

        rec["amp_motion_mean"] = float(a_std.mean())
        rec["amp_motion_max"] = float(a_std.max())
        rec["amp_motion_iqr_mean"] = float(a_iqr.mean())
        rec["amp_spatial_std_mean"] = float(a_win.std(axis=1).mean())
        rec["amp_diff_mean"] = float(np.abs(np.diff(a_win, axis=0)).mean())

        for i, ev in enumerate(top_corr_eigenvalues(a_win, 5), 1):
            rec[f"amp_corr_eig_{i}"] = float(ev)
        for i, ev in enumerate(top_cov_eigenvalues(a_win, 3), 1):
            rec[f"amp_cov_eig_{i}"] = float(ev)

        for sc in range(a_win.shape[1]):
            rec[f"amp_sc_mean_{sc}"] = float(a_mean[sc])
            rec[f"amp_sc_std_{sc}"] = float(a_std[sc])

        # --- Group 2: RSSI & SNR Features (rssi_*, snr_*) ---
        rec["rssi_mean"] = float(r_win.mean())
        rec["rssi_std"] = float(r_win.std())
        rec["rssi_min"] = float(r_win.min())
        rec["rssi_max"] = float(r_win.max())
        rec["rssi_iqr"] = float(np.percentile(r_win, 75) - np.percentile(r_win, 25))
        rec["snr_mean"] = float(s_win.mean())
        rec["snr_std"] = float(s_win.std())

        # --- Group 3: Linearly Sanitized Phase Features (phase_*) ---
        p_std = p_win.std(axis=0)
        p_iqr = np.percentile(p_win, 75, axis=0) - np.percentile(p_win, 25, axis=0)

        rec["phase_motion_mean"] = float(p_std.mean())
        rec["phase_motion_max"] = float(p_std.max())
        rec["phase_motion_iqr_mean"] = float(p_iqr.mean())
        rec["phase_diff_mean"] = float(np.abs(np.diff(p_win, axis=0)).mean())

        for i, ev in enumerate(top_corr_eigenvalues(p_win, 5), 1):
            rec[f"phase_corr_eig_{i}"] = float(ev)

        for sc in range(p_win.shape[1]):
            rec[f"phase_sc_std_{sc}"] = float(p_std[sc])

        records.append(rec)

    print(f"  [OK] {source_name} -> {len(records)} windows ({room} | {label} | {session})")
    return records


def main():
    parser = argparse.ArgumentParser(description="Extract windowed ML features from labeled CSI CSVs")
    parser.add_argument("--data-dir", default="data", help="Folder containing raw CSI CSV files")
    parser.add_argument("--output", default="dataset_features.csv", help="Output ML feature table")
    parser.add_argument("--window", type=int, default=100, help="Packets per window (~100 = 1s)")
    parser.add_argument("--step", type=int, default=50, help="Window hop size (~50 = 50% overlap)")
    args = parser.parse_args()

    csv_files = sorted(
        f for f in glob.glob(os.path.join(args.data_dir, "*.csv"))
        if os.path.basename(f).lower() != "metadata_log.csv"
    )

    if not csv_files:
        print(f"No CSI CSV files found in '{args.data_dir}/'. Record data with csi_reader.py first.")
        return

    all_records = []
    print(f"Processing {len(csv_files)} file(s) with window={args.window}, step={args.step}...")
    for fp in csv_files:
        all_records.extend(extract_file_windows(fp, args.window, args.step))

    if not all_records:
        print("No valid windows extracted.")
        return

    feat_df = pd.DataFrame(all_records)
    feat_df.to_csv(args.output, index=False)

    amp_n = sum(c.startswith("amp_") for c in feat_df.columns)
    rssi_n = sum(c.startswith(("rssi_", "snr_")) for c in feat_df.columns)
    phase_n = sum(c.startswith("phase_") for c in feat_df.columns)

    print(f"\nSaved {len(feat_df)} windows to {args.output}")
    print(f"Features -> Amplitude: {amp_n} | RSSI/SNR: {rssi_n} | Sanitized Phase: {phase_n} | Total: {amp_n + rssi_n + phase_n}")
    print("\nWindows per (room, label, session):")
    print(feat_df.groupby(["room", "label", "session"]).size().to_string())


if __name__ == "__main__":
    main()