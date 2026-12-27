import argparse
import csv
import io
import os
import sys
import time
from datetime import datetime
import numpy as np
import serial

EXPECTED_COLS = 25


def parse_csi_line(raw_line: str):
    """Parse and validate a single 25-column CSI_DATA line from ESP32."""
    if not raw_line.startswith("CSI_DATA,"):
        return None

    try:
        row = next(csv.reader(io.StringIO(raw_line)))
    except csv.Error:
        return None

    if len(row) != EXPECTED_COLS:
        return None

    try:
        seq_id = int(row[1])
        rssi = int(row[3])
        noise_floor = int(row[14])
        timestamp = int(row[18])
        expected_len = int(row[22])

        data_str = row[24].strip()
        if not (data_str.startswith("[") and data_str.endswith("]")):
            return None

        iq_str = data_str[1:-1]
        raw_vals = np.fromstring(iq_str, sep=",", dtype=np.int16)

        if len(raw_vals) != expected_len or len(raw_vals) % 2 != 0:
            return None

        # Espressif ESP32 byte order: [imag0, real0, imag1, real1, ...]
        imag = raw_vals[0::2].astype(np.float32)
        real = raw_vals[1::2].astype(np.float32)
        amplitudes = np.hypot(real, imag)

        return {
            "seq": seq_id,
            "rssi": rssi,
            "noise_floor": noise_floor,
            "timestamp": timestamp,
            "num_subcarriers": len(amplitudes),
            "amplitudes": amplitudes,
            "iq_raw": iq_str,
        }
    except (ValueError, IndexError):
        return None


def get_unique_filepath(out_dir: str, room: str, label: str, session: str) -> str:
    """Create data/room_label_session.csv, adding a timestamp if it already exists."""
    os.makedirs(out_dir, exist_ok=True)
    base_name = f"{room}_{label}_{session}.csv"
    path = os.path.join(out_dir, base_name)
    if os.path.exists(path):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(out_dir, f"{room}_{label}_{session}_{stamp}.csv")
    return path


def append_metadata_log(out_dir: str, entry: dict):
    """Append session summary to data/metadata_log.csv for research documentation."""
    log_path = os.path.join(out_dir, "metadata_log.csv")
    file_exists = os.path.exists(log_path)
    fieldnames = [
        "recorded_at", "filename", "room", "label", "session",
        "target_duration_s", "actual_duration_s", "valid_packets",
        "dropped_packets", "rate_pkt_s", "notes"
    ]
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(entry)


def main():
    parser = argparse.ArgumentParser(description="Lossless CLI Wi-Fi CSI Dataset Recorder")
    parser.add_argument("--label", required=True, help="Class label (e.g., empty, 1person, 2people, walking)")
    parser.add_argument("--session", default="s1", help="Session ID for disjoint splits (e.g., s1, s2, s3)")
    parser.add_argument("--room", default="roomA", help="Environment/room tag (e.g., roomA, roomB)")
    parser.add_argument("--duration", type=float, default=120.0, help="Recording duration in seconds (0 = manual Ctrl+C)")
    parser.add_argument("--delay", type=int, default=5, help="Countdown delay in seconds before recording starts")
    parser.add_argument("--port", default="COM9", help="ESP32 serial port (e.g., COM9)")
    parser.add_argument("--baud", type=int, default=921600, help="UART baud rate (default: 921600)")
    parser.add_argument("--out-dir", default="data", help="Output folder (default: data)")
    parser.add_argument("--notes", default="", help="Optional setup notes (e.g., 'TX-RX 3m, LoS clear')")
    args = parser.parse_args()

    # Open serial port BEFORE countdown so port errors fail immediately
    try:
        ser = serial.Serial(args.port, args.baud, timeout=1)
        try:
            ser.set_buffer_size(rx_size=131072, tx_size=4096)
        except AttributeError:
            pass
    except serial.SerialException as e:
        print(f"[ERROR] Could not open {args.port}: {e}")
        print("Run `python -m serial.tools.list_ports -v` to check your active COM port.")
        sys.exit(1)

    output_path = get_unique_filepath(args.out_dir, args.room, args.label, args.session)

    # Countdown so you can step away from the laptop before recording starts
    if args.delay > 0:
        print(f"Preparing to record [{args.room} | {args.label} | {args.session}] -> {output_path}")
        for sec in range(args.delay, 0, -1):
            print(f"Starting in {sec}...", end="\r", flush=True)
            time.sleep(1)
        print("Recording NOW!         ")

    # Flush any packets buffered during countdown so capture starts cleanly
    ser.reset_input_buffer()
    ser.readline()  # Discard first potentially partial line

    valid_count = 0
    dropped_count = 0
    start_time = time.time()

    with open(output_path, "w", newline="", encoding="utf-8", buffering=65536) as f:
        writer = csv.writer(f)
        writer.writerow([
            "pc_time", "seq", "rssi", "noise_floor", "esp_timestamp",
            "num_subcarriers", "label", "session", "room", "amplitudes", "iq_raw"
        ])

        try:
            while True:
                elapsed = time.time() - start_time
                if args.duration > 0 and elapsed >= args.duration:
                    break

                line_bytes = ser.readline()
                if not line_bytes:
                    continue

                line = line_bytes.decode("utf-8", errors="ignore").strip()
                if not line.startswith("CSI_DATA,"):
                    continue

                parsed = parse_csi_line(line)
                if parsed is None:
                    dropped_count += 1
                    continue

                valid_count += 1
                writer.writerow([
                    f"{time.time():.4f}",
                    parsed["seq"],
                    parsed["rssi"],
                    parsed["noise_floor"],
                    parsed["timestamp"],
                    parsed["num_subcarriers"],
                    args.label,
                    args.session,
                    args.room,
                    " ".join(f"{a:.2f}" for a in parsed["amplitudes"]),
                    parsed["iq_raw"],
                ])

                if valid_count % 100 == 0:
                    elapsed = max(time.time() - start_time, 1e-6)
                    rate = valid_count / elapsed
                    rem = f" | Left: {max(0.0, args.duration - elapsed):.0f}s" if args.duration > 0 else ""
                    print(
                        f"[{args.label}/{args.session}] Valid: {valid_count} | Dropped: {dropped_count} | "
                        f"Rate: {rate:.1f} pkt/s | RSSI: {parsed['rssi']} dBm{rem}"
                    )

        except KeyboardInterrupt:
            print("\nStopped early by user (Ctrl+C).")
        finally:
            ser.close()

    actual_dur = max(time.time() - start_time, 1e-6)
    final_rate = valid_count / actual_dur

    append_metadata_log(args.out_dir, {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "filename": os.path.basename(output_path),
        "room": args.room,
        "label": args.label,
        "session": args.session,
        "target_duration_s": args.duration,
        "actual_duration_s": round(actual_dur, 2),
        "valid_packets": valid_count,
        "dropped_packets": dropped_count,
        "rate_pkt_s": round(final_rate, 2),
        "notes": args.notes,
    })

    print(
        f"\nDone! Saved {valid_count} packets ({final_rate:.1f} pkt/s, dropped {dropped_count}) "
        f"to {output_path}"
    )


if __name__ == "__main__":
    main()