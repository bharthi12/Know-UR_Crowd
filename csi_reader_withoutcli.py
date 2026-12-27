import csv
import io
import time
import numpy as np
import serial

# --- Configuration ---
PORT = "COM9"           # Update if your COM port changes in Device Manager
BAUD_RATE = 921600      # Must match csi_recv_router UART baud rate
OUTPUT_CSV = "csi_capture.csv"
EXPECTED_COLS = 25      # Standard ESP32 csi_recv_router column count

def parse_csi_line(raw_line: str):
    """Parse and validate a single CSI_DATA line from ESP32."""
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
        timestamp = int(row[18])
        expected_len = int(row[22])

        # Strip brackets "[12,-4,...]" and convert to int8/int16 array
        data_str = row[24].strip()
        if not (data_str.startswith("[") and data_str.endswith("]")):
            return None

        raw_vals = np.fromstring(data_str[1:-1], sep=",", dtype=np.int16)

        # Reject truncated or merged packets
        if len(raw_vals) != expected_len or len(raw_vals) % 2 != 0:
            return None

        # Espressif ESP32 format: [imaginary, real, imaginary, real, ...]
        imag = raw_vals[0::2].astype(np.float32)
        real = raw_vals[1::2].astype(np.float32)
        amplitudes = np.hypot(real, imag)  # sqrt(real^2 + imag^2)

        return {
            "seq": seq_id,
            "rssi": rssi,
            "noise_floor": int(row[14]),
            "timestamp": timestamp,
            "num_subcarriers": len(amplitudes),
            "amplitudes": amplitudes,
            "iq_raw": data_str[1:-1],  # Lossless "imag0,real0,imag1,real1,..."
        }
    except (ValueError, IndexError):
        return None


def main():
    ser = serial.Serial(PORT, BAUD_RATE, timeout=1)

    # Expand Windows UART buffer from 4KB to 128KB to stop buffer overflows
    try:
        ser.set_buffer_size(rx_size=131072, tx_size=4096)
    except AttributeError:
        pass  # Ignored on Linux/macOS

    ser.reset_input_buffer()
    print(f"Listening on {PORT} at {BAUD_RATE} baud... Press Ctrl+C to stop.")

    valid_count = 0
    dropped_count = 0
    start_time = time.time()

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8", buffering=65536) as f:
        writer = csv.writer(f)
        writer.writerow([
            "pc_time", "seq", "rssi", "noise_floor", "esp_timestamp",
            "num_subcarriers", "amplitudes", "iq_raw"
        ])

        try:
            while True:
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
                    " ".join(f"{a:.2f}" for a in parsed["amplitudes"]),
                    parsed["iq_raw"],
                ])

                # Print status once every 50 valid packets (keeps console I/O fast)
                if valid_count % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = valid_count / elapsed if elapsed > 0 else 0
                    print(
                        f"Valid: {valid_count} | Dropped: {dropped_count} | "
                        f"Rate: {rate:.1f} pkt/s | RSSI: {parsed['rssi']} dBm | "
                        f"Subcarriers: {parsed['num_subcarriers']}"
                    )

        except KeyboardInterrupt:
            print(f"\nStopped. Saved {valid_count} clean packets to {OUTPUT_CSV} (dropped {dropped_count}).")
        finally:
            ser.close()


if __name__ == "__main__":
    main()