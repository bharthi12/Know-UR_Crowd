# Know U'R Crowd —  Wi-Fi CSI Occupancy Detection

A privacy-preserving, device-free human occupancy sensing pipeline built on commodity **ESP32** hardware (`ESP32-D0WD-V3`) using Wi-Fi **Channel State Information (CSI)**. Instead of cameras or wearables, the system analyzes multipath amplitude perturbations across 51 active 2.4 GHz OFDM subcarriers to classify room occupancy (`empty` vs. `1person`).

By replacing a naive 182-feature representation with two physics-backed, drift-invariant features (**top subcarrier correlation eigenvalue** + **mean temporal amplitude motion**) and applying temporal smoothing under strict **session-disjoint (`LeaveOneGroupOut`) cross-validation**, Logistic Regression achieves **`0.859` Macro F1 (`86.1%` accuracy)** across unseen recording sessions.

---

## Dataset Archive

Raw packet-level CSV logs and extracted feature tables are excluded from Git versioning and archived externally on Google Drive:

**[Know_Ur_Crowd_Datasets (Google Drive)](https://drive.google.com/drive/folders/1cWh4FffbwxmgXQ4rZalrjQOVhQoVWqTW)**

| Folder / File | Contents | Purpose |
|---|---|---|
| `data_1` | Initial multi-session raw CSI captures | Baseline exploration & environmental noise diagnosis |
| `data_2` | Clean isolated-room captures (`roomA`, `s1`–`s3`, `empty` vs. `1person`) | Primary session-disjoint training and evaluation benchmark |
| `fan_test/` & `fan_test_features.csv` | Controlled `fan_off` vs. `fan_on` empty-room captures | Ablation verifying environmental vs. mechanical interference |

---
##Repository_structure

Know-UR_Crowd/
├── csi_reader.py                 # Headless ESP32 serial logger (128 KB RX buffer, 0% drop)
├── plot_csi.py                   # Offline amplitude trace and subcarrier heatmap visualizer
├── extract_features.py           # Subcarrier masking, L2 norm, OLS phase sanitization, windowing
├── train_eval.py                 # LOGO CV benchmark (LogReg, SVM, RF) & feature ablation
├── diagnose_data.py              # Per-session distribution audit & random-vs-LOGO leakage check
├── check_eig.py                  # Quartile spread diagnostics & minimal 2-feature benchmark
├── test_smoothing_and_plot.py    # Temporal smoothing (3s/5s), phase ablation & 2D boundary plot
├── requirements.txt              # Python environment dependencies
└── .gitignore                    # Excludes *.csv, raw data folders, venv/, and esp-csi/
## End-to-End Pipeline Architecture

```text
┌─────────────────────┐      USB-UART (921,600 baud, ~100 pkt/s, 25 raw fields)
│  ESP32-D0WD-V3      │ ─────────────────────────────────────────────────────────┐
│  (csi_recv_router)  │                                                          ▼
└─────────────────────┘                                              ┌───────────────────────┐
                                                                     │    csi_reader.py      │
                                                                     │ Headless RX (128 KB)  │
                                                                     │ 25-field / 128B check │
                                                                     └───────────┬───────────┘
                                                                                 │ 8-col raw CSVs
                                                                                 │ (~6,000 rows/min)
                                                           ┌─────────────────────┴─────────────────────┐
                                                           ▼                                           ▼
                                               ┌───────────────────────┐                   ┌───────────────────────┐
                                               │     plot_csi.py       │                   │  extract_features.py  │
                                               │ Offline trace/heatmap │                   │ • Mask SC 0–1, 27–37  │
                                               │ sanity inspection     │                   │ • L2 amp norm (AGC)   │
                                               └───────────────────────┘                   │ • OLS phase sanitize  │
                                                                                           │ • 100-pkt sliding win │
                                                                                           └───────────┬───────────┘
                                                                                                       │ dataset_features.csv
                                                                                                       │ (182 features/window)
                                                                                                       ▼
                                                                                           ┌───────────────────────┐
                                                                                           │     train_eval.py     │
                                                                                           │   check_eig.py /      │
                                                                                           │ test_smoothing_and_   │
                                                                                           │        plot.py        │
                                                                                           │ • LOGO Session CV     │
                                                                                           │ • 2-feat LogReg + 5s  │
                                                                                           │   temporal smoothing  │
                                                                                           └───────────────────────┘



```
## Hardware & Data Acquisition Engineering Fixes

Before modeling, two documented limitations in [`espressif/esp-csi`](https://github.com/espressif/esp-csi) were resolved:

| Bottleneck / Bug | Official Repo Reference | Root Cause | Implemented Fix | Outcome |
|---|---|---|---|---|
| **Fused CSV rows** (`element number is not equal 163 25`) | `espressif/esp-csi` Issue #244 (`AEGHB-1352`) | Windows' default 4 KB USB-UART RX buffer saturates in ~82 ms under PyQt redraws and cloud-sync disk stalls, dropping `\n` delimiters | Built headless `csi_reader.py`, expanded RX buffer to 128 KB (~2.6 s headroom), added 64 KB RAM write buffer on local disk, and enforced strict 25-field / 128-byte validation | **0% packet loss** at ~100 pkt/s |
| **Corrupted SC 0–1 amplitudes** | `espressif/esp-csi` Issues #4 & #45 | ESP32 `first_word_invalid` overwrites the first 4 bytes of `wifi_csi_info_t.buf` with static metadata | Masked SC 0–1 and null guard band SC 27–37 in `extract_features.py` | **51 clean active subcarriers** |



## ESP32 Hardware & Espressif `esp-csi` Firmware Setup

This project uses the official **[Espressif `esp-csi`](https://github.com/espressif/esp-csi)** firmware repository (`csi_recv_router` example) on a single commodity **ESP32 (`ESP32-D0WD-V3`)** connected to a 2.4 GHz Wi-Fi router/AP and streaming CSI frames to a Windows PC over USB-UART.

### Prerequisites
* **Hardware:** ESP32 development board (`ESP32-D0WD-V3`, 4 MB flash) + USB data cable + 2.4 GHz Wi-Fi router.
* **Toolchain:** [Espressif ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/get-started/) installed and active in your terminal.

