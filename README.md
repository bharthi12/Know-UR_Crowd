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
## Repository Structure

```text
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
```

## End-to-End Pipeline Architecture

## ESP32 Hardware & Espressif `esp-csi` Firmware Setup

This project uses the official **[Espressif `esp-csi`](https://github.com/espressif/esp-csi)** firmware repository (`csi_recv_router` example) on a single commodity **ESP32 (`ESP32-D0WD-V3`)** connected to a 2.4 GHz Wi-Fi router/AP and streaming CSI frames to a Windows PC over USB-UART.

### Prerequisites
* **Hardware:** ESP32 development board (`ESP32-D0WD-V3`, 4 MB flash) + USB data cable + 2.4 GHz Wi-Fi router.
* **Toolchain:** [Espressif ESP-IDF](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/get-started/) installed and active in your terminal.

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




## Feature Engineering Evolution (182 → 25 → 2 Features) & Results

All experiments are evaluated on the same **373 sliding windows** across three independent sessions (`s1`, `s2`, `s3`) using strict **session-disjoint `LeaveOneGroupOut` (LOGO) cross-validation** (`StandardScaler` fit strictly inside each training fold) to prevent temporal data leakage.

### Summary of Iterative Progression

| Stage | Feature Set | Logistic Regression Macro F1 (Acc) | SVM (RBF) Macro F1 (Acc) | Random Forest Macro F1 (Acc) | Key Finding |
|---|---|---:|---:|---:|---|
| **1. Naive Baseline** | **182 features** (all static subcarrier means, per-SC stds, RSSI/SNR, phase) | `0.291` (`34.0%`) | `0.361` (`41.3%`) | `0.461` (`51.5%`) | Severe cross-session static baseline drift caused `empty` recall to collapse (`7.5%–19.8%`). |
| **2. Drift-Invariant Prune** | **25 features** (dropped 157 static/per-SC cols; capped RF `max_depth=5`) | `0.476` (`50.9%`) | `0.506` (`52.0%`) | `0.591` (`60.1%`) | Every model gained `+0.130` to `+0.185` F1, but noisy dynamic columns and static `amp_spatial_std_mean` still drove high `empty` false positives. |
| **3. Physics-Backed Core** | **2 features** (`amp_corr_eig_1` + `amp_motion_mean`, 1s raw) | **`0.792`** (`79.4%`) | — | `0.743` (`74.3%`) | Removing noisy dimensions gave Logistic Regression a **`+0.501` F1 jump** over baseline (`empty` recall jumped from `7.5%` → `86.6%`). |
| **4. Temporal Smoothing (3s)** | **2 features + `k=5` rolling window** (~3.0 s span) | **`0.830`** (`83.1%`) | — | — | Reduced `empty` false positives by `36%` (`25` → `16`), raising `empty` recall to `91.4%`. |
| **5. Temporal Smoothing (5s)** | **2 features + `k=9` rolling window** (~5.0 s span) | **`0.859`** (`86.1%`) | — | — | **Best overall result** (`+0.568` F1 / `+52.1 pp` Acc over 182-feature baseline); reached **`1.000` F1** on unseen active session `s2`. |

---

### Stage-by-Stage Changes Explained

#### 1. From 182 Features → 25 Features (Removing Static Drift)
In the initial pipeline, models trained on all 182 columns memorized **static room baselines** (`amp_sc_mean_0..50`, `rssi_mean`, `rssi_min`, `rssi_max`, `snr_mean`) and high-dimensional per-subcarrier noise (`amp_sc_std_0..50`, `phase_sc_std_0..50`). Because baseline RF power drifts naturally between sessions even in an empty room, models failed to generalize across unseen sessions.

Dropping those **157 static/per-subcarrier columns** and regularizing Random Forest (`max_depth=5`) improved all three classifiers—yet, as shown below, the 25-feature models still misclassified over half of `empty` windows (`139/187` for LogReg, `121/187` for SVM, and `103/187` for Random Forest) due to residual static shape (`amp_spatial_std_mean`) and weak RSSI/phase columns:

![25-Feature Model Confusion Matrices](confusion_matrix.png)

#### 2. From 25 Features → 2 Physics-Backed Features (`amp_corr_eig_1` + `amp_motion_mean`)
Distilling the input down to the two cleanest drift-invariant amplitude features eliminated session overfitting completely:
* **`amp_corr_eig_1` (Top Subcarrier Correlation Eigenvalue):** Captures coherent cross-subcarrier fluctuations induced by human multipath disturbance (`~8–11` in an empty room vs. `~19–40+` with a person present).
* **`amp_motion_mean` (Mean Temporal Amplitude Std):** Captures overall per-second amplitude movement intensity (`~0.0028` empty vs. `~0.004–0.015+` occupied).

On this compact 2D space, **Logistic Regression (`0.792` F1) outperformed Random Forest (`0.743` F1)** because a single diagonal linear boundary generalizes more cleanly across slight session shifts than axis-aligned tree thresholds.

![2D CSI Feature Space and Logistic Regression Decision Boundary](decision_boundary_2d.png)

**What the 2D Decision Boundary Plot Reveals:**
* **Tight Empty-Room Cluster (Bottom-Left):** All `empty` windows across `s1`, `s2`, and `s3` stay tightly localized in the shaded green region (`amp_corr_eig_1 ≈ 6–16`, `amp_motion_mean ≈ 0.0025–0.0035`).
* **Strong Separation Under Motion:** Active `1person` windows—especially `s2` (orange squares)—spread cleanly into the upper-right region (`amp_corr_eig_1` up to `47`, `amp_motion_mean` up to `0.044`), achieving **`1.000` F1** after smoothing.
* **Physical Limit (Stationary Pauses):** The overlap near the bottom-left comes primarily from motionless seated intervals in `s3` (orange triangles), explaining why **67.5%** of raw 1-second errors (`52/77`) are false negatives rather than false positives.

#### 3. Adding Temporal Smoothing & Phase Ablation (2-Feature Logistic Regression)
Smoothing predicted probabilities over consecutive overlapping windows filters out momentary 1–2 second stationary pauses without changing the model:

```text
2 feats (1s raw)                 | Macro F1: 0.792 | Acc: 0.794 | s1=0.777, s2=0.925, s3=0.710
2 feats + 3s smoothing (k=5)     | Macro F1: 0.830 | Acc: 0.831 | s1=0.825, s2=0.949, s3=0.739
  Confusion Matrix (2 feats + 3s smoothing):
              Pred:1person  Pred:empty
True:1person           139          47
True:empty              16         171
2 feats + 5s smoothing (k=9)     | Macro F1: 0.859 | Acc: 0.861 | s1=0.870, s2=1.000, s3=0.729
3 feats (+phase_corr_eig_1, 1s)  | Macro F1: 0.766 | Acc: 0.767 | s1=0.728, s2=0.925, s3=0.700
3 feats (+phase_corr_eig_1, 3s)  | Macro F1: 0.819 | Acc: 0.820 | s1=0.820, s2=0.925, s3=0.729

Known Limitations & Roadmap
Stationary Seated Presence: During prolonged motionless intervals (>5 s in s3), amplitude variance approaches the empty-room floor, accounting for the majority of remaining false negatives.

Offline vs. Live Smoothing: Offline evaluation uses centered rolling windows (center=True); real-time deployment (live_predict.py) will use causal trailing windows (center=False) over COM9.

```
## Known Limitations & Roadmap

### 1. Stationary Seated Presence
During prolonged motionless intervals (>5 s in S3), amplitude variance approaches the empty-room floor. This accounts for the majority of the remaining false negatives.

### 2. Offline vs. Live Smoothing
- **Offline evaluation:** Uses centered rolling windows (`center=True`).
- **Real-time deployment:** `live_predict.py` will use causal trailing windows (`center=False`) over COM9.
