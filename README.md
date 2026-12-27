# Know U'R Crowd — Camera-Free Wi-Fi CSI Occupancy Detection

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
