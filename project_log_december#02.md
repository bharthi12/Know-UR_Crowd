
**Date-01 December**

| Metric | Value | Status / Notes |
| :--- | :--- | :--- |
| **Packets & Continuity** | 3,920 (seq 0 to 3919) | 0 missing packets (100% continuity) |
| **Duration & Rate** | 39.05 s at 100.37 pkt/s | Median interval 7.05 ms (mean 9.97 ms, std 8.20 ms, range 0.99–48.55 ms) |
| **RSSI** | Mean -63.80 dBm (median -64.0) | Std 4.62 dBm, range -75 to -44 dBm (31 dB dynamic swing during activity) |
| **Noise Floor & SNR** | -96 dBm (99% of packets) / SNR 32.19 ± 4.62 dB | Very clean RF floor (-96 to -95 dBm); SNR ranged 21–52 dB |
| **iq_raw Verification** | 128 integers in 100% of rows | `np.hypot(real, imag)` matches saved amplitudes within 0.005 (rounding only) |
| **Active Subcarriers** | 51 of 64 (SC 2–26, 38–63) | Raw active mean 23.13, median 24.08, std 5.43; SC 0–1 & SC 27–37 still require filtering |
| **AGC Gain Drops** | 71 packets (1.81%) | Sudden uniform drops (median ratio 0.636); cleanly removed by L2 normalization |

## Date: 17 Dec

### Machine Learning & Validation
* Studied ML fundamentals and performed cross-validation for model validation.
* Generated confusion matrices using:
  * Linear Regression
  * SVM (Support Vector Machine)
  * Random Forest

### Data Collection & Testing
* **Fan Testing:** Completed.

*   amp_motion_mean  phase_motion_mean  rssi_std
label                                                
fan_off           0.0026             0.0187    2.1737
fan_on            0.0030             0.0182    3.7259



* **CSV Data:** Recorded for three sessions covering the following states:
  * Person walking
  * Standing
  * Sitting
  * Empty

### Observations
* Noticed sudden spikes and randomness in model predictions.
