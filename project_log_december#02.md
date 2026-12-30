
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

## 20-12-2026

- Solved the 182-feature bugs. Too much noise in the data was preventing accurate results.
- Reduced the features used for model feeding.

| Configuration (Logistic Regression, LOGO CV) | Macro F1 | Accuracy | s1 F1 | s2 F1 | s3 F1 | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 182 features (incl. static means) | 0.291 | 34.0% | — | — | — | Severely hurt by cross-session static drift |
| 25 features (all dynamic + spatial std) | 0.476 | 50.9% | — | — | — | Still diluted by noisy/static-shape cols |
| 2 feats (`amp_corr_eig_1` + `amp_motion_mean`), 1s | 0.792 | 79.4% | 0.777 | 0.925 | 0.710 | Clean jump once reduced to physics core |
| 2 feats + 3s smoothing (k=5) | 0.830 | 83.1% | 0.825 | 0.949 | 0.739 | Cuts empty false alarms by 36.0% (25 → 16) |
| 2 feats + 5s smoothing (k=9) | 0.859 | 86.1% | 0.870 | 1.000 | 0.729 | Clears >85% target; s2 reaches 100% |
| 3 feats (+`phase_corr_eig_1`), 1s / 3s | 0.766 / 0.819 | 76.7% / 82.0% | 0.728 / 0.820 | 0.925 / 0.925 | 0.700 / 0.729 | Linearly sanitized ESP32 phase slightly degrades generalization |
### Date: 30/12/26

**Task:** Built `live_predict.py`

**Observations:**
* Predictions are shown as empty when a person is standing outside the Fresnel zone.
* True positives occur only when a person is present inside the zone range (i.e., an empty room and a person in a room outside the zone produce the same outcome).

**Output:**
![Live Predict Output](./live_predict.png)
