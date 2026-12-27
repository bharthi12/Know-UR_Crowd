import csv
import numpy as np
import matplotlib.pyplot as plt

rows = []
with open("csi_capture.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        amps = np.fromstring(r["amplitudes"], sep=" ")
        if len(amps) == 64:
            rows.append(amps)

raw_csi = np.array(rows)
print("Loaded CSI matrix:", raw_csi.shape)

# 1. Keep only the 51 clean active subcarriers in physical frequency order (-26 to +26)
active_idx = list(range(38, 64)) + list(range(2, 27))
csi_active = raw_csi[:, active_idx]

# 2. L2-normalize each packet to remove hardware AGC amplitude jumps
norms = np.linalg.norm(csi_active, axis=1, keepdims=True)
csi_clean = csi_active / np.where(norms == 0, 1.0, norms)

# 3. Compute a simple Motion Index (rolling std over 50 packets ~0.55 s)
window = 50
motion_index = np.array([
    csi_clean[i : i + window].std(axis=0).mean()
    for i in range(len(csi_clean) - window + 1)
])

# 4. Plot cleaned heatmap + motion curve
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
)

vmin, vmax = np.percentile(csi_clean, [2, 98])
im = ax1.imshow(
    csi_clean.T,
    aspect="auto",
    origin="lower",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
)
ax1.set_title("Cleaned & AGC-Normalized Wi-Fi CSI Heatmap (51 Active Subcarriers)")
ax1.set_ylabel("Active Subcarrier (-26 to +26)")
fig.colorbar(im, ax=ax1, label="Normalized Amplitude")

ax2.plot(np.arange(window - 1, len(csi_clean)), motion_index, color="#d62728", lw=1.2)
ax2.set_title("Motion / Channel Disturbance Index (Rolling 50-Packet Std)")
ax2.set_xlabel("Packet Index")
ax2.set_ylabel("Mean Rolling Std")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()