from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
evaluasi = root / "results/evaluasi"
visualisasi = root / "results/visualisasi"
visualisasi.mkdir(parents=True, exist_ok=True)

model = pd.read_csv(evaluasi / "perbandingan_model.csv")
klasik = pd.read_csv(evaluasi / "baseline_ablasi.csv")

# Grafik metrik kedua model YOLO
metrik = ["Precision", "Recall", "mAP50", "mAP50_95", "Mean_IoU"]
label = ["Precision", "Recall", "mAP@50", "mAP@50:95", "Mean IoU"]

x = np.arange(len(metrik))
fig, ax = plt.subplots(figsize=(11, 6))

for i, (_, baris) in enumerate(model.iterrows()):
    posisi = x + (i - 0.5) * 0.35
    batang = ax.bar(posisi, baris[metrik].astype(float), 0.35,
                    label=baris["Model"])
    ax.bar_label(batang, fmt="%.3f", padding=3, fontsize=8)

ax.set_xticks(x, label)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Nilai metrik")
ax.set_title("Perbandingan Model YOLO11n")
ax.legend()
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(visualisasi / "perbandingan_model.png", dpi=200)
plt.close(fig)

# Grafik rata-rata IoU klasik vs YOLO
rata_klasik = klasik.groupby("Metode")["IoU"].mean()
nama = list(rata_klasik.index) + list(model["Model"])
nilai = list(rata_klasik.values) + list(model["Mean_IoU"])

fig, ax = plt.subplots(figsize=(12, 6))
batang = ax.barh(nama, nilai)
ax.bar_label(batang, fmt="%.4f", padding=4)
ax.set_xlim(0, 0.85)
ax.set_xlabel("Rata-rata IoU")
ax.set_title("Perbandingan Metode Klasik dan YOLO11n")
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
fig.savefig(visualisasi / "perbandingan_iou.png", dpi=200)
plt.close(fig)

print("Grafik berhasil dibuat:")
print("- perbandingan_model.png")
print("- perbandingan_iou.png")