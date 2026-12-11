from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent

file_csv = root / "results/evaluasi/perbandingan_model.csv"
folder_output = root / "results/visualisasi"
folder_output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(file_csv)

metrik = ["Precision", "Recall", "mAP50", "mAP50_95", "Mean_IoU"]
label_metrik = ["Precision", "Recall", "mAP@50", "mAP@50:95", "Mean IoU"]

x = np.arange(len(metrik))
lebar = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

for i, (_, model) in enumerate(df.iterrows()):
    posisi = x + (i - 0.5) * lebar
    batang = ax.bar(posisi, model[metrik].astype(float), lebar,
                    label=model["Model"])
    ax.bar_label(batang, fmt="%.3f", padding=3, fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(label_metrik)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Nilai Metrik")
ax.set_title("Perbandingan YOLO11n Original dan CLAHE + Gaussian")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

lokasi = folder_output / "perbandingan_model.png"
fig.savefig(lokasi, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Grafik berhasil dibuat:", lokasi.exists())
print("Lokasi:", lokasi)