# RAMM.py WasteDet 95 — Deteksi Sampah Botol Plastik Kampus ITERA

Aplikasi web pengolahan citra digital (PCD) dan deteksi objek hibrida bertema **Retro Windows 95/98 OS** untuk mendeteksi sampah botol plastik di lingkungan Kampus Institut Teknologi Sumatera (ITERA). Seluruh komputasi citra berjalan 100% di sisi peramban (*client-side*).

---

## 1. Fitur Utama

* **Dual Engine Deteksi:**
  * **PCD Klasik (From-Scratch JS):** Pra-pemrosesan *CLAHE 8×8* + *Gaussian Blur* terpisah, segmentasi warna *HSV* dengan supresi latar rumput/paving, operasi morfologi (*Opening* & *Closing*), dan ekstraksi kontur *8-Connected BFS* dengan filter geometri.
  * **Hybrid (YOLOv11n ONNX + PCD Kontur):** Inferensi lokal model YOLOv11n (`.onnx`) menggunakan *ONNX Runtime Web* (letterbox 640×640 + NMS), dipadukan dengan ekstraksi kontur morfologi di dalam *Region of Interest* (RoI).
* **4 Sumber Media:**
  * **Galeri Sampel:** 5 citra uji asli dataset ITERA lengkap dengan kotak *Ground Truth* (`botol-1`, `botol-5`, `botol-11`, `botol-21`, `botol-43`), 3 skenario sintetis kampus, serta tombol muat banyak foto dataset sekaligus.
  * **Unggah Foto** (`JPG`, `PNG`, `WebP`), **Unggah Video** (`MP4`, `WebM`, `OGG` dengan kontrol *Play/Step/Seek/Loop*), dan **Kamera Web** (*real-time* `getUserMedia`).
* **4 Tab Workspace Retro OS:**
  1. **Detektor:** Mode *Overlay Deteksi* (dengan opsi tampilan *Ground Truth*), *Berdampingan (Asli vs Deteksi)*, *Split Slider* interaktif, serta ekspor *Snapshot PNG* dan *Data Deteksi CSV*.
  2. **Layer Mask (PCD):** Visualisasi 3 tahap — Mask Warna Mentah, Mask Pasca-Morfologi, dan Peta Kontur/Kandidat RoI (hijau = valid, merah putus-putus = ditolak).
  3. **Statistik:** Metadata resolusi/FPS, 4 kartu KPI, tabel objek terdeteksi, histogram luminansi `Y` sebelum vs sesudah pra-pemrosesan, dan tabel benchmark evaluasi eksperimen ITERA.
  4. **Perbandingan (Ablasi):** Grid 2×3 membandingkan *Input Original*, *Pipeline Penuh*, *Tanpa CLAHE+Gaussian*, *Tanpa Morfologi*, *Tanpa Filter Kontur*, dan *Deteksi Tepi Sobel Global*.

---

## 2. Struktur Direktori

```text
ramm-wastedet-95/
├── index.html                           # Entry point aplikasi web
├── README.md                            # Dokumentasi proyek
├── css/
│   └── win95.css                        # Stylesheet autentik Windows 95/98 OS
├── js/
│   ├── data/
│   │   ├── samples.js                   # 5 citra uji asli ITERA (Data URI + Ground Truth)
│   │   └── benchmark-data.js            # Data CSV benchmark model & ablasi baseline
│   ├── core/
│   │   ├── state.js                     # State global, taskbar clock, modal, tab controller
│   │   ├── media.js                     # Galeri sampel, bulk upload, foto, video, webcam
│   │   └── engine.js                    # Engine switcher, preset HSV, pemuat .onnx
│   ├── algorithms/
│   │   ├── dip.js                       # Implementasi CLAHE 8×8, Gaussian, HSV, Morfologi, BFS, Sobel
│   │   └── yolo-onnx.js                 # Pipeline inferensi YOLOv11n ONNX Runtime Web
│   └── ui/
│       └── pipeline.js                  # Pipeline reaktif, overlay GT, histogram, ablasi, ekspor
├── assets/
│   ├── samples/                         # 5 citra uji fisik (botol-*.jpg) + folder labels/*.txt
│   ├── benchmarks/                      # 4 file CSV asli hasil eksperimen
│   └── evaluation/                      # Grafik PR, F1, Confusion Matrix, & hasil pelatihan/test
├── models/
│   ├── yolo11n_original_best.pt         # Bobot terbaik YOLOv11n tanpa pra-proses
│   └── yolo11n_clahe_gaussian_best.pt   # Bobot terbaik YOLOv11n dengan CLAHE + Gaussian
└── scripts/
    └── export_onnx.py                   # Skrip ekspor .pt -> .onnx untuk browser
```

---

## 3. Cara Menjalankan Aplikasi

### Opsi A — Langsung di Browser (`file://`)
Ekstrak `ramm-wastedet-95.zip`, lalu klik ganda file `index.html` menggunakan Chrome, Edge, atau Firefox. Seluruh sampel uji asli ITERA sudah tersemat sebagai Data URI di `js/data/samples.js` sehingga bebas dari kendala CORS/canvas tainting.

### Opsi B — Server Lokal HTTP (Disarankan untuk Kamera Web & Aset Lokal)
Jalankan dari dalam folder `ramm-wastedet-95/`:

```bash
python -m http.server 8000
```

Kemudian buka `http://localhost:8000` di browser.

---

## 4. Konversi Model `.pt` ke `.onnx` (Mode Hybrid)

Folder `models/` menyertakan dua bobot terbaik hasil pelatihan (`best.pt`). Untuk menjalankannya secara lokal di peramban melalui ONNX Runtime Web:

1. Pasang dependensi Python:
   ```bash
   pip install ultralytics onnx onnxslim
   ```
2. Jalankan skrip konversi dari direktori root proyek:
   ```bash
   python scripts/export_onnx.py
   ```
   Skrip otomatis mengekspor kedua bobot ke format `.onnx` berdimensi tetap `640×640` (`opset=12`, `dynamic=False`, `simplify=True`) di folder `models/`.
3. Di aplikasi web, buka panel **Mode Engine & YOLOv11n (.onnx)** pada sidebar kiri, unggah file `.onnx` yang dihasilkan, dan mode **Hybrid (YOLOv11n ONNX + PCD Kontur)** akan aktif otomatis.

---

## 5. Ringkasan Hasil Evaluasi Eksperimen (Dataset ITERA v3 — 50 Citra)

### Perbandingan Model YOLOv11n (`assets/benchmarks/perbandingan_model.csv`)

| Model | Precision | Recall | mAP@50 | mAP@50–95 | Mean IoU (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO11n Original** | 0,9906 | 0,6000 | 0,8271 | 0,5218 | 0,7144 |
| **YOLO11n CLAHE + Gaussian** | 0,9623 | **0,8000** | **0,9120** | **0,5234** | 0,7143 |

* Pra-pemrosesan **CLAHE + Gaussian** meningkatkan *Recall* sebesar **+20,0 poin persen** (0,60 → 0,80) dan **mAP@50** sebesar **+8,49 poin persen** (0,8271 → 0,9120).
* Sebagai pembanding, rata-rata IoU baseline segmentasi PCD klasik tanpa deep learning (*Otsu / HSV-V / Morfologi*) pada 5 citra uji berada di angka **0.1775** (`assets/benchmarks/baseline_ablasi.csv`).
