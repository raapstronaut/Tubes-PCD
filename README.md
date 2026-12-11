# Deteksi Sampah Botol Plastik Menggunakan YOLO11n

**Tugas Besar Pengolahan Citra Digital — Kelompok Ipan Ganteng**

## Deskripsi Proyek

Proyek ini bertujuan mendeteksi sampah botol minuman plastik pada citra lingkungan kampus menggunakan YOLO11n. Eksperimen membandingkan YOLO11n Original dengan YOLO11n yang menggunakan preprocessing CLAHE dan Gaussian Blur.

Sebagai pembanding, digunakan pendekatan pengolahan citra klasik berbasis thresholding Otsu, ruang warna HSV, dan operasi morfologi.

Aplikasi demonstrasi dikembangkan menggunakan Gradio dan dijalankan melalui Google Colab.

## Anggota Kelompok

| NIM | Nama | Peran |
|---|---|---|
| 123140094 | Ivan Nandira Mangunang | Project Lead |
| 123140166 | Muhammad Arkan Saktiawan | Data Engineer & Annotator |
| 123140088 | Aditya Ronal Maruli | Computer Vision Engineer |
| 123140173 | Muhamad Rafi Ilham | Evaluation & QA Analyst |
| 123140093 | Satria Lemana Putra | Application Engineer |

## Dataset

Dataset terdiri dari **50 gambar botol plastik** yang dianotasi menggunakan bounding box melalui Roboflow.

| Pembagian | Jumlah |
|---|---:|
| Training | 40 |
| Validation | 5 |
| Test | 5 |
| **Total** | **50** |

Kelas deteksi: `botol_plastik`.

Dataset anotasi disimpan di Google Drive kelompok, sedangkan notebook eksperimen tersedia dalam repository.

## Metode

### Pengolahan Citra Klasik

Metode pembanding meliputi:

- Grayscale dan Otsu Thresholding.
- Kanal V pada HSV dan Otsu Thresholding.
- Morphological closing dengan kernel 3×3, 7×7, dan 15×15.

Bounding box diperoleh dari kontur terbesar pada mask segmentasi dan dibandingkan dengan ground truth menggunakan Intersection over Union (IoU).

### Deteksi YOLO11n

Dua pendekatan yang digunakan:

1. **YOLO11n Original:** Pelatihan menggunakan citra tanpa preprocessing CLAHE dan Gaussian Blur tambahan.
2. **YOLO11n CLAHE + Gaussian:** Citra diproses menggunakan CLAHE pada kanal L ruang warna LAB (clip limit 2,0; tile grid 8×8), dilanjutkan Gaussian Blur dengan kernel 3×3.

Konfigurasi training kedua model:

| Parameter | Nilai |
|---|---|
| Model | YOLO11n |
| Bobot awal | `yolo11n.pt` |
| Ukuran input | 416 |
| Batch size | 4 |
| Maksimum epoch | 30 |
| Early stopping patience | 10 |
| Perangkat | CPU |
| Epoch yang dijalankan | 11 |

## Hasil Evaluasi

### Validation

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,998 | 1,000 |
| Recall | 0,800 | 0,545 |
| mAP@50 | 0,967 | 0,755 |
| mAP@50:95 | 0,601 | 0,548 |

Pada data validation, YOLO Original memperoleh recall, mAP@50, dan mAP@50:95 yang lebih tinggi.

### Test

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,9906 | 0,9623 |
| Recall | 0,6000 | 0,8000 |
| mAP@50 | 0,8271 | 0,9120 |
| mAP@50:95 | 0,5218 | 0,5234 |
| Rata-rata IoU | 0,7144 | 0,7143 |

Rata-rata IoU dihitung berdasarkan prediksi bounding box terbaik untuk setiap ground truth menggunakan confidence threshold 0,25. Objek yang tidak terdeteksi mendapatkan IoU nol.

Kedua model memenuhi target numerik proposal, yaitu mAP@50 minimal 0,75 dan rata-rata IoU minimal 0,70 pada lima gambar test.

Hasil pengujian masih terbatas karena jumlah gambar test sangat kecil. Perbedaan performa antara validation dan test perlu diperhatikan dan tidak dapat digunakan untuk menyimpulkan keunggulan model secara umum.

### Baseline Klasik dan Ablasi Morfologi

Evaluasi dilakukan pada lima gambar test yang sama dengan YOLO11n.

| Metode | Rata-rata IoU |
|---|---:|
| Otsu | 0,1775 |
| HSV-V + Otsu | 0,1775 |
| Morfologi 3×3 | 0,1775 |
| Morfologi 7×7 | 0,1775 |
| Morfologi 15×15 | 0,1775 |

Kelima pendekatan menghasilkan rata-rata IoU yang sama setelah pembulatan empat desimal. Perubahan mask segmentasi belum tentu menghasilkan perubahan bounding box kontur terbesar.

Pada lima gambar yang diuji, pendekatan YOLO11n memberikan rata-rata IoU lebih tinggi daripada baseline klasik.

## Visualisasi

**Perbandingan metrik kedua model YOLO11n**

![Perbandingan Metrik](results/visualisasi/perbandingan_model.png)

**Perbandingan rata-rata IoU metode klasik dan YOLO11n**

![Perbandingan IoU](results/visualisasi/perbandingan_iou.png)

Data evaluasi tersedia di folder `results/evaluasi/`.

## Menjalankan Aplikasi Gradio

Aplikasi dijalankan melalui Google Colab dan memerlukan akses ke folder Google Drive kelompok yang berisi bobot model.

### 1. Hubungkan Google Drive

Jalankan di cell Google Colab:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Pastikan folder proyek tersedia pada:

`/content/drive/MyDrive/Tubes_PCD/`

Jika folder dibagikan dari akun lain, tambahkan pintasan ke My Drive dengan nama `Tubes_PCD`.

### 2. Ambil repository

```python
!git clone https://github.com/raapstronaut/Tubes-PCD.git
```

Perintah clone digunakan pada runtime baru ketika folder repository belum tersedia.

### 3. Instal dependensi

```python
%pip install -q -r /content/Tubes-PCD/requirements.txt
```

### 4. Jalankan aplikasi

```python
%run /content/Tubes-PCD/app/main.py
```

Aplikasi menggunakan bobot berikut:

- `Tubes_PCD/Eksperimen/model/yolo11n_original/weights/best.pt`
- `Tubes_PCD/Eksperimen/model/yolo11n_clahe_gaussian/weights/best.pt`

Setelah aplikasi berjalan, buka tautan Gradio yang ditampilkan.

Unggah foto botol plastik, pilih model, atur confidence threshold, lalu klik **Submit**.

Model default adalah **YOLO Original**, dengan confidence threshold awal **0,25**.

## Menjalankan Eksperimen

Notebook eksperimen tersedia di:

`notebooks/Tubes_PCD.ipynb`

Notebook memuat ekstraksi dataset, preprocessing, training YOLO11n, evaluasi model, perhitungan IoU, baseline klasik, dan pengujian aplikasi.

**Catatan:** Jangan menjalankan seluruh cell training jika hanya ingin menggunakan model yang sudah tersedia. Bobot hasil pelatihan tersimpan di Google Drive dan dapat langsung dipakai untuk inferensi.

## Struktur Repository

```text
Tubes-PCD/
├── app/
│   └── main.py
├── src/
│   ├── detection.py
│   ├── preprocessing.py
│   └── plot_results.py
├── tests/
│   ├── test_detection.py
│   └── test_preprocessing.py
├── notebooks/
│   └── Tubes_PCD.ipynb
├── results/
│   ├── evaluasi/
│   │   ├── baseline_ablasi.csv
│   │   ├── iou_test_original.csv
│   │   ├── iou_test_clahe_gaussian.csv
│   │   └── perbandingan_model.csv
│   └── visualisasi/
│       ├── perbandingan_model.png
│       └── perbandingan_iou.png
├── docs/
│   └── pengujian/
│       └── hasil-pengujian.md
├── README.md
├── requirements.txt
└── .gitignore
```

## Pengujian Sistem

Pengujian otomatis menggunakan Python `unittest` dengan tujuh skenario yang mencakup fungsi preprocessing dan deteksi.

Jalankan dari direktori utama repository:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

**Hasil pengujian:** 7 PASS, 0 FAILED.

Pengujian fungsional Gradio juga telah mencakup tujuh skenario, yaitu membuka aplikasi, mengunggah gambar, menjalankan kedua model, menampilkan bounding box dan jumlah deteksi, mengubah confidence threshold, serta menggunakan tombol Clear.

Seluruh skenario fungsional yang diuji berhasil dijalankan. Namun, keberhasilan fungsi aplikasi tidak menjamin seluruh prediksi model akurat.

Dokumentasi terperinci terdapat pada:

`docs/pengujian/hasil-pengujian.md`

## Penyimpanan Proyek

Kode sumber, notebook, hasil evaluasi, dan visualisasi tersedia di GitHub.

Dataset, bobot model, dan dokumen kelompok disimpan pada Google Drive dengan struktur utama:

```text
Tubes_PCD/
├── Dataset_PCD/
├── Eksperimen/
│   ├── dataset/
│   └── model/
└── Dokumentasi/
```

Riwayat pengembangan proyek tersedia melalui riwayat commit GitHub.
