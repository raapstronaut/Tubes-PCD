# Deteksi Sampah Botol Plastik Menggunakan YOLO11n

**Tugas Besar Pengolahan Citra Digital — Kelompok Ipan Ganteng**

## Deskripsi Proyek

Proyek ini bertujuan mendeteksi sampah botol minuman plastik pada citra lingkungan kampus menggunakan model YOLO11n. Eksperimen membandingkan YOLO11n tanpa preprocessing tambahan dengan YOLO11n yang menggunakan CLAHE dan Gaussian Blur.

## Anggota Kelompok

| NIM | Nama | Peran |
|---|---|---|
| 123140094 | Ivan Nandira Mangunang | Project Lead |
| 123140166 | Muhammad Arkan Saktiawan | Data Engineer & Annotator |
| 123140088 | Aditya Ronal Maruli | Computer Vision Engineer |
| 123140173 | Muhamad Rafi Ilham | Evaluation & QA Analyst |
| 123140093 | Satria Lemana Putra | Application Engineer |

## Dataset

Dataset terdiri dari **46 gambar botol plastik** yang telah dianotasi menggunakan bounding box melalui Roboflow.

| Pembagian | Jumlah |
|---|---:|
| Training | 38 |
| Validation | 4 |
| Test | 4 |
| **Total** | **46** |

Kelas deteksi: `botol_plastik`.

## Metode

- Baseline pengolahan citra klasik: Grayscale, Otsu Thresholding, HSV-V, dan operasi morfologi.
- Model pertama: YOLO11n Original.
- Model kedua: YOLO11n dengan preprocessing CLAHE (clip limit 2,0; tile grid 8×8) dan Gaussian Blur (kernel 3×3).
- Evaluasi: Precision, Recall, F1-score, mAP@50, mAP@50:95, IoU, TP, FP, dan FN.

## Hasil Evaluasi Test V2

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,8974 | 0,3861 |
| Recall | 0,2500 | 0,5000 |
| F1-score | 0,3911 | 0,4358 |
| mAP@50 | 0,3295 | 0,3893 |
| mAP@50:95 | 0,2670 | 0,3477 |

Pengujian dilakukan pada empat gambar test dengan total empat objek botol plastik. Hasil Precision, Recall, F1-score, dan mAP pada tabel diperoleh dari evaluasi Ultralytics YOLO.

Evaluasi tambahan menggunakan confidence threshold 0,25 dan ambang IoU 0,5 menghasilkan TP=2, FP=9, FN=2 untuk YOLO Original, serta TP=2, FP=14, FN=2 untuk YOLO + CLAHE Gaussian.

Perbedaan nilai precision dan F1-score antara kedua evaluasi disebabkan oleh penggunaan prosedur dan ambang evaluasi yang berbeda. Karena jumlah data test masih terbatas, hasil belum cukup untuk menyimpulkan performa model secara umum.

## Evaluasi Baseline Klasik dan Ablasi

Selain menggunakan YOLO11n, eksperimen juga dilakukan dengan metode pengolahan citra klasik berupa Grayscale + Otsu, HSV-V + Otsu, dan operasi morfologi.

Pengujian dilakukan pada empat gambar test dengan metrik Intersection over Union (IoU).

| Metode | Rata-rata IoU |
|---|---:|
| Grayscale + Otsu | 0,1852 |
| HSV-V + Otsu | 0,1852 |
| Otsu + Morfologi 3×3 | 0,1852 |
| Otsu + Morfologi 7×7 | 0,1853 |
| Otsu + Morfologi 15×15 | 0,1853 |

**Interpretasi:**

Metode pengolahan citra klasik menghasilkan rata-rata IoU yang relatif rendah. Penambahan operasi morfologi dengan kernel 3×3, 7×7, dan 15×15 tidak memberikan peningkatan berarti dibandingkan Otsu tanpa morfologi.

Hasil ini menunjukkan bahwa variasi ukuran kernel morfologi belum mampu memperbaiki lokalisasi objek secara signifikan pada dataset test yang digunakan.

Perbandingan dengan model YOLO11n perlu mempertimbangkan perbedaan prosedur pemilihan bounding box pada masing-masing evaluasi.

Data lengkap tersedia pada `results/evaluasi/baseline_ablasi_v2.csv`.

## Menjalankan Proyek

Proyek menggunakan Google Colab dan Google Drive. Dataset serta bobot model V2 disimpan di folder `MyDrive/Tubes_PCD`.

### Menjalankan Aplikasi Gradio

1. Buka Google Colab dan buat notebook baru.
2. Jalankan cell instalasi:

```python
%pip install -q -r https://raw.githubusercontent.com/raapstronaut/Tubes-PCD/main/requirements.txt
```

3. Pada cell berikutnya, ambil repository GitHub:

```python
!git clone https://github.com/raapstronaut/Tubes-PCD.git
```

4. Jalankan aplikasi:

```python
%run /content/Tubes-PCD/app/main.py
```

5. Izinkan akses Google Drive jika diminta.
6. Unggah foto, pilih model, atur confidence threshold, lalu jalankan deteksi.

Pastikan folder `Tubes_PCD` tersedia di **My Drive** akun yang digunakan. Jika menggunakan folder yang dibagikan, tambahkan pintasan ke My Drive dengan nama `Tubes_PCD`.

Aplikasi menggunakan confidence threshold awal 0,75. Pengujian dapat dilakukan dengan threshold 0,25 untuk melihat prediksi yang memiliki confidence lebih rendah.

### Menjalankan Eksperimen

Buka `notebooks/Tubes_PCD_YOLO.ipynb` menggunakan Google Colab untuk mempelajari preprocessing, training, evaluasi, dan visualisasi eksperimen.

Bobot model V2 yang sudah tersimpan di Google Drive dapat digunakan tanpa melakukan training ulang.

## Struktur Repository

```text
Tubes-PCD/
├── app/
│   └── main.py
├── src/
│   ├── preprocessing.py
│   └── detection.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_detection.py
├── notebooks/
│   └── Tubes_PCD_YOLO.ipynb
├── results/
│   ├── evaluasi/
│   └── visualisasi/
├── README.md
├── requirements.txt
└── .gitignore
```

## Pengujian Otomatis

Proyek menggunakan Python `unittest` dengan tujuh pengujian otomatis, terdiri dari empat pengujian preprocessing dan tiga pengujian deteksi menggunakan mock model.

Jalankan dari direktori utama repository:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Hasil pengujian di Google Colab: **7 PASS, 0 gagal**.

Pengujian otomatis memeriksa fungsi kode, bukan mengukur akurasi model YOLO.

## Visualisasi Hasil V2

![Perbandingan Metrik](results/visualisasi/perbandingan_metrik_v2.png)

![Perbandingan IoU](results/visualisasi/perbandingan_iou_v2.png)

![Perbandingan Prediksi](results/visualisasi/prediksi_test_v2.png)

## Penyimpanan

Kode dan tabel evaluasi disimpan pada GitHub. Dataset serta bobot model disimpan secara terpisah pada Google Drive proyek.
