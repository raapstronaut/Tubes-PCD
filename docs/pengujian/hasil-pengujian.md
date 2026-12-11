# Dokumentasi Pengujian Tubes PCD

**Kelompok:** Ipan Ganteng  
**Aplikasi:** Deteksi Sampah Botol Plastik Menggunakan YOLO11n

## 1. Pengujian Otomatis

Pengujian dilakukan menggunakan Python `unittest` melalui Google Colab.

**Perintah pengujian:**

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

**Hasil:** 7 PASS, 0 FAILED (0,231 detik).

| ID | Pengujian | Hasil |
|---|---|---|
| UT-01 | Ukuran gambar setelah preprocessing | PASS |
| UT-02 | Tipe data hasil preprocessing | PASS |
| UT-03 | Konsistensi hasil preprocessing | PASS |
| UT-04 | Gambar input tidak berubah | PASS |
| UT-05 | Penanganan gambar kosong | PASS |
| UT-06 | Pemanggilan deteksi YOLO Original menggunakan mock | PASS |
| UT-07 | Pemanggilan preprocessing CLAHE dan deteksi menggunakan mock | PASS |

Pengujian otomatis berfokus pada perilaku fungsi preprocessing dan deteksi, bukan mengukur akurasi model.

## 2. Pengujian Aplikasi Gradio

Pengujian dilakukan menggunakan Google Colab dengan kedua bobot model YOLO11n V2.

| ID | Skenario | Hasil |
|---|---|---|
| FT-01 | Memuat kedua model dari Google Drive | PASS |
| FT-02 | Mengunggah dan memproses gambar | PASS |
| FT-03 | Menjalankan YOLO Original | PASS |
| FT-04 | Menjalankan YOLO + CLAHE Gaussian | PASS |
| FT-05 | Mengubah confidence threshold | PASS |
| FT-06 | Menampilkan bounding box dan jumlah deteksi | PASS |

Pada salah satu gambar pengujian, confidence threshold 0,75 menghasilkan nol deteksi pada kedua model. Setelah diturunkan menjadi 0,25, YOLO Original menghasilkan satu prediksi dan YOLO + CLAHE Gaussian menghasilkan tiga prediksi.

Hasil tersebut menunjukkan aplikasi dapat menjalankan inferensi dan menampilkan prediksi, tetapi tidak membuktikan bahwa seluruh bounding box sudah akurat.

## 3. Evaluasi Model V2

Dataset terdiri dari 46 gambar, yaitu 38 train, 4 validation, dan 4 test.

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,8974 | 0,3861 |
| Recall | 0,2500 | 0,5000 |
| F1-score | 0,3911 | 0,4358 |
| mAP@50 | 0,3295 | 0,3893 |
| mAP@50:95 | 0,2670 | 0,3477 |

Evaluasi tambahan pada confidence threshold 0,25 dan IoU minimum 0,5 menghasilkan:

| Model | TP | FP | FN |
|---|---:|---:|---:|
| YOLO Original | 2 | 9 | 2 |
| CLAHE + Gaussian | 2 | 14 | 2 |

Nilai precision dan F1-score pada evaluasi tambahan berbeda dari hasil evaluasi standar Ultralytics karena prosedur dan ambang evaluasinya berbeda.

## 4. Bukti Hasil

Bukti yang tersedia di repository:

- `results/evaluasi/perbandingan_test_v2.csv`
- `results/evaluasi/iou_test_v2.csv`
- `results/evaluasi/tp_fp_fn_v2.csv`
- `results/visualisasi/perbandingan_metrik_v2.png`
- `results/visualisasi/perbandingan_iou_v2.png`
- `results/visualisasi/prediksi_test_v2.png`

## 5. Kesimpulan

Seluruh tujuh unit test dan skenario fungsional Gradio yang telah dicoba berhasil dijalankan.

Namun, model masih memiliki keterbatasan dalam mendeteksi botol pada kondisi tertentu dan menghasilkan false positive. Hasil evaluasi belum dapat digeneralisasikan karena jumlah data test terbatas.

Pengujian mandiri oleh anggota kelompok lain masih perlu dilakukan sebagai verifikasi tambahan.
