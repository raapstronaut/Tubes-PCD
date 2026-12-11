# Dokumentasi Pengujian Tubes PCD

**Kelompok:** Ipan Ganteng  
**Aplikasi:** Deteksi Sampah Botol Plastik Menggunakan YOLO11n

## 1. Pengujian Otomatis

Pengujian otomatis menggunakan Python `unittest` untuk memeriksa fungsi preprocessing dan deteksi.

**Perintah pengujian:**

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Pengujian sebelumnya menghasilkan 7 PASS dan 0 FAILED. Pengujian ulang diperlukan setelah integrasi model terbaru.

| ID | Pengujian | Hasil Sebelumnya |
|---|---|---|
| UT-01 | Ukuran gambar setelah preprocessing | PASS |
| UT-02 | Tipe data hasil preprocessing | PASS |
| UT-03 | Konsistensi hasil preprocessing | PASS |
| UT-04 | Gambar input tidak berubah | PASS |
| UT-05 | Penanganan gambar kosong | PASS |
| UT-06 | Pemanggilan deteksi YOLO Original menggunakan mock | PASS |
| UT-07 | Pemanggilan preprocessing CLAHE dan deteksi menggunakan mock | PASS |

Pengujian ini memeriksa perilaku fungsi, bukan akurasi model YOLO11n.

## 2. Pengujian Aplikasi Gradio

Pengujian fungsional dilakukan menggunakan Google Colab dan aplikasi Gradio dengan dua model YOLO11n yang dilatih pada dataset 50 gambar.

| ID | Skenario | Hasil |
|---|---|---|
| FT-01 | Membuka aplikasi Gradio | PASS |
| FT-02 | Mengunggah gambar botol plastik | PASS |
| FT-03 | Menjalankan YOLO Original | PASS |
| FT-04 | Menjalankan YOLO + CLAHE Gaussian | PASS |
| FT-05 | Menampilkan bounding box dan jumlah deteksi | PASS |
| FT-06 | Mengubah confidence threshold | PASS |
| FT-07 | Menghapus input dan output melalui Clear | PASS |

Pada salah satu foto pengujian dengan satu botol plastik, confidence threshold 0,25 menghasilkan dua prediksi pada YOLO Original dan satu prediksi pada CLAHE + Gaussian.

YOLO Original menampilkan satu bounding box tambahan pada area yang tidak terlihat berisi botol utuh. Sementara itu, CLAHE + Gaussian menghasilkan satu bounding box yang mencakup botol, tetapi lokalisasinya masih cukup lebar.

Saat confidence threshold dinaikkan menjadi 0,75, kedua model menghasilkan nol deteksi. Aplikasi tetap berjalan tanpa error.

Tombol Clear berhasil menghapus gambar masukan, hasil deteksi, dan informasi deteksi.

Seluruh skenario fungsional yang diuji berhasil. Namun, hasil ini tidak berarti seluruh prediksi model sudah akurat.

## 3. Evaluasi Model YOLO11n

### 3.1 Dataset dan Konfigurasi

Dataset terdiri dari 50 gambar botol plastik dengan pembagian 40 gambar training, 5 validation, dan 5 test.

Eksperimen menggunakan dua pendekatan, yaitu YOLO11n Original dan YOLO11n dengan preprocessing CLAHE + Gaussian Blur.

Kedua model menggunakan bobot awal `yolo11n.pt`, ukuran gambar 416, batch size 4, maksimum 30 epoch, patience 10, dan perangkat CPU. Training berhenti pada epoch ke-11 melalui early stopping.

### 3.2 Hasil Validation

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,998 | 1,000 |
| Recall | 0,800 | 0,545 |
| mAP@50 | 0,967 | 0,755 |
| mAP@50:95 | 0,601 | 0,548 |

YOLO Original memiliki hasil validation yang lebih tinggi pada recall, mAP@50, dan mAP@50:95.

### 3.3 Hasil Test

| Metrik | YOLO Original | CLAHE + Gaussian |
|---|---:|---:|
| Precision | 0,9906 | 0,9623 |
| Recall | 0,6000 | 0,8000 |
| mAP@50 | 0,8271 | 0,9120 |
| mAP@50:95 | 0,5218 | 0,5234 |
| Rata-rata IoU | 0,7144 | 0,7143 |

Rata-rata IoU dihitung berdasarkan kecocokan terbaik setiap bounding box ground truth dengan prediksi menggunakan confidence threshold 0,25. Objek yang tidak terdeteksi memperoleh nilai IoU nol.

### 3.4 Analisis Hasil

Pada data test, CLAHE + Gaussian menghasilkan recall dan mAP@50 lebih tinggi. Sementara itu, YOLO Original memiliki precision lebih tinggi serta performa validation yang lebih baik.

Kedua model memenuhi target mAP@50 minimal 0,75 dan rata-rata IoU minimal 0,70 pada data test yang digunakan.

Namun, hasil ini hanya berasal dari lima gambar test sehingga belum dapat digeneralisasikan ke berbagai kondisi lapangan. Data test juga telah digunakan untuk perbandingan eksploratif, sehingga keputusan pemilihan model tidak hanya didasarkan pada hasil tersebut.


## 4. Pengolahan Citra Klasik

Evaluasi metode klasik dilakukan pada 5 gambar test yang sama
dengan pengujian YOLO11n.

Metode yang digunakan adalah Otsu pada grayscale, Otsu pada
kanal V ruang warna HSV, serta operasi morphological closing
dengan kernel 3×3, 7×7, dan 15×15.

| Metode | Rata-rata IoU |
|---|---:|
| Otsu | 0,1775 |
| HSV-V + Otsu | 0,1775 |
| Morfologi 3×3 | 0,1775 |
| Morfologi 7×7 | 0,1775 |
| Morfologi 15×15 | 0,1775 |

Bounding box prediksi diperoleh dari kontur dengan luas terbesar,
kemudian dibandingkan dengan bounding box ground truth.

Kelima metode menghasilkan rata-rata IoU yang sama setelah
pembulatan empat desimal. Hasil ini belum membuktikan bahwa
operasi morfologi tidak memengaruhi mask segmentasi.

Pada dataset test yang digunakan, YOLO11n menghasilkan
rata-rata IoU lebih tinggi dibandingkan metode klasik.

Bukti evaluasi tersedia pada
`results/evaluasi/baseline_ablasi.csv`.


## 5. Bukti Hasil Pengujian

Bukti eksperimen tersedia pada repository:

- `notebooks/Tubes_PCD.ipynb`
- `results/evaluasi/perbandingan_model.csv`
- `results/evaluasi/iou_test_original.csv`
- `results/evaluasi/iou_test_clahe_gaussian.csv`
- `results/visualisasi/perbandingan_model.png`
- `results/evaluasi/baseline_ablasi.csv`
- `results/visualisasi/perbandingan_iou.png`

Bobot model dan dataset disimpan di Google Drive kelompok.

## 6. Kesimpulan

Pelatihan dan evaluasi kedua pendekatan YOLO11n pada dataset 50 gambar telah selesai.

Kedua model memenuhi target numerik mAP@50 dan rata-rata IoU berdasarkan lima gambar test yang digunakan. Akan tetapi, pengujian pada data lebih banyak masih diperlukan untuk menilai kemampuan generalisasi model.

Pekerjaan berikutnya mencakup evaluasi metode klasik pada dataset yang sama, pengujian ulang aplikasi Gradio, dan verifikasi fungsi sistem.
