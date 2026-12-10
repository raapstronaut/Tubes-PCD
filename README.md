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

## Menjalankan Proyek

Proyek dijalankan menggunakan Google Colab dan Google Drive.

1. Buka `notebooks/Tubes_PCD_YOLO.ipynb` menggunakan Google Colab.
2. Pastikan folder `Tubes_PCD` yang berisi dataset dan bobot model tersedia pada Google Drive akun yang digunakan.
3. Jika menggunakan folder bersama, tambahkan pintasan folder `Tubes_PCD` ke **Drive Saya** atau sesuaikan path pada notebook.
4. Jalankan cell instalasi dependensi dan konfigurasi dataset.
5. Jalankan cell preprocessing untuk menyiapkan dataset CLAHE + Gaussian.
6. Jalankan cell evaluasi atau demo Gradio menggunakan CPU. Bobot model yang sudah tersedia dapat langsung digunakan tanpa training ulang.

**Catatan:** Untuk menjalankan eksperimen secara penuh, dataset dan bobot model harus dapat diakses melalui path yang sesuai. Demo Gradio menggunakan confidence threshold awal 0,75.

## Penyimpanan

Kode dan tabel evaluasi disimpan pada GitHub. Dataset serta bobot model disimpan secara terpisah pada Google Drive proyek.
