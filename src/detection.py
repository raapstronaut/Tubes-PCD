from pathlib import Path

import cv2
from ultralytics import YOLO

from src.preprocessing import proses_gambar


def muat_model(lokasi_model):
    lokasi_model = Path(lokasi_model)
    return {
        "YOLO Original": YOLO(
            str(lokasi_model / "yolo11n_original/weights/best.pt")
        ),
        "YOLO + CLAHE + Gaussian": YOLO(
            str(lokasi_model / "yolo11n_clahe_gaussian/weights/best.pt")
        )
    }


def prediksi_botol(gambar, metode, confidence, model_demo):
    if gambar is None:
        return None, "Silakan unggah gambar terlebih dahulu."

    gambar_bgr = cv2.cvtColor(gambar, cv2.COLOR_RGB2BGR)

    if metode == "YOLO + CLAHE + Gaussian":
        gambar_bgr = proses_gambar(gambar_bgr)

    hasil = model_demo[metode].predict(
        source=gambar_bgr,
        imgsz=416,
        conf=confidence,
        iou=0.3,
        device="cpu",
        verbose=False
    )[0]

    gambar_hasil = cv2.cvtColor(
        hasil.plot(), cv2.COLOR_BGR2RGB
    )

    jumlah = len(hasil.boxes)
    informasi = f"Jumlah deteksi botol: {jumlah}"

    return gambar_hasil, informasi
