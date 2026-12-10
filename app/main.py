from pathlib import Path
import cv2
import gradio as gr
from ultralytics import YOLO

# Aplikasi demo deteksi botol plastik — YOLO11n V2

from google.colab import drive

drive.mount("/content/drive")

lokasi_model = Path("/content/drive/MyDrive/Tubes_PCD/hasil_pcd_v2")

if not lokasi_model.is_dir():
    raise FileNotFoundError(
        f"Folder model tidak ditemukan: {lokasi_model}"
    )

model_demo = {
    "YOLO Original": YOLO(
        str(lokasi_model / "yolo11n_original/weights/best.pt")
    ),
    "YOLO + CLAHE + Gaussian": YOLO(
        str(lokasi_model / "yolo11n_clahe_gaussian/weights/best.pt")
    )
}

def deteksi_botol(gambar, metode, confidence):
    if gambar is None:
        return None, "Silakan unggah gambar terlebih dahulu."

    gambar_bgr = cv2.cvtColor(gambar, cv2.COLOR_RGB2BGR)

    if metode == "YOLO + CLAHE + Gaussian":
        lab = cv2.cvtColor(gambar_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        l = clahe.apply(l)

        gambar_bgr = cv2.cvtColor(
            cv2.merge((l, a, b)),
            cv2.COLOR_LAB2BGR
        )
        gambar_bgr = cv2.GaussianBlur(gambar_bgr, (3, 3), 0)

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

demo = gr.Interface(
    fn=deteksi_botol,
    inputs=[
        gr.Image(type="numpy", label="Unggah Foto"),
        gr.Dropdown(
            choices=list(model_demo),
            value="YOLO + CLAHE + Gaussian",
            label="Pilih Model"
        ),
        gr.Slider(
            minimum=0.1,
            maximum=0.9,
            value=0.75,
            step=0.05,
            label="Confidence Threshold"
        )
    ],
    outputs=[
        gr.Image(label="Hasil Deteksi"),
        gr.Textbox(label="Informasi Deteksi")
    ],
    title="Deteksi Sampah Botol Plastik — Ipan Ganteng",
    description=(
        "Demo deteksi botol plastik menggunakan YOLO11n "
        "pada Dataset V2 (46 gambar)."
    )
)

demo.launch(share=True)
