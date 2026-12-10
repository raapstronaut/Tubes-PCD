from pathlib import Path
import sys
import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detection import muat_model, prediksi_botol

# Aplikasi demo deteksi botol plastik — YOLO11n V2

from google.colab import drive

drive.mount("/content/drive")

lokasi_model = Path("/content/drive/MyDrive/Tubes_PCD/hasil_pcd_v2")

if not lokasi_model.is_dir():
    raise FileNotFoundError(
        f"Folder model tidak ditemukan: {lokasi_model}"
    )

model_demo = muat_model(lokasi_model)

def deteksi_botol(gambar, metode, confidence):
    return prediksi_botol(gambar, metode, confidence, model_demo)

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
