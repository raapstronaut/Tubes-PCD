#!/usr/bin/env python3
"""
RAMM.py WasteDet 95 — Skrip Ekspor Model YOLOv11n (.pt -> .onnx)
Mengonversi bobot PyTorch YOLOv11n hasil pelatihan dataset botol plastik ITERA
ke format ONNX yang kompatibel dengan ONNX Runtime Web (client-side browser).

Penggunaan:
    pip install ultralytics onnx onnxslim
    python scripts/export_onnx.py

Atau ekspor bobot tertentu:
    python scripts/export_onnx.py --weights models/yolo11n_clahe_gaussian_best.pt --imgsz 640 --opset 12
"""

import argparse
from pathlib import Path
import sys


def export_model(weights_path: Path, imgsz: int = 640, opset: int = 12, simplify: bool = True) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Paket 'ultralytics' belum terpasang.")
        print("        Jalankan: pip install ultralytics onnx onnxslim")
        sys.exit(1)

    if not weights_path.exists():
        raise FileNotFoundError(f"File bobot tidak ditemukan: {weights_path}")

    print(f"[INFO] Memuat model: {weights_path}")
    model = YOLO(str(weights_path))

    print(f"[INFO] Mengekspor ke ONNX (imgsz={imgsz}, opset={opset}, simplify={simplify}, dynamic=False)...")
    exported_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=False,
        half=False,
    )
    out_path = Path(exported_path)
    print(f"[OK]   Berhasil diekspor: {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Ekspor bobot YOLOv11n (.pt) ke format ONNX untuk RAMM.py WasteDet 95"
    )
    parser.add_argument(
        "--weights",
        type=str,
        nargs="*",
        default=None,
        help="Path satu atau beberapa file .pt (default: semua *_best.pt di folder models/)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Resolusi input tetap ONNX (default: 640)")
    parser.add_argument("--opset", type=int, default=12, help="Versi ONNX opset yang ramah browser (default: 12)")
    parser.add_argument("--no-simplify", action="store_true", help="Nonaktifkan penyederhanaan graf ONNX")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    if args.weights:
        targets = [Path(w) for w in args.weights]
    else:
        models_dir = project_root / "models"
        targets = sorted(models_dir.glob("*_best.pt"))
        if not targets:
            print(f"[ERROR] Tidak ditemukan file *_best.pt di {models_dir}")
            sys.exit(1)

    print("=" * 68)
    print("RAMM.py WasteDet 95 — Konversi YOLOv11n (.pt -> .onnx)")
    print("=" * 68)

    for wt in targets:
        export_model(wt, imgsz=args.imgsz, opset=args.opset, simplify=not args.no_simplify)

    print("\n[SELESAI] Unggah file .onnx hasil ekspor melalui panel")
    print("          'Mode Engine & YOLOv11n (.onnx)' di sidebar aplikasi web.")


if __name__ == "__main__":
    main()
