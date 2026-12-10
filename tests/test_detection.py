import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.detection import prediksi_botol


class TestDetection(unittest.TestCase):

    def setUp(self):
        self.gambar = np.zeros((100, 150, 3), dtype=np.uint8)

        hasil = MagicMock()
        hasil.boxes.__len__.return_value = 1
        hasil.plot.return_value = self.gambar.copy()

        self.model = MagicMock()
        self.model.predict.return_value = [hasil]

        self.model_demo = {
            "YOLO Original": self.model,
            "YOLO + CLAHE + Gaussian": self.model
        }

    def test_gambar_kosong(self):
        gambar, pesan = prediksi_botol(
            None, "YOLO Original", 0.25, self.model_demo
        )
        self.assertIsNone(gambar)
        self.assertIn("unggah gambar", pesan)
        self.model.predict.assert_not_called()

    def test_deteksi_original(self):
        gambar, pesan = prediksi_botol(
            self.gambar, "YOLO Original", 0.25, self.model_demo
        )
        self.assertEqual(gambar.shape, self.gambar.shape)
        self.assertEqual(pesan, "Jumlah deteksi botol: 1")
        self.model.predict.assert_called_once()

    @patch("src.detection.proses_gambar")
    def test_deteksi_clahe(self, mock_proses):
        mock_proses.return_value = self.gambar.copy()

        _, pesan = prediksi_botol(
            self.gambar,
            "YOLO + CLAHE + Gaussian",
            0.25,
            self.model_demo
        )

        mock_proses.assert_called_once()
        self.assertEqual(pesan, "Jumlah deteksi botol: 1")
        self.model.predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
