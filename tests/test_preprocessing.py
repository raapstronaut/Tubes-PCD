import unittest

import cv2
import numpy as np

from src.preprocessing import proses_gambar


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)
        self.gambar = rng.integers(
            0, 256, (100, 150, 3), dtype=np.uint8
        )

    def test_ukuran_gambar(self):
        hasil = proses_gambar(self.gambar)
        self.assertEqual(hasil.shape, self.gambar.shape)

    def test_tipe_data(self):
        hasil = proses_gambar(self.gambar)
        self.assertEqual(hasil.dtype, np.uint8)

    def test_hasil_konsisten(self):
        hasil_1 = proses_gambar(self.gambar)
        hasil_2 = proses_gambar(self.gambar)
        np.testing.assert_array_equal(hasil_1, hasil_2)

    def test_input_tidak_berubah(self):
        sebelum = self.gambar.copy()
        proses_gambar(self.gambar)
        np.testing.assert_array_equal(self.gambar, sebelum)


if __name__ == "__main__":
    unittest.main()
