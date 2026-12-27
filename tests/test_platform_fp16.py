"""Unit tests for FP16 Tensor Core GPU capability detection."""

import unittest

from modules.platform_info import supports_fp16_tensor_cores


class Fp16TensorCoreDetectionTests(unittest.TestCase):
    def test_ampere_and_ada_are_supported(self) -> None:
        self.assertTrue(supports_fp16_tensor_cores((8, 9), "NVIDIA GeForce RTX 4080 Laptop GPU"))
        self.assertTrue(supports_fp16_tensor_cores((8, 6), "NVIDIA GeForce RTX 3090"))
        self.assertTrue(supports_fp16_tensor_cores((8, 0), "NVIDIA A100-SXM4-40GB"))

    def test_turing_rtx_is_supported(self) -> None:
        self.assertTrue(supports_fp16_tensor_cores((7, 5), "NVIDIA GeForce RTX 2080 Ti"))
        self.assertTrue(supports_fp16_tensor_cores((7, 5), "Tesla T4"))

    def test_turing_gtx_16xx_is_excluded(self) -> None:
        self.assertFalse(supports_fp16_tensor_cores((7, 5), "NVIDIA GeForce GTX 1660 Ti"))
        self.assertFalse(supports_fp16_tensor_cores((7, 5), "nvidia geforce gtx 1650 super"))

    def test_older_architectures_are_excluded(self) -> None:
        self.assertFalse(supports_fp16_tensor_cores((6, 1), "NVIDIA GeForce GTX 1080"))
        self.assertFalse(supports_fp16_tensor_cores((7, 0), "Tesla V100"))
        self.assertFalse(supports_fp16_tensor_cores(None, None))


if __name__ == "__main__":
    unittest.main()
