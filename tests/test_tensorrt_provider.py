"""Unit tests for TensorRT Execution Provider options and fallback logic."""

from __future__ import annotations

import os
import tempfile
import unittest

from modules.tensorrt_provider import (
    TRT_PROVIDER_NAME,
    build_providers_with_tensorrt,
    build_tensorrt_provider_options,
    is_tensorrt_available,
)


class TensorRtProviderTests(unittest.TestCase):
    def test_options_configure_cache_and_fp16(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = os.path.join(tmp, "trt_cache")
            name, opts = build_tensorrt_provider_options(cache_dir=cache_dir, fp16=True)
            self.assertEqual(name, TRT_PROVIDER_NAME)
            self.assertTrue(os.path.isdir(cache_dir))
            self.assertTrue(opts["trt_fp16_enable"])
            self.assertTrue(opts["trt_engine_cache_enable"])
            self.assertEqual(opts["trt_engine_cache_path"], cache_dir)
            self.assertTrue(opts["trt_timing_cache_enable"])

    def test_prepends_tensorrt_when_enabled_and_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            providers = build_providers_with_tensorrt(
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                enable_tensorrt=True,
                fp16=True,
                cache_dir=tmp,
                available_providers=[
                    TRT_PROVIDER_NAME,
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            )
            self.assertIsInstance(providers[0], tuple)
            self.assertEqual(providers[0][0], TRT_PROVIDER_NAME)
            self.assertIn("CUDAExecutionProvider", providers)

    def test_falls_back_gracefully_when_unavailable_or_disabled(self) -> None:
        base = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(
            build_providers_with_tensorrt(
                base,
                enable_tensorrt=True,
                available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            base,
        )
        self.assertEqual(
            build_providers_with_tensorrt(
                base,
                enable_tensorrt=False,
                available_providers=[TRT_PROVIDER_NAME, "CUDAExecutionProvider"],
            ),
            base,
        )
        self.assertFalse(is_tensorrt_available(["CPUExecutionProvider"]))
        self.assertTrue(is_tensorrt_available([TRT_PROVIDER_NAME, "CPUExecutionProvider"]))


if __name__ == "__main__":
    unittest.main()
