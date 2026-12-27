"""Unit tests for the pluggable multi-model face swapper registry."""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from modules.processors.frame.swapper.registry import (
    DEFAULT_SWAPPER_REGISTRY,
    OnnxFaceSwapper,
    SwapperModelSpec,
    SwapperRegistry,
)


class _FakeSwapSession:
    def __init__(self, size: int) -> None:
        self._size = size
        self.last_inputs: dict = {}

    def get_inputs(self):
        return [
            SimpleNamespace(name="target", shape=[1, 3, self._size, self._size]),
            SimpleNamespace(name="source", shape=[1, 512]),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="output")]

    def run(self, _outputs, inputs):
        self.last_inputs = inputs
        return [np.full((1, 3, self._size, self._size), 0.5, dtype=np.float32)]


class SwapperRegistryTests(unittest.TestCase):
    def test_builtin_specs_include_high_res_models(self) -> None:
        keys = [s.key for s in DEFAULT_SWAPPER_REGISTRY.list_specs()]
        self.assertIn("inswapper_128", keys)
        self.assertIn("inswapper_128_fp16", keys)
        self.assertIn("hyperswap_256", keys)
        self.assertIn("simswap_512", keys)

    def test_resolve_active_spec_auto_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fp32 = os.path.join(tmp, "inswapper_128.onnx")
            fp16 = os.path.join(tmp, "inswapper_128_fp16.onnx")
            hs256 = os.path.join(tmp, "hyperswap_256.onnx")
            for p in (fp32, fp16):
                with open(p, "wb") as handle:
                    handle.write(b"x")

            spec, path = DEFAULT_SWAPPER_REGISTRY.resolve_active_spec("auto", tmp, use_fp16=True)
            self.assertEqual(spec.key, "inswapper_128_fp16")
            self.assertEqual(path, fp16)

            spec_fp32, path_fp32 = DEFAULT_SWAPPER_REGISTRY.resolve_active_spec("auto", tmp, use_fp16=False)
            self.assertEqual(spec_fp32.key, "inswapper_128")
            self.assertEqual(path_fp32, fp32)

            # Missing requested high-res model falls back cleanly to inswapper_128
            fb_spec, fb_path = DEFAULT_SWAPPER_REGISTRY.resolve_active_spec("hyperswap_256", tmp)
            self.assertEqual(fb_spec.key, "inswapper_128")
            self.assertEqual(fb_path, fp32)

            # Present high-res model resolves directly
            with open(hs256, "wb") as handle:
                handle.write(b"x")
            hs_spec, hs_path = DEFAULT_SWAPPER_REGISTRY.resolve_active_spec("hyperswap_256", tmp)
            self.assertEqual(hs_spec.key, "hyperswap_256")
            self.assertEqual(hs_path, hs256)

    def test_onnx_face_swapper_runs_hyperswap_256_contract(self) -> None:
        spec = SwapperModelSpec(
            key="custom_256",
            label="Custom 256",
            filename="custom_256.onnx",
            input_size=256,
            input_mean=127.5,
            input_std=127.5,
            requires_emap=False,
        )
        registry = SwapperRegistry()
        registry.register(spec)
        self.assertEqual(registry.get("custom_256").input_size, 256)

        session = _FakeSwapSession(256)
        swapper = OnnxFaceSwapper(spec=spec, session=session)
        emb = np.zeros(512, dtype=np.float32)
        emb[0] = 2.0
        source = SimpleNamespace(normed_embedding=emb)
        crop = np.full((256, 256, 3), 128, dtype=np.uint8)

        out = swapper.swap_aligned(source, crop)
        self.assertEqual(out.shape, (256, 256, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertAlmostEqual(float(np.linalg.norm(session.last_inputs["source"])), 1.0, places=5)
        # (0.5 + 1.0) * 127.5 ~= 191
        self.assertEqual(int(out[0, 0, 0]), 191)


if __name__ == "__main__":
    unittest.main()
