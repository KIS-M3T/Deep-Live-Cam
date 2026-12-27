"""Unit tests for model SHA-256 supply-chain integrity verification."""

import hashlib
import os
import tempfile
import unittest
from unittest.mock import patch

from modules import model_downloader


class _FakeHeaders:
    def __init__(self, values: dict) -> None:
        self._values = values

    def get(self, key: str, default=None):
        return self._values.get(key, default)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.headers = _FakeHeaders({"Content-Length": str(len(payload))})
        self._payload = payload
        self.status = 200

    def read(self, size: int = -1) -> bytes:
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


class ModelIntegrityTests(unittest.TestCase):
    def test_compute_sha256_matches_hashlib(self) -> None:
        payload = b"deterministic-model-bytes"
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.onnx")
            with open(path, "wb") as handle:
                handle.write(payload)
            self.assertEqual(model_downloader.compute_sha256(path), expected)

    def test_verify_model_integrity_checks_size_and_sha256(self) -> None:
        payload = b"valid-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "valid.onnx")
            with open(path, "wb") as handle:
                handle.write(payload)

            with patch.dict(model_downloader.MODEL_SIZES, {"valid.onnx": len(payload)}), \
                 patch.dict(model_downloader.MODEL_SHA256, {"valid.onnx": digest.upper()}):
                self.assertTrue(model_downloader.verify_model_integrity("valid.onnx", path))

            with patch.dict(model_downloader.MODEL_SIZES, {"valid.onnx": len(payload) + 1}):
                self.assertFalse(model_downloader.verify_model_integrity("valid.onnx", path))

            with patch.dict(model_downloader.MODEL_SHA256, {"valid.onnx": "0" * 64}):
                self.assertFalse(model_downloader.verify_model_integrity("valid.onnx", path))

    def test_download_discards_sha256_mismatch(self) -> None:
        payload = b"tampered-model"
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "x.onnx")
            with patch.dict(model_downloader.MODEL_SHA256, {"x.onnx": "f" * 64}), \
                 patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
                ok = model_downloader._download("x.onnx", "https://example.com/x.onnx", target, None)
            self.assertFalse(ok)
            self.assertFalse(os.path.exists(target))
            self.assertFalse(os.path.exists(target + ".part"))

    def test_ensure_model_redownloads_corrupted_cached_file(self) -> None:
        good_payload = b"authentic-model"
        good_digest = hashlib.sha256(good_payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "m.onnx")
            with open(target, "wb") as handle:
                handle.write(b"corrupt")

            with patch.dict(model_downloader.MODEL_SIZES, {"m.onnx": len(good_payload)}), \
                 patch.dict(model_downloader.MODEL_SHA256, {"m.onnx": good_digest}), \
                 patch("urllib.request.urlopen", return_value=_FakeResponse(good_payload)):
                result = model_downloader.ensure_model("m.onnx", quiet=True, dest_dir=tmp)

            self.assertEqual(result, target)
            with open(target, "rb") as handle:
                self.assertEqual(handle.read(), good_payload)


if __name__ == "__main__":
    unittest.main()
