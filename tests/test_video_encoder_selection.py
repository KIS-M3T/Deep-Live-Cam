"""Unit tests for unified hardware/software video encoder selection."""

import unittest

from modules.utilities import select_video_encoder, software_fallback_encoder


class VideoEncoderSelectionTests(unittest.TestCase):
    def test_cuda_disk_mode_uses_nvenc_p7_multipass(self) -> None:
        enc, opts, is_hw = select_video_encoder(
            "libx264", 18, ["CUDAExecutionProvider"], pipe_mode=False
        )
        self.assertEqual(enc, "h264_nvenc")
        self.assertTrue(is_hw)
        self.assertIn("p7", opts)
        self.assertIn("-multipass", opts)

    def test_cuda_pipe_mode_uses_nvenc_p4(self) -> None:
        enc, opts, is_hw = select_video_encoder(
            "libx265", 20, ["CUDAExecutionProvider"], pipe_mode=True
        )
        self.assertEqual(enc, "hevc_nvenc")
        self.assertTrue(is_hw)
        self.assertIn("p4", opts)
        self.assertNotIn("-multipass", opts)

    def test_coreml_on_macos_uses_videotoolbox(self) -> None:
        enc_h264, opts_h264, is_hw_h264 = select_video_encoder(
            "libx264", 20, ["CoreMLExecutionProvider"], platform_name="Darwin"
        )
        self.assertEqual(enc_h264, "h264_videotoolbox")
        self.assertTrue(is_hw_h264)
        self.assertIn("-q:v", opts_h264)
        self.assertEqual(opts_h264[opts_h264.index("-q:v") + 1], "70")

        enc_hevc, opts_hevc, is_hw_hevc = select_video_encoder(
            "libx265", 0, ["CoreMLExecutionProvider"], platform_name="Darwin"
        )
        self.assertEqual(enc_hevc, "hevc_videotoolbox")
        self.assertTrue(is_hw_hevc)
        self.assertEqual(opts_hevc[opts_hevc.index("-q:v") + 1], "100")

    def test_coreml_on_non_macos_falls_back_to_software(self) -> None:
        enc, _, is_hw = select_video_encoder(
            "libx264", 20, ["CoreMLExecutionProvider"], platform_name="Linux"
        )
        self.assertEqual(enc, "libx264")
        self.assertFalse(is_hw)

    def test_dml_uses_amf(self) -> None:
        enc, opts, is_hw = select_video_encoder(
            "libx264", 22, ["DmlExecutionProvider"]
        )
        self.assertEqual(enc, "h264_amf")
        self.assertTrue(is_hw)
        self.assertIn("-qp_i", opts)

    def test_cpu_vp9_selection(self) -> None:
        enc, opts, is_hw = select_video_encoder(
            "libvpx-vp9", 28, ["CPUExecutionProvider"]
        )
        self.assertEqual(enc, "libvpx-vp9")
        self.assertFalse(is_hw)
        self.assertIn("-cpu-used", opts)

    def test_software_fallback_matches_codec_family(self) -> None:
        h264_enc, h264_opts = software_fallback_encoder("h264_nvenc", 18)
        self.assertEqual(h264_enc, "libx264")
        self.assertIn("-crf", h264_opts)

        hevc_enc, hevc_opts = software_fallback_encoder("hevc_nvenc", 21)
        self.assertEqual(hevc_enc, "libx265")
        self.assertIn("-x265-params", hevc_opts)

        vt_hevc_enc, _ = software_fallback_encoder("hevc_videotoolbox", 21)
        self.assertEqual(vt_hevc_enc, "libx265")


if __name__ == "__main__":
    unittest.main()
