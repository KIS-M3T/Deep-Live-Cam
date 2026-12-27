"""Structural tests verifying modular decomposition and facade compatibility."""

from __future__ import annotations

import os
import unittest

from modules import ui
from modules.processors.frame import face_swapper

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULAR_FILES = (
    "modules/config.py",
    "modules/logging_config.py",
    "modules/globals.py",
    "modules/processors/frame/face_swapper.py",
    "modules/processors/frame/swapper/__init__.py",
    "modules/processors/frame/swapper/session.py",
    "modules/processors/frame/swapper/blending.py",
    "modules/processors/frame/swapper/masking.py",
    "modules/processors/frame/swapper/async_worker.py",
    "modules/processors/frame/swapper/pipeline.py",
    "modules/ui.py",
    "modules/ui_components/__init__.py",
    "modules/ui_components/theme.py",
    "modules/ui_components/persistence.py",
    "modules/ui_components/widgets.py",
    "modules/ui_components/preview_window.py",
    "modules/ui_components/live_preview.py",
    "modules/ui_components/mapper_dialogs.py",
    "modules/ui_components/panels.py",
    "modules/ui_components/grading_card.py",
    "modules/ui_components/main_window.py",
    "modules/virtual_camera.py",
    "modules/presets.py",
    "modules/telemetry.py",
    "modules/batch_runner.py",
    "modules/predicter.py",
    "modules/tensorrt_provider.py",
    "modules/gpu_compositor.py",
    "modules/benchmark_suite.py",
    "modules/processors/frame/color_grading.py",
    "modules/processors/frame/occlusion.py",
    "modules/processors/frame/face_enhancer_codeformer.py",
    "modules/processors/frame/swapper/registry.py",
)


class ModularArchitectureTests(unittest.TestCase):
    def test_refactored_modules_stay_concise(self) -> None:
        max_lines = 480
        for rel_path in MODULAR_FILES:
            full_path = os.path.join(REPO_ROOT, rel_path)
            with open(full_path, "r", encoding="utf-8") as handle:
                line_count = sum(1 for _ in handle)
            with self.subTest(module=rel_path, lines=line_count):
                self.assertLessEqual(
                    line_count,
                    max_lines,
                    f"{rel_path} has {line_count} lines (limit {max_lines})",
                )

    def test_face_swapper_facade_exports_expected_symbols(self) -> None:
        for attr in (
            "NAME",
            "FACE_SWAPPER",
            "PREVIOUS_FRAME_RESULT",
            "AsyncLiveSwapper",
            "_CudaGraphSessionAdapter",
            "_swap_aligned_face",
            "_forehead_gradient",
            "_fade_forehead",
            "_get_soft_alpha",
            "_apply_poisson_blend",
            "get_face_swapper",
            "swap_face",
            "paste_swapped_face",
            "apply_post_processing",
            "process_frame",
            "process_frame_v2",
            "process_frames",
            "process_image",
            "process_video",
            "create_lower_mouth_mask",
            "draw_mouth_mask_visualization",
            "apply_mouth_area",
            "create_face_mask",
            "apply_color_transfer",
        ):
            self.assertTrue(hasattr(face_swapper, attr), f"missing face_swapper.{attr}")

    def test_ui_facade_exports_expected_symbols(self) -> None:
        for attr in (
            "QSS",
            "MainWindow",
            "PreviewWindow",
            "WebcamPreviewWindow",
            "_CaptureWorker",
            "_ProcessingWorker",
            "MapperDialog",
            "LiveMapperDialog",
            "save_switch_states",
            "load_switch_states",
            "fit_image_to_size",
            "_bgr_to_qpixmap",
            "_pil_to_qpixmap",
            "render_image_preview",
            "render_video_preview",
            "update_status",
            "check_and_ignore_nsfw",
            "get_available_cameras",
            "init",
        ):
            self.assertTrue(hasattr(ui, attr), f"missing ui.{attr}")


if __name__ == "__main__":
    unittest.main()
