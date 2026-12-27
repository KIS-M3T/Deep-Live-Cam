# Changelog

All notable changes in the **KIS-M3T/Deep-Live-Cam** fork are documented here.
Upstream baseline: `hacksider/Deep-Live-Cam` (GitHub Edition 2.2, commit `09fea18`).

## [2.3.0-dev] — Milestones 1–5

### Added
- **Milestone 5 — Performance & Packaging**
  - `modules/tensorrt_provider.py` + `--tensorrt` CLI flag with persistent engine/timing cache (`models/.trt_cache/`) and safe CUDA fallback.
  - `modules/gpu_compositor.py` providing fused PyTorch CUDA / OpenCV SIMD uint8 crop compositing.
  - `modules/benchmark_suite.py` and upgraded `benchmark_pipeline.py` with `--synthetic`, `--camera`, `--resolution`, `--json-out`, and `--md-out` (p50/p95/p99 latency + RAM/VRAM stats).
  - `ARCHITECTURE.md`, `CHANGELOG.md`, updated `README.md`, and `.trt_cache/` gitignore entries.
- **Milestone 4 — Next-Gen AI Quality**
  - Pluggable multi-model swapper registry (`modules/processors/frame/swapper/registry.py`) supporting `inswapper_128`, `inswapper_128_fp16`, `hyperswap_256`, and `simswap_512` (`--swapper-model` + UI dropdown).
  - ONNX occlusion / face-parsing masker (`modules/processors/frame/occlusion.py`) for 1-channel occluder/XSeg and 19-class BiSeNet models (`--occlusion-mask` + UI switch).
  - CodeFormer 512×512 ONNX enhancer (`modules/processors/frame/face_enhancer_codeformer.py`, `--codeformer-fidelity`) and shared `enhancer_blend` strength control across all enhancers.
  - Lightweight ONNX-first NSFW classifier (`modules/predicter.py`) moving `opennsfw2` / `keras` to `requirements-optional.txt`.
- **Milestone 3 — Pro Live Features & UX**
  - Optional native virtual camera output via `pyvirtualcam` (`modules/virtual_camera.py`, `requirements-optional.txt`, `--virtual-camera`).
  - Named presets (`modules/presets.py`): *Low Latency 60fps*, *Balanced Stream*, *High Quality Live*, *Cinema Offline* (`--preset` + UI dropdown + custom JSON presets).
  - Real-time color grading & LAB lighting match (`modules/processors/frame/color_grading.py`, `modules/ui_components/grading_card.py`).
  - Live Telemetry HUD (`modules/telemetry.py`, `--telemetry-hud`) with rolling stage timings, RAM/VRAM, accelerator, and `VCAM ON` status.
  - Headless batch CLI & JSON manifest runner (`modules/batch_runner.py`, `--batch-manifest`, `--batch-report`).
- **Milestone 2 — Modular Architecture**
  - Typed thread-safe `AppConfig` / `ConfigStore` (`modules/config.py`) synchronized with `modules/globals.py`.
  - Structured logging (`modules/logging_config.py`) controlled by `--log-level`.
  - Decomposed `face_swapper.py` (1,834 lines) into `modules/processors/frame/swapper/` and `ui.py` (1,831 lines) into `modules/ui_components/` (every module ≤ 420 lines).
- **Milestone 1 — Engineering Foundation**
  - `ROADMAP.md`, `requirements-dev.txt`, GitHub Actions `pytest` matrix workflow (Python 3.10 / 3.11 / 3.12).
  - Unified `select_video_encoder()` / `software_fallback_encoder()` with macOS VideoToolbox support.
  - Unified parameterized GPEN enhancer base (`modules/processors/frame/_gpen_base.py`) with `many_faces`/`map_faces` and live cache support.
  - SHA-256 supply-chain verification helpers (`MODEL_SHA256`, `compute_sha256()`, `verify_model_integrity()`).

### Fixed
- Removed conflicting `opencv-python-headless` co-install from `requirements.txt`, upgraded `insightface>=2.2,<3` (no MSVC build required), and explicitly declared `requests` and `scikit-learn`.
- Fixed FP16 model selection to verify CUDA compute capability and exclude non-Tensor-Core GTX 16xx GPUs (`modules/platform_info.py`).
- Fixed silent `CV_64F` crash in `apply_color_transfer()` caused by `cv2.meanStdDev()` returning `float64` (previously swallowed as a no-op).
- Fixed HEVC hardware encoder fallback in pipe mode to use `libx265` instead of `libx264`.
- Fixed deprecated `--gpu-vendor amd` warning to point to `--execution-provider rocm`.
- Fixed Python 3.10 test compatibility (`TestCase.enterContext()` replaced with `addCleanup`).
- Renamed `mypi.ini` → `mypy.ini` with strict config across newly typed modules.

### Removed
- Dead legacy files: `tkinter_fix.py`, `modules/tkinter_fix.py`, `modules/run.py`, and unimported `modules/processors/frame/face_masking.py`.
