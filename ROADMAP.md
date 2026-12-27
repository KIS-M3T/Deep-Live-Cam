# Deep-Live-Cam — Professional Product Roadmap

This roadmap tracks the evolution of the **KIS-M3T/Deep-Live-Cam** fork from the upstream baseline (GitHub Edition 2.2) into a modular, high-FPS, production-grade real-time face swap and video processing suite.

## Status Legend
- `[x]` Completed & verified
- `[ ]` Planned

---

## Milestone 1 — Engineering Foundation, Bug Fixes, Cleanup & Security Hardening
**Goal:** Eliminate technical debt, latent bugs, dependency conflicts, and CI blind spots before architectural refactoring.

- [x] **Workspace & upstream tracking**: Configure `upstream` remote (`hacksider/Deep-Live-Cam`), local Python virtual environment, and dev toolchain (`pytest`, `pytest-cov`, `ruff`, `mypy`).
- [x] **Fix dependency conflict (`requirements.txt`)**: Remove co-installed `opencv-python-headless` alongside `opencv-python` to prevent broken `cv2` installations; upgrade `insightface>=2.2,<3` (pure-Python wheel, no MSVC / headless conflict); explicitly declare `requests>=2.31.0` and `scikit-learn>=1.3.0`; add `requirements-dev.txt`.
- [x] **Fix tooling config**: Rename `mypi.ini` → `mypy.ini` with `python_version = 3.10` and `warn_unused_configs = True`; configure `[tool.pytest.ini_options]` in `pyproject.toml`.
- [x] **CI/CD test execution**: Add `.github/workflows/tests.yml` running `pytest` headless (`QT_QPA_PLATFORM=offscreen`) across Python 3.10 / 3.11 / 3.12; update `python-compile.yml` to drop removed `tkinter_fix.py`.
- [x] **Python 3.10 test compatibility**: Replace Python 3.11+ `TestCase.enterContext()` calls in existing tests with `patcher.start()` + `addCleanup(patcher.stop)`.
- [x] **Remove dead code**: Delete unused `tkinter_fix.py`, `modules/tkinter_fix.py`, `modules/run.py`, and unimported `modules/processors/frame/face_masking.py` (577 lines duplicated in `face_swapper.py`).
- [x] **Fix FP16 Tensor Core gating (`modules/platform_info.py`, `modules/processors/frame/face_swapper.py`)**: Check CUDA compute capability (and exclude non-Tensor-Core GTX 16xx cards) before selecting `inswapper_128_fp16.onnx` to prevent NaN outputs on older GPUs.
- [x] **Fix deprecated CLI warning (`modules/core.py`)**: Point `--gpu-vendor amd` warning to `--execution-provider rocm` instead of `cuda`.
- [x] **Unified hardware video encoding (`modules/utilities.py`, `modules/processors/frame/core.py`)**:
  - Extract single source-of-truth `select_video_encoder()` and `software_fallback_encoder()`.
  - Add macOS hardware encoding (`h264_videotoolbox` / `hevc_videotoolbox`).
  - Fix HEVC hardware fallback to use `libx265` instead of `libx264` in the in-memory pipe pipeline.
- [x] **Unify GPEN enhancers (`modules/processors/frame/_gpen_base.py`)**:
  - Deduplicate `face_enhancer_gpen256.py` and `face_enhancer_gpen512.py` into a shared parameterized base class.
  - Add `many_faces` / `map_faces` support (previously only `detected_faces[0]` was enhanced).
  - Add single-face live temporal caching with current-frame re-alignment matching GFPGAN.
- [x] **Model supply-chain integrity (`modules/model_downloader.py`)**: Add `MODEL_SHA256` registry, `compute_sha256()`, and `verify_model_integrity()` with atomic rejection of corrupted partial downloads.
- [x] **Unit test coverage**: Add focused tests for FP16 capability detection, video encoder selection & fallback, GPEN multi-face & caching, and SHA-256 verification.

**Acceptance Criteria:** `compileall`, `ruff check .`, and full `pytest tests/` suite pass with zero failures; no dead files remain.

---

## Milestone 2 — Modular Architecture Refactoring
**Goal:** Replace global mutable state and monolith modules with typed, testable, cleanly separated components.

- [x] **Typed thread-safe configuration (`modules/config.py`)**: Introduce `AppConfig` and lock-protected `ConfigStore` backed directly by `modules/globals.py` so legacy callers and tests stay synchronized.
- [x] **Decompose `face_swapper.py` (~1,834 lines)** into `modules/processors/frame/swapper/`:
  - `session.py` — ONNX/CUDA graph session lifecycle & provider config
  - `blending.py` — alpha masks, forehead fade, Poisson blend, fast paste-back
  - `masking.py` — mouth mask, landmark face mask, LAB color transfer
  - `async_worker.py` — `AsyncLiveSwapper` single-slot background worker
  - `pipeline.py` — high-level frame/image/video orchestration
  - Keep `modules/processors/frame/face_swapper.py` as a slim compatibility facade (~220 lines).
- [x] **Decompose `ui.py` (~1,831 lines)** into `modules/ui_components/`:
  - `theme.py` — stylesheets, palette, layout constants
  - `persistence.py` — JSON switch-state persistence backed by `ConfigStore`
  - `widgets.py` — reusable controls (`_Switch`, `_Slider`, `_ComboBox`, media panels) and thumbnail helpers
  - `panels.py` — `MainWindow` card builders and status bar
  - `preview_window.py` — still-image and video scrubber preview window
  - `mapper_dialogs.py` — source × target multi-face mapping UI
  - `live_preview.py` — capture/processing/display workers and `WebcamPreviewWindow`
  - `main_window.py` — main window actions and signal wiring
- [x] **Strict typing rollout**: Expand `mypy` coverage with zero errors across newly created/typed modules (`config.py`, `logging_config.py`, `platform_info.py`, `_gpen_base.py`, `_face_blend.py`, `modules/__init__.py`, `ui_components/theme.py`, `ui_components/persistence.py`).
- [x] **Structured logging**: Add `modules/logging_config.py` configured via `--log-level` and wire it into `core.py` and the refactored swapper modules.

**Acceptance Criteria:** No single module exceeds ~450 lines; all existing and new tests pass; UI and CLI behavior remain backwards-compatible.

---

## Milestone 3 — Pro Real-Time Live Features & UX
**Goal:** Deliver studio-ready live streaming, creator controls, and automation capabilities.

- [x] **Native Virtual Camera output (`modules/virtual_camera.py`)**: Optional `pyvirtualcam` integration (OBS Virtual Cam / Unity Capture / `v4l2loopback`) wired into `WebcamPreviewWindow` / `_ProcessingWorker` sending clean frames before HUD overlays, with automatic resize and clean teardown. Listed in `requirements-optional.txt`.
- [x] **Performance & quality presets (`modules/presets.py`)**: Built-in profiles (*Low Latency 60fps*, *Balanced Stream*, *High Quality Live*, *Cinema Offline*) with CLI `--preset`, UI dropdown, matching detection, and custom JSON save/load.
- [x] **Real-time color grading & lighting match (`modules/processors/frame/color_grading.py`)**: Live sliders (`modules/ui_components/grading_card.py`) for brightness, contrast, saturation, temperature, gamma (API), and LAB color match strength, with ROI feathering and identity fast-path. Fixed silent `CV_64F` bug in upstream `apply_color_transfer()`.
- [x] **Telemetry HUD overlay (`modules/telemetry.py`)**: Optional live overlay showing FPS, rolling stage latencies (detect/swap/enhance/total ms), accelerator/precision, cached RAM/VRAM usage, and active virtual camera badge.
- [x] **Headless batch CLI & JSON job runner (`modules/batch_runner.py`)**: Manifest-driven (`--batch-manifest` / `--batch-report`) and directory-discovery batch runner with per-job preset/overrides, failure isolation, config restoration, and JSON summary reports.

**Acceptance Criteria:** Live preview can stream directly to Zoom/Discord/OBS via virtual camera with measurable latency HUD; presets round-trip across restarts.

---

## Milestone 4 — Next-Gen AI Quality
**Goal:** Close the visual quality gap with modern face-swap pipelines.

- [x] **Pluggable multi-model swapper registry (`modules/processors/frame/swapper/registry.py`)**: `BaseFaceSwapper` protocol, `OnnxFaceSwapper`, and `SwapperRegistry` supporting `inswapper_128`, `inswapper_128_fp16`, `hyperswap_256`, and `simswap_512` selectable via CLI (`--swapper-model`) and UI dropdown with safe fallback.
- [x] **ONNX face-parsing / occlusion masking (`modules/processors/frame/occlusion.py`)**: Supports both 1-channel occluder/XSeg models and 19-class BiSeNet CelebAMask-HQ models (preserving hands, glasses, microphones, hair) wired into `fast_paste_back()` / `paste_swapped_face()`.
- [x] **Enhancer quality upgrades (`modules/processors/frame/face_enhancer_codeformer.py`, `_face_blend.py`)**: Added `enhancer_blend` strength slider across GFPGAN, GPEN-256, GPEN-512, and CodeFormer, plus CodeFormer 512×512 ONNX processor with fidelity weight `w` (`--codeformer-fidelity`), multi-face support, and live caching.
- [x] **Lightweight ONNX NSFW filter (`modules/predicter.py`)**: ONNX-first classifier (`models/opennsfw2.onnx`, no TensorFlow/Keras required) with lazy optional legacy `opennsfw2` fallback moved to `requirements-optional.txt`.

**Acceptance Criteria:** Occluded test frames preserve foreground objects cleanly; swappers can be switched without code changes; NSFW check runs without TensorFlow/Keras.

---

## Milestone 5 — Extreme GPU Performance & Production Packaging
**Goal:** Maximize frame rate, minimize end-to-end latency, and ship a polished, well-documented product.

- [x] **`TensorrtExecutionProvider` support (`modules/tensorrt_provider.py`)**: Opt-in TensorRT EP (`--tensorrt`) with persistent engine and timing cache (`models/.trt_cache/`), FP16 gated by Tensor Core capability, and automatic fallback to CUDA EP.
- [x] **GPU-resident compositing helper (`modules/gpu_compositor.py`)**: Fused PyTorch CUDA tensor / OpenCV SIMD uint8 `composite_crop()` and `sharpen_crop()` extracted and wired into `fast_paste_back()`.
- [x] **Reproducible benchmarking suite (`modules/benchmark_suite.py`, `benchmark_pipeline.py`)**: Added deterministic `--synthetic` and `--camera` modes outputting p50/p95/p99 stage latencies, effective FPS, and peak RAM/VRAM as JSON and Markdown tables.
- [x] **Repository slimming policy**: Added `models/.trt_cache/` to `.gitignore` and documented Git LFS / release-asset policy in `ARCHITECTURE.md` (existing upstream `media/*.gif` kept intact to avoid destructive history rewrite).
- [x] **Documentation & packaging**: Added `ARCHITECTURE.md`, `CHANGELOG.md`, and updated `README.md` with fork features and CLI recipes.

**Acceptance Criteria:** Documented benchmark improvements over Milestone 1 baseline; clean single-command setup per hardware target; full documentation complete.
