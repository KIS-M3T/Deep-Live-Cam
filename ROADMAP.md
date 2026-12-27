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

- [ ] **Typed thread-safe configuration (`modules/config.py`)**: Introduce `AppConfig` and `RuntimeState` dataclasses with lock-protected updates; keep `modules/globals.py` as a backwards-compatible proxy while migrating callers.
- [ ] **Decompose `face_swapper.py` (~1,830 lines)** into `modules/processors/frame/swapper/`:
  - `session.py` — ONNX/CUDA graph session lifecycle & provider config
  - `blending.py` — alpha masks, forehead fade, mouth mask, Poisson blend, color transfer
  - `async_worker.py` — `AsyncLiveSwapper` single-slot background worker
  - `pipeline.py` — high-level frame/image/video orchestration
  - Keep `modules/processors/frame/face_swapper.py` as a slim compatibility facade.
- [ ] **Decompose `ui.py` (~1,830 lines)** into `modules/ui_components/`:
  - `theme.py` — stylesheets, palette, reusable controls (`_Switch`, `_Slider`, `_ComboBox`)
  - `media_widgets.py` — drag-and-drop media previews, thumbnail rendering
  - `mapper_dialog.py` — source × target multi-face mapping UI
  - `live_preview.py` — capture/processing/display workers and `WebcamPreviewWindow`
  - `main_window.py` — main layout and signal wiring
- [ ] **Strict typing rollout**: Expand `mypy` coverage incrementally over new/refactored modules with zero errors.
- [ ] **Structured logging**: Replace ad-hoc `print()` calls with Python `logging` configured via `--log-level`.

**Acceptance Criteria:** No single module exceeds ~450 lines; all existing and new tests pass; UI and CLI behavior remain backwards-compatible.

---

## Milestone 3 — Pro Real-Time Live Features & UX
**Goal:** Deliver studio-ready live streaming, creator controls, and automation capabilities.

- [ ] **Native Virtual Camera output**: Optional `pyvirtualcam` integration (OBS Virtual Cam / DirectShow / `v4l2loopback`) directly inside `WebcamPreviewWindow` with resolution/FPS negotiation and clean teardown.
- [ ] **Performance & quality presets**: One-click profiles persisted to config — *Low Latency 60fps*, *Balanced*, *Quality*, and *Cinema Offline*.
- [ ] **Real-time color grading & lighting match**: Live sliders for brightness, contrast, gamma, saturation, temperature, and adaptive histogram/LAB color transfer.
- [ ] **Telemetry HUD overlay**: Optional live overlay showing capture FPS, detection ms, swap ms, enhancer ms, render FPS, GPU memory usage, and active execution provider/precision.
- [ ] **Headless batch CLI & JSON job runner**: Process folders of images/videos or manifest jobs non-interactively with structured progress & summary reports.

**Acceptance Criteria:** Live preview can stream directly to Zoom/Discord/OBS via virtual camera with measurable latency HUD; presets round-trip across restarts.

---

## Milestone 4 — Next-Gen AI Quality
**Goal:** Close the visual quality gap with modern face-swap pipelines.

- [ ] **Pluggable multi-model swapper registry**: Define `BaseFaceSwapper` interface supporting `inswapper_128` (FP32/FP16) plus higher-resolution architectures (e.g., HyperSwap 256, SimSwap 512) selectable in UI and CLI.
- [ ] **ONNX face-parsing / occlusion masking**: Integrate a lightweight BiSeNet/XSeg ONNX parser before paste-back so hands, glasses, microphones, hair strands, and collars naturally remain in front of the swapped face.
- [ ] **Enhancer quality upgrades**: Add blend-strength slider for enhancers, adaptive sharpness, and optional CodeFormer ONNX processor with fidelity control.
- [ ] **Lightweight ONNX NSFW filter**: Replace heavy `opennsfw2` + `keras>=3` runtime stack with a compact ONNX classifier, cutting startup time, disk footprint, and VRAM usage.

**Acceptance Criteria:** Occluded test frames preserve foreground objects cleanly; swappers can be switched without code changes; NSFW check runs without TensorFlow/Keras.

---

## Milestone 5 — Extreme GPU Performance & Production Packaging
**Goal:** Maximize frame rate, minimize end-to-end latency, and ship a polished, well-documented product.

- [ ] **`TensorrtExecutionProvider` support**: Add optional TensorRT EP with persistent engine cache (`models/.trt_cache`), FP16 build flags, and automatic fallback to CUDA EP.
- [ ] **GPU-resident pre/post-processing**: Keep affine warping, mask compositing, color transfer, and blending on GPU tensors where available (PyTorch/CUDA) to eliminate CPU↔GPU round-trips at 1080p.
- [ ] **Reproducible benchmarking suite**: Upgrade `benchmark_pipeline.py` to output p50/p95/p99 stage latencies, throughput (FPS), and peak VRAM/RAM as JSON + Markdown tables.
- [ ] **Repository slimming**: Move multi-megabyte demo GIFs out of active git tree (or Git LFS/release assets) where appropriate.
- [ ] **Documentation & packaging**: Add `ARCHITECTURE.md`, `CHANGELOG.md`, updated `README.md` with clear installation profiles (CUDA / DirectML / Apple Silicon / CPU), and polished launchers.

**Acceptance Criteria:** Documented benchmark improvements over Milestone 1 baseline; clean single-command setup per hardware target; full documentation complete.
