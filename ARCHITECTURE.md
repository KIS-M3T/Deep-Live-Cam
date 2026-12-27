# Architecture Overview

Deep-Live-Cam (KIS-M3T Edition) separates runtime configuration, AI inference, image compositing, video I/O, and Qt UI into concise, testable modules (each kept under ~450 lines).

## Pipeline Flow

```text
Camera / Video / Image
        │
        ▼
  Face Detection (buffalo_l + LiveFaceTracker optical flow)
        │
        ▼
  Swapper Registry (inswapper_128 / fp16 / hyperswap_256 / simswap_512)
        │
        ├──► Optional Occlusion Mask (XSeg / Occluder / BiSeNet 19-class)
        ├──► Fast Paste-Back (gpu_compositor: CUDA fused or cv2 SIMD uint8)
        ├──► Optional Mouth Mask / Forehead Fade / Poisson Blend
        ├──► Optional LAB Color Match (float32-safe)
        ▼
  Face Enhancers (GFPGAN / GPEN-256 / GPEN-512 / CodeFormer + Blend)
        │
        ▼
  Post-Processing (Sharpness, Color Grading ROI/Full, Temporal Interpolation)
        │
        ├──► Virtual Camera (pyvirtualcam BGR, clean pre-HUD stream)
        ├──► Preview / Live UI (+ optional Telemetry HUD / FPS)
        └──► Video Encoder (NVENC / VideoToolbox / AMF / software fallback)
```

## Module Layout

- **Core & Config**
  - `modules/config.py`: Typed `AppConfig` dataclass + lock-protected `ConfigStore` synchronized directly with `modules/globals.py`.
  - `modules/logging_config.py`: Idempotent structured logger (`deep_live_cam`) controlled via `--log-level`.
  - `modules/platform_info.py`: OS, ONNX providers, CUDA compute capability, Tensor Core FP16 gating (`supports_fp16_tensor_cores()`).
  - `modules/tensorrt_provider.py`: Optional `TensorrtExecutionProvider` builder with persistent engine/timing cache (`models/.trt_cache/`) and safe CUDA fallback.
  - `modules/model_downloader.py`: TLS-verified resumable downloader with byte-size and SHA-256 integrity checks (`MODEL_SHA256`).
  - `modules/predicter.py`: Lightweight ONNX-first NSFW classifier (`models/opennsfw2.onnx`) with optional lazy `opennsfw2` fallback.
- **Swapper Package** (`modules/processors/frame/swapper/`)
  - `registry.py`: `BaseFaceSwapper` protocol, `OnnxFaceSwapper`, and `SwapperRegistry`.
  - `session.py`: ONNX / CUDA-graph session lifecycle and provider tuning.
  - `blending.py`: Feathered alpha templates, forehead fade, Poisson blend, `fast_paste_back`.
  - `masking.py`: Mouth mask, landmark convex-hull mask, float32-safe LAB color transfer.
  - `async_worker.py`: Single-slot non-blocking `AsyncLiveSwapper`.
  - `pipeline.py`: High-level frame/image/video orchestration.
- **Enhancers, Occlusion & Color**
  - `modules/processors/frame/_face_blend.py`: Shared feathered paste helper with `blend` strength control.
  - `modules/processors/frame/_gpen_base.py`: Unified parameterized base for GPEN-256 and GPEN-512 with multi-face and live cache support.
  - `modules/processors/frame/face_enhancer_codeformer.py`: CodeFormer 512×512 ONNX enhancer with fidelity weight `w`.
  - `modules/processors/frame/occlusion.py`: 1-channel occluder/XSeg and 19-class BiSeNet face-parsing masker.
  - `modules/processors/frame/color_grading.py`: Real-time brightness, contrast, gamma LUT, saturation, temperature, and LAB lighting match.
  - `modules/gpu_compositor.py`: Fused CUDA tensor / OpenCV SIMD uint8 crop compositor.
- **Live Pro Features & Automation**
  - `modules/virtual_camera.py`: Optional `pyvirtualcam` output (OBS / Unity Capture / `v4l2loopback`).
  - `modules/presets.py`: Built-in presets (`low_latency`, `balanced`, `quality`, `cinema_offline`) + custom JSON presets.
  - `modules/telemetry.py`: Rolling stage latency tracker and compact HUD renderer.
  - `modules/batch_runner.py`: Headless JSON manifest / directory batch runner with per-job isolation and report export.
  - `modules/benchmark_suite.py` + `benchmark_pipeline.py`: Deterministic synthetic & camera benchmarks with p50/p95/p99 stats.
- **PySide6 UI Package** (`modules/ui_components/`)
  - `theme.py`, `persistence.py`, `widgets.py`, `panels.py`, `grading_card.py`, `preview_window.py`, `mapper_dialogs.py`, `live_preview.py`, `main_window.py`, fronted by `modules/ui.py`.

## Provider Priority & Fallbacks

1. `TensorrtExecutionProvider` (opt-in `--tensorrt`, cached under `models/.trt_cache/`)
2. `CUDAExecutionProvider` (FP16 only when `supports_fp16_tensor_cores()` is True)
3. `ROCMExecutionProvider` / `CoreMLExecutionProvider` / `OpenVINOExecutionProvider` / `DmlExecutionProvider`
4. `CPUExecutionProvider`

Video encoding uses `modules/utilities.select_video_encoder()`: NVENC (CUDA), VideoToolbox (macOS CoreML), AMF (DirectML), with codec-matched software fallbacks (`libx264` / `libx265`).

## Quality Gates

```bash
python -m compileall -q run.py benchmark_pipeline.py modules
ruff check .
QT_QPA_PLATFORM=offscreen pytest tests/ -v
python benchmark_pipeline.py --synthetic --frames 60 --resolution 1280x720
```

## Asset Policy

Upstream demo GIFs under `media/` are preserved as-is to avoid rewriting git history. New large binary assets or model weights should **never** be committed to git (use Git LFS or external release downloads verified via `MODEL_SHA256`).
