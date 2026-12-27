"""Standalone pipeline benchmark — supports deterministic synthetic & live webcam modes.

Examples:
    python benchmark_pipeline.py --synthetic --frames 60 --resolution 1280x720
    python benchmark_pipeline.py --synthetic --json-out bench.json --md-out bench.md
    python benchmark_pipeline.py --camera --frames 200
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from typing import Tuple

import cv2
import numpy as np

from modules import platform_info
from modules.benchmark_suite import (
    format_markdown_report,
    run_synthetic_benchmark,
    save_benchmark_json,
    save_benchmark_markdown,
)


def _parse_resolution(value: str) -> Tuple[int, int]:
    try:
        w_str, h_str = value.lower().split("x", 1)
        w, h = int(w_str), int(h_str)
        if w <= 0 or h <= 0:
            raise ValueError
        return w, h
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid resolution {value!r}; expected WIDTHxHEIGHT (e.g. 1280x720)"
        ) from exc


def _run_camera_benchmark(frames: int, resolution: Tuple[int, int]) -> None:
    if sys.platform == "win32":
        sp = os.path.join(sys.prefix, "Lib", "site-packages")
        torch_lib = os.path.join(sp, "torch", "lib")
        if os.path.isdir(torch_lib):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ["PATH"]

    import insightface
    from insightface.app import FaceAnalysis
    from insightface.app.common import Face as _Face

    from modules.processors.frame.face_swapper import _fast_paste_back

    platform_info.print_banner()
    if platform_info.HAS_CUDA_PROVIDER:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif platform_info.HAS_COREML_PROVIDER:
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    fa = FaceAnalysis(
        name="buffalo_l",
        providers=providers,
        allowed_modules=["detection", "recognition", "landmark_2d_106"],
    )
    fa.prepare(ctx_id=0, det_size=(640, 640))
    swap_model = insightface.model_zoo.get_model("models/inswapper_128.onnx", providers=providers)
    face_size = swap_model.input_size[0]
    aimg_dummy = np.empty((face_size, face_size, 3), dtype=np.uint8)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    cap.set(cv2.CAP_PROP_FPS, 60)
    time.sleep(0.5)

    for _ in range(15):
        cap.read()
    _ret, src_frame = cap.read()
    faces = fa.get(src_frame)
    if not faces:
        print("ERROR: No face detected in warmup frame")
        cap.release()
        sys.exit(1)
    source_face = faces[0]

    capture_queue: queue.Queue = queue.Queue(maxsize=2)
    stop_event = threading.Event()

    def _capture() -> None:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            try:
                capture_queue.put_nowait(frame)
            except queue.Full:
                try:
                    capture_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    capture_queue.put_nowait(frame)
                except queue.Full:
                    pass

    threading.Thread(target=_capture, daemon=True).start()
    cached_face = None
    det_count = 0
    total_ms = []
    for _ in range(frames):
        tt = time.perf_counter()
        try:
            frame = capture_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        det_count += 1
        if det_count % 3 == 0:
            bboxes, kpss = fa.det_model.detect(frame, max_num=0, metric="default")
            if bboxes.shape[0] > 0:
                idx = int(bboxes[:, 0].argmin())
                cached_face = _Face(bbox=bboxes[idx, :4], kps=kpss[idx], det_score=bboxes[idx, 4])
        if cached_face is not None:
            bgr_fake, M = swap_model.get(frame, cached_face, source_face, paste_back=False)
            _fast_paste_back(frame, bgr_fake, aimg_dummy, M)
        total_ms.append((time.perf_counter() - tt) * 1000.0)

    stop_event.set()
    cap.release()
    if total_ms:
        avg = sum(total_ms) / len(total_ms)
        print(f"Camera benchmark ({len(total_ms)} frames): avg={avg:.1f}ms ({1000 / avg:.1f} FPS)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep-Live-Cam pipeline benchmark")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Run deterministic synthetic benchmark")
    mode.add_argument("--camera", action="store_true", help="Run live webcam benchmark")
    parser.add_argument("--frames", type=int, default=60, help="Number of frames to benchmark")
    parser.add_argument("--resolution", type=_parse_resolution, default=(1280, 720), help="WIDTHxHEIGHT")
    parser.add_argument("--no-grading", action="store_true", help="Disable color grading stage")
    parser.add_argument("--no-hud", action="store_true", help="Disable telemetry HUD stage")
    parser.add_argument("--json-out", default=None, help="Optional JSON report output path")
    parser.add_argument("--md-out", default=None, help="Optional Markdown report output path")
    args = parser.parse_args()

    if args.camera:
        _run_camera_benchmark(args.frames, args.resolution)
        return

    report = run_synthetic_benchmark(
        width=args.resolution[0],
        height=args.resolution[1],
        frames=args.frames,
        enable_grading=not args.no_grading,
        enable_hud=not args.no_hud,
    )
    print(format_markdown_report(report))
    if args.json_out:
        save_benchmark_json(report, args.json_out)
    if args.md_out:
        save_benchmark_markdown(report, args.md_out)


if __name__ == "__main__":
    main()
