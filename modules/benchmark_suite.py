"""Reproducible synthetic benchmarking suite with p50/p95/p99 latency stats."""

from __future__ import annotations

import json
import os
import platform as _platform
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
import psutil

from modules.platform_info import accelerator_label
from modules.processors.frame.color_grading import ColorGradingParams, apply_color_grading
from modules.processors.frame.swapper.blending import fast_paste_back
from modules.telemetry import PipelineTelemetry, draw_telemetry_hud


@dataclass
class StageStats:
    """Latency percentiles (milliseconds) for a single pipeline stage."""

    name: str
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


@dataclass
class BenchmarkReport:
    """Structured benchmark output ready for JSON or Markdown export."""

    timestamp: str
    platform: str
    accelerator: str
    resolution: Tuple[int, int]
    frames: int
    effective_fps: float
    peak_ram_mb: float
    peak_vram_mb: Optional[float]
    stages: List[StageStats]


def summarize_samples(name: str, samples_ms: List[float]) -> StageStats:
    """Compute mean/min/max and p50/p95/p99 latency statistics in ms."""
    if not samples_ms:
        return StageStats(name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    return StageStats(
        name=name,
        count=int(arr.size),
        mean_ms=round(float(arr.mean()), 3),
        p50_ms=round(float(np.percentile(arr, 50)), 3),
        p95_ms=round(float(np.percentile(arr, 95)), 3),
        p99_ms=round(float(np.percentile(arr, 99)), 3),
        min_ms=round(float(arr.min()), 3),
        max_ms=round(float(arr.max()), 3),
    )


def _memory_snapshot() -> Tuple[float, Optional[float]]:
    ram_mb = 0.0
    try:
        ram_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    vram_mb: Optional[float] = None
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
    except Exception:
        pass
    return ram_mb, vram_mb


def run_synthetic_benchmark(
    *,
    width: int = 1280,
    height: int = 720,
    frames: int = 60,
    enable_grading: bool = True,
    enable_hud: bool = True,
) -> BenchmarkReport:
    """Benchmark post-inference stages deterministically without camera/weights."""
    rng = np.random.default_rng(42)
    base_frame = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    fake_crop = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    aimg_dummy = np.empty((128, 128, 3), dtype=np.uint8)
    scale = min(width, height) / 384.0
    tx = (width - 128.0 * scale) * 0.5
    ty = (height - 128.0 * scale) * 0.5
    affine = np.array(
        [[1.0 / scale, 0.0, -tx / scale], [0.0, 1.0 / scale, -ty / scale]],
        dtype=np.float32,
    )
    bbox = (
        int(tx),
        int(ty),
        int(tx + 128.0 * scale),
        int(ty + 128.0 * scale),
    )
    grading = ColorGradingParams(brightness=0.05, contrast=1.08, saturation=1.1, temperature=0.1)
    telemetry = PipelineTelemetry(window=30)

    paste_ms: List[float] = []
    grade_ms: List[float] = []
    hud_ms: List[float] = []
    total_ms: List[float] = []
    peak_ram = 0.0
    peak_vram: Optional[float] = None

    for _ in range(max(1, int(frames))):
        frame = base_frame.copy()
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        frame = fast_paste_back(frame, fake_crop, aimg_dummy, affine, use_torch_cuda=False)
        t_paste = (time.perf_counter() - t0) * 1000.0
        paste_ms.append(t_paste)

        t_grade = 0.0
        if enable_grading:
            t0 = time.perf_counter()
            frame = apply_color_grading(frame, grading, roi_bboxes=[bbox])
            t_grade = (time.perf_counter() - t0) * 1000.0
            grade_ms.append(t_grade)

        t_hud = 0.0
        if enable_hud:
            t0 = time.perf_counter()
            snap = telemetry.record_frame(
                swap_ms=t_paste,
                enhance_ms=t_grade,
                total_ms=t_paste + t_grade,
                width=width,
                height=height,
            )
            frame = draw_telemetry_hud(frame, snap)
            t_hud = (time.perf_counter() - t0) * 1000.0
            hud_ms.append(t_hud)

        total_ms.append((time.perf_counter() - t_start) * 1000.0)
        ram, vram = _memory_snapshot()
        peak_ram = max(peak_ram, ram)
        if vram is not None:
            peak_vram = vram if peak_vram is None else max(peak_vram, vram)

    stages = [summarize_samples("fast_paste_back", paste_ms)]
    if enable_grading:
        stages.append(summarize_samples("color_grading", grade_ms))
    if enable_hud:
        stages.append(summarize_samples("telemetry_hud", hud_ms))
    total_stats = summarize_samples("total", total_ms)
    stages.append(total_stats)
    effective_fps = round(1000.0 / total_stats.mean_ms, 2) if total_stats.mean_ms > 0 else 0.0

    return BenchmarkReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        platform=f"{_platform.system()} {_platform.machine()}",
        accelerator=accelerator_label(),
        resolution=(width, height),
        frames=len(total_ms),
        effective_fps=effective_fps,
        peak_ram_mb=round(peak_ram, 2),
        peak_vram_mb=round(peak_vram, 2) if peak_vram is not None else None,
        stages=stages,
    )


def format_markdown_report(report: BenchmarkReport) -> str:
    """Format a ``BenchmarkReport`` as a clean Markdown summary table."""
    lines = [
        f"## Benchmark Report ({report.resolution[0]}x{report.resolution[1]}, {report.frames} frames)",
        "",
        f"- **Platform**: {report.platform}",
        f"- **Accelerator**: {report.accelerator}",
        f"- **Effective FPS**: {report.effective_fps:.2f}",
        f"- **Peak RAM**: {report.peak_ram_mb:.1f} MB",
    ]
    if report.peak_vram_mb is not None:
        lines.append(f"- **Peak VRAM**: {report.peak_vram_mb:.1f} MB")
    lines.extend(
        [
            "",
            "| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Min (ms) | Max (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in report.stages:
        lines.append(
            f"| {s.name} | {s.mean_ms:.3f} | {s.p50_ms:.3f} | {s.p95_ms:.3f} | "
            f"{s.p99_ms:.3f} | {s.min_ms:.3f} | {s.max_ms:.3f} |"
        )
    return "\n".join(lines) + "\n"


def save_benchmark_json(report: BenchmarkReport, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(asdict(report), handle, indent=2)


def save_benchmark_markdown(report: BenchmarkReport, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(format_markdown_report(report))
