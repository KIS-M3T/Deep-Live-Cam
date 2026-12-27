"""Unit tests for the reproducible synthetic benchmarking suite."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from modules.benchmark_suite import (
    format_markdown_report,
    run_synthetic_benchmark,
    save_benchmark_json,
    save_benchmark_markdown,
    summarize_samples,
)


class BenchmarkSuiteTests(unittest.TestCase):
    def test_summarize_samples_computes_percentiles(self) -> None:
        stats = summarize_samples("stage", [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats.count, 5)
        self.assertAlmostEqual(stats.mean_ms, 3.0)
        self.assertAlmostEqual(stats.p50_ms, 3.0)
        self.assertGreaterEqual(stats.p95_ms, stats.p50_ms)
        self.assertGreaterEqual(stats.p99_ms, stats.p95_ms)
        self.assertEqual(summarize_samples("empty", []).count, 0)

    def test_run_synthetic_benchmark_and_export_reports(self) -> None:
        report = run_synthetic_benchmark(width=640, height=360, frames=5)
        self.assertEqual(report.frames, 5)
        self.assertEqual(report.resolution, (640, 360))
        self.assertGreater(report.effective_fps, 0.0)
        names = [s.name for s in report.stages]
        self.assertEqual(names, ["fast_paste_back", "color_grading", "telemetry_hud", "total"])

        md = format_markdown_report(report)
        self.assertIn("| Stage | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) |", md)

        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "bench.json")
            md_path = os.path.join(tmp, "bench.md")
            save_benchmark_json(report, json_path)
            save_benchmark_markdown(report, md_path)
            with open(json_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            self.assertEqual(data["frames"], 5)
            self.assertTrue(os.path.isfile(md_path))


if __name__ == "__main__":
    unittest.main()
