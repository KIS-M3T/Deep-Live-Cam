"""Unit tests for headless batch manifest loading, discovery, and execution."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import modules.globals as settings
from modules.batch_runner import (
    BatchJob,
    discover_directory_jobs,
    load_manifest,
    run_batch,
    write_batch_report,
)
from modules.config import get_config_store


class BatchRunnerTests(unittest.TestCase):
    def test_load_manifest_supports_object_and_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "m1.json")
            with open(p1, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "jobs": [
                            {
                                "source": "s.jpg",
                                "target": "t.mp4",
                                "output": "o.mp4",
                                "preset": "cinema_offline",
                            }
                        ]
                    },
                    handle,
                )
            jobs = load_manifest(p1)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].preset, "cinema_offline")

            p2 = os.path.join(tmp, "m2.json")
            with open(p2, "w", encoding="utf-8") as handle:
                json.dump([{"source": "a.png", "target": "b.png", "output": "c.png"}], handle)
            self.assertEqual(len(load_manifest(p2)), 1)

            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump([{"source": "a.png"}], handle)
            with self.assertRaises(ValueError):
                load_manifest(bad)

    def test_discover_directory_jobs_filters_media(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = os.path.join(tmp, "in")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(target_dir)
            for name in ("clip.mp4", "photo.png", "notes.txt"):
                with open(os.path.join(target_dir, name), "wb") as handle:
                    handle.write(b"x")
            jobs = discover_directory_jobs("src.png", target_dir, out_dir, preset="balanced")
            self.assertEqual([os.path.basename(j.target) for j in jobs], ["clip.mp4", "photo.png"])
            self.assertTrue(jobs[0].output.endswith("clip_swapped.mp4"))

    def test_run_batch_isolates_failures_restores_config_and_writes_report(self) -> None:
        store = get_config_store()
        seen: list[tuple] = []

        def fake_exec() -> None:
            seen.append((settings.source_path, settings.target_path, settings.headless, settings.det_size))
            if settings.target_path == "bad.mp4":
                raise RuntimeError("boom")

        with patch.dict(vars(settings)):
            settings.source_path = "orig_src.png"
            settings.det_size = 640
            settings.headless = False
            with tempfile.TemporaryDirectory() as tmp:
                jobs = [
                    BatchJob("s1.png", "good.mp4", os.path.join(tmp, "g.mp4"), preset="low_latency"),
                    BatchJob("s2.png", "bad.mp4", os.path.join(tmp, "b.mp4")),
                ]
                results = run_batch(jobs, execute_fn=fake_exec, config_store=store)
                report_path = os.path.join(tmp, "report.json")
                write_batch_report(results, report_path)
                with open(report_path, "r", encoding="utf-8") as handle:
                    report = json.load(handle)

            self.assertEqual(settings.source_path, "orig_src.png")
            self.assertEqual(settings.det_size, 640)
            self.assertFalse(settings.headless)

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0], ("s1.png", "good.mp4", True, 320))
        self.assertEqual(seen[1], ("s2.png", "bad.mp4", True, 640))
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["succeeded"], 1)
        self.assertEqual(report["failed"], 1)


if __name__ == "__main__":
    unittest.main()
