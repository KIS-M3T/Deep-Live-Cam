"""Headless batch CLI and JSON job manifest runner."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from modules.config import ConfigStore, get_config_store
from modules.presets import apply_preset

MEDIA_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".mp4", ".mkv")


@dataclass
class BatchJob:
    """Single headless processing job specification."""

    source: str
    target: str
    output: str
    preset: Optional[str] = None
    overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchJobResult:
    """Outcome summary for an executed ``BatchJob``."""

    source: str
    target: str
    output: str
    success: bool
    elapsed_s: float
    error: Optional[str] = None


def _parse_job(entry: Any, index: int) -> BatchJob:
    if not isinstance(entry, dict):
        raise ValueError(f"Job at index {index} must be a JSON object")
    for required in ("source", "target", "output"):
        value = entry.get(required)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Job at index {index} missing non-empty '{required}' string")
    preset = entry.get("preset")
    if preset is not None and not isinstance(preset, str):
        raise ValueError(f"Job at index {index} 'preset' must be a string or null")
    overrides = entry.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"Job at index {index} 'overrides' must be a JSON object")
    return BatchJob(
        source=entry["source"],
        target=entry["target"],
        output=entry["output"],
        preset=preset,
        overrides=dict(overrides),
    )


def load_manifest(path: str) -> List[BatchJob]:
    """Load and validate batch jobs from a JSON manifest file."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        raw_jobs = data.get("jobs")
    elif isinstance(data, list):
        raw_jobs = data
    else:
        raise ValueError("Batch manifest must be a JSON array or object with a 'jobs' list")
    if not isinstance(raw_jobs, list):
        raise ValueError("Batch manifest 'jobs' field must be a list")
    return [_parse_job(entry, idx) for idx, entry in enumerate(raw_jobs)]


def discover_directory_jobs(
    source: str,
    target_dir: str,
    output_dir: str,
    *,
    preset: Optional[str] = None,
) -> List[BatchJob]:
    """Create one job per supported media file inside ``target_dir``."""
    if not os.path.isdir(target_dir):
        raise FileNotFoundError(f"Target directory not found: {target_dir}")
    jobs: List[BatchJob] = []
    for name in sorted(os.listdir(target_dir)):
        target_path = os.path.join(target_dir, name)
        if not os.path.isfile(target_path):
            continue
        stem, ext = os.path.splitext(name)
        if ext.lower() not in MEDIA_EXTENSIONS:
            continue
        output_path = os.path.join(output_dir, f"{stem}_swapped{ext}")
        jobs.append(
            BatchJob(source=source, target=target_path, output=output_path, preset=preset)
        )
    return jobs


def run_batch(
    jobs: List[BatchJob],
    *,
    execute_fn: Optional[Callable[[], None]] = None,
    config_store: Optional[ConfigStore] = None,
) -> List[BatchJobResult]:
    """Execute batch jobs sequentially, isolating failures and restoring config."""
    store = get_config_store() if config_store is None else config_store
    if execute_fn is None:
        from modules.core import start as execute_fn

    baseline = store.snapshot()
    results: List[BatchJobResult] = []
    try:
        for job in jobs:
            started = time.monotonic()
            store.apply(baseline)
            try:
                if job.preset is not None:
                    apply_preset(job.preset, store=store)
                store.update(
                    source_path=job.source,
                    target_path=job.target,
                    output_path=job.output,
                    headless=True,
                )
                if job.overrides:
                    store.update(**job.overrides)
                out_dir = os.path.dirname(job.output)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                execute_fn()
                elapsed = time.monotonic() - started
                results.append(
                    BatchJobResult(
                        source=job.source,
                        target=job.target,
                        output=job.output,
                        success=True,
                        elapsed_s=round(elapsed, 4),
                    )
                )
            except Exception as exc:
                elapsed = time.monotonic() - started
                results.append(
                    BatchJobResult(
                        source=job.source,
                        target=job.target,
                        output=job.output,
                        success=False,
                        elapsed_s=round(elapsed, 4),
                        error=str(exc),
                    )
                )
    finally:
        store.apply(baseline)
    return results


def write_batch_report(results: List[BatchJobResult], path: str) -> None:
    """Write a structured JSON summary report of batch job outcomes."""
    succeeded = sum(1 for r in results if r.success)
    payload = {
        "total": len(results),
        "succeeded": succeeded,
        "failed": len(results) - succeeded,
        "results": [asdict(r) for r in results],
    }
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
