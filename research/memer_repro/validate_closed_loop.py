#!/usr/bin/env python3
"""Validate the ordered ButtonUnmask ep0 Oracle/QwenVL/MemER artifacts."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

import cv2

METHODS = ("oracle", "qwenvl", "memer")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def frame_count(video: Path) -> int:
    capture = cv2.VideoCapture(str(video))
    try:
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--memer-high-level-log", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summaries: list[dict[str, Any]] = []
    for method in METHODS:
        method_dir = args.eval_root / method
        progress_path = method_dir / "progress.json"
        final_path = method_dir / "log.json"
        if not progress_path.is_file() or not final_path.is_file():
            raise FileNotFoundError(f"{method} evaluation outputs are incomplete")
        progress = read_json(progress_path)
        episode_status = progress.get("ButtonUnmask", {}).get("0")
        if episode_status == "error" or episode_status is None:
            raise RuntimeError(
                f"{method} episode did not complete without infrastructure/API error: {episode_status!r}"
            )
        videos = sorted((method_dir / "videos").glob("ButtonUnmask_ep0_*.mp4"))
        if len(videos) != 1:
            raise RuntimeError(f"{method} expected one episode video, found {len(videos)}")
        count = frame_count(videos[0])
        if count < 2:
            raise RuntimeError(f"{method} did not record an executed action: {count} frames")
        diagnostic_path = args.run_dir / f"{method}_episode.jsonl"
        diagnostic_records = [json.loads(line) for line in diagnostic_path.read_text().splitlines() if line.strip()]
        if len(diagnostic_records) != 1:
            raise RuntimeError(f"{method} expected one episode diagnostic, found {len(diagnostic_records)}")
        diagnostic = diagnostic_records[0]
        if (
            diagnostic.get("task") != "ButtonUnmask"
            or diagnostic.get("episode_id") != 0
            or diagnostic.get("action_count", 0) < 1
            or diagnostic.get("status") in {"unknown", "error"}
        ):
            raise RuntimeError(f"{method} invalid episode diagnostic: {diagnostic}")

        summaries.append(
            {
                "method": method,
                "episode_completed": True,
                "task_success": bool(episode_status),
                "action_count": diagnostic["action_count"],
                "episode_status": diagnostic["status"],
                "episode_diagnostic": str(diagnostic_path),
                "video": str(videos[0]),
                "video_frames": count,
                "progress": str(progress_path),
                "final": str(final_path),
            }
        )

    records = [json.loads(line) for line in args.memer_high_level_log.read_text().splitlines() if line.strip()]
    if not records:
        raise RuntimeError("MemER produced no high-level call diagnostics")
    for record in records:
        if record.get("implementation") != "robomme_exact":
            raise RuntimeError("MemER diagnostics contain a non-exact implementation")
        if not isinstance(record.get("memory_before"), list) or not isinstance(record.get("memory_after"), list):
            raise RuntimeError("MemER memory transition is not inspectable")

    summary = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "training_performed": False,
        "task": "ButtonUnmask",
        "episode_id": 0,
        "execution_order": list(METHODS),
        "methods": summaries,
        "memer_high_level_calls": len(records),
        "memer_high_level_log": str(args.memer_high_level_log),
        "benchmark_reproduced": False,
        "scope": "minimal closed-loop reproduction only; not a benchmark score",
    }
    destination = args.run_dir / "closed_loop_summary.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)
    print(json.dumps({"closed_loop_pass": True, "summary": str(destination)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
