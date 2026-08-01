#!/usr/bin/env python3
"""Validate one isolated profiled RoboMME method/task/episode condition."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from research.memer_repro.performance_trace import PerformanceTrace  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition-dir", type=Path, required=True)
    parser.add_argument("--timing-events", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--method", choices=("oracle", "qwenvl", "memer"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--high-level-log", type=Path)
    parser.add_argument("--compatibility-regression-gate", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trace = PerformanceTrace(
        args.timing_events,
        run_id=args.run_id,
        method=args.method,
        task=args.task,
        episode_id=args.episode,
    )
    with trace.span("validation.total"):
        diagnostics = read_jsonl(args.condition_dir / "episode.jsonl")
        if len(diagnostics) != 1:
            raise RuntimeError(f"expected one episode diagnostic, found {len(diagnostics)}")
        diagnostic = diagnostics[0]
        if diagnostic.get("training_performed") is not False:
            raise RuntimeError("episode does not explicitly record training_performed=false")
        if diagnostic.get("task") != args.task or int(diagnostic.get("episode_id", -1)) != args.episode:
            raise RuntimeError(f"wrong episode diagnostic: {diagnostic}")
        if diagnostic.get("status") in {None, "unknown", "error"}:
            raise RuntimeError(f"episode infrastructure/API failure: {diagnostic.get('status')}")
        videos = sorted((args.condition_dir / "evaluation").rglob(
            f"{args.task}_ep{args.episode}_*.mp4"
        ))
        if len(videos) != 1:
            raise RuntimeError(f"expected one episode video, found {len(videos)}")
        with trace.span("validation.video_decode", metadata={"video": str(videos[0])}) as span:
            import cv2

            capture = cv2.VideoCapture(str(videos[0]))
            decoded = 0
            try:
                while True:
                    ok, _frame = capture.read()
                    if not ok:
                        break
                    decoded += 1
            finally:
                capture.release()
            if decoded < 2:
                raise RuntimeError(f"video contains too few decoded frames: {decoded}")
            span.metadata["decoded_frames"] = decoded
        high_records = read_jsonl(args.high_level_log) if args.high_level_log else []
        if args.method in {"qwenvl", "memer"} and not high_records:
            raise RuntimeError(f"{args.method} produced no high-level records")
        for record in high_records:
            if record.get("qwen_inference_executed"):
                latency = record.get("engine_infer_sec", record.get("qwen_infer_sec"))
                if latency is None or float(latency) <= 0:
                    raise RuntimeError("real Qwen call lacks a positive measured engine.infer latency")
        if args.compatibility_regression_gate and args.method == "memer":
            failures = [record for record in high_records
                        if record.get("fallback_used") or record.get("parse_status") != "success"]
            if failures:
                raise RuntimeError(f"MemER parser/fallback compatibility regression: {len(failures)} calls")
        hashed = [videos[0], args.condition_dir / "episode.jsonl"]
        if args.high_level_log and args.high_level_log.is_file():
            hashed.append(args.high_level_log)
        with trace.span("validation.hashing"):
            hashes = {str(path): digest(path) for path in hashed}
    result = {
        "schema_version": 1,
        "training_performed": False,
        "benchmark_reproduced": False,
        "task": args.task,
        "episode_id": args.episode,
        "method": args.method,
        "status": diagnostic["status"],
        "actual_action_count": diagnostic["actual_action_count"],
        "wall_clock_duration_sec": diagnostic["wall_clock_duration_sec"],
        "video": str(videos[0]),
        "decoded_video_frames": decoded,
        "high_level_call_count": len(high_records),
        "sha256": hashes,
    }
    (args.condition_dir / "validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
