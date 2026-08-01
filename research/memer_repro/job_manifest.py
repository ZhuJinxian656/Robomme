#!/usr/bin/env python3
"""Atomically record lifecycle evidence for submitted GPU reproduction jobs."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def start_manifest(
    run_dir: Path,
    *,
    stage: str,
    source_commit: str,
    required_gpus: int,
    entrypoint: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = run_dir / "run_manifest.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = {
        "schema_version": 1,
        "stage": stage,
        "status": "running",
        "created_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "run_dir": str(run_dir.resolve()),
        "source_commit": source_commit,
        "required_gpus": required_gpus,
        "entrypoint": entrypoint,
        "exit_code": None,
        "training_performed": False,
        "benchmark_reproduced": False,
    }
    manifest.update(metadata or {})
    manifest["training_performed"] = False
    manifest["benchmark_reproduced"] = False
    manifest["source_commit"] = source_commit
    write_json(path, manifest)
    return manifest


def finish_manifest(
    run_dir: Path,
    *,
    requested_status: str,
    exit_code: int,
    episode_log: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = run_dir / "run_manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("status") != "running":
        raise ValueError(f"job manifest is not running: {manifest.get('status')!r}")
    status = "success" if requested_status == "success" and exit_code == 0 else "failed"
    manifest.update(
        {
            "status": status,
            "requested_status": requested_status,
            "exit_code": exit_code,
            "updated_at_utc": utc_now(),
            "completed_at_utc": utc_now(),
        }
    )
    if episode_log is not None and episode_log.is_file():
        records = [
            json.loads(line)
            for line in episode_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(records) != 1:
            raise ValueError(
                f"expected one episode diagnostic in {episode_log}, found {len(records)}"
            )
        diagnostic = records[0]
        manifest.update(
            {
                "actual_action_count": diagnostic.get("actual_action_count"),
                "wall_clock_duration_sec": diagnostic.get("wall_clock_duration_sec"),
                "episode_status": diagnostic.get("status"),
                "effective_action_limit": diagnostic.get("effective_action_limit"),
                "requested_max_steps": diagnostic.get("requested_max_steps"),
                "step_budget_semantics": diagnostic.get("step_budget_semantics"),
            }
        )
    manifest.update(metadata or {})
    manifest["training_performed"] = False
    manifest["benchmark_reproduced"] = False
    write_json(path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    start = subparsers.add_parser("start")
    start.add_argument("--run-dir", type=Path, required=True)
    start.add_argument("--stage", required=True)
    start.add_argument("--source-commit", required=True)
    start.add_argument("--required-gpus", type=int, required=True)
    start.add_argument("--entrypoint", required=True)
    start.add_argument("--metadata-json", default="{}")
    finish = subparsers.add_parser("finish")
    finish.add_argument("--run-dir", type=Path, required=True)
    finish.add_argument("--status", choices=("success", "failed"), required=True)
    finish.add_argument("--exit-code", type=int, required=True)
    finish.add_argument("--episode-log", type=Path)
    finish.add_argument("--metadata-json", default="{}")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "start":
        if args.required_gpus < 1:
            raise ValueError("required_gpus must be positive")
        metadata = json.loads(args.metadata_json)
        if not isinstance(metadata, dict):
            raise ValueError("metadata-json must decode to an object")
        manifest = start_manifest(
            args.run_dir,
            stage=args.stage,
            source_commit=args.source_commit,
            required_gpus=args.required_gpus,
            entrypoint=args.entrypoint,
            metadata=metadata,
        )
    else:
        metadata = json.loads(args.metadata_json)
        if not isinstance(metadata, dict):
            raise ValueError("metadata-json must decode to an object")
        manifest = finish_manifest(
            args.run_dir,
            requested_status=args.status,
            exit_code=args.exit_code,
            episode_log=args.episode_log,
            metadata=metadata,
        )
    print(json.dumps({"manifest": str(args.run_dir / "run_manifest.json"), "status": manifest["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
