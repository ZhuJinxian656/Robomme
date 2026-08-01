#!/usr/bin/env python3
"""Low-overhead hierarchical monotonic tracing for RoboMME experiments.

Every completed span is appended as one JSON object. Durations use
``time.perf_counter_ns`` exclusively; UTC timestamps do not participate in
duration calculations.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator
import uuid


SCHEMA_VERSION = 1


def _optional_int(value: str) -> int | None:
    if value.lower() in {"", "none", "null"}:
        return None
    return int(value)


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, payload.encode("utf-8"))
    finally:
        os.close(descriptor)


@dataclass
class Span:
    span_id: str
    component: str
    start_perf_ns: int
    parent_span_id: str | None
    method: str
    task: str | None
    episode_id: int | None
    model_seed: int | None
    action_step: int | None
    high_level_call_index: int | None
    metadata: dict[str, Any] = field(default_factory=dict)


class PerformanceTrace:
    """Append-only hierarchical span recorder."""

    def __init__(
        self,
        output_path: str | Path | None,
        *,
        run_id: str,
        method: str = "",
        task: str | None = None,
        episode_id: int | None = None,
        model_seed: int | None = None,
    ) -> None:
        self.output_path = Path(output_path).expanduser().resolve() if output_path else None
        self.run_id = run_id
        self.method = method
        self.task = task
        self.episode_id = episode_id
        self.model_seed = model_seed
        self._local = threading.local()
        self._write_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.output_path is not None

    def _stack(self) -> list[Span]:
        if not hasattr(self._local, "stack"):
            self._local.stack = []
        return self._local.stack

    @contextmanager
    def span(
        self,
        component: str,
        *,
        method: str | None = None,
        task: str | None = None,
        episode_id: int | None = None,
        model_seed: int | None = None,
        action_step: int | None = None,
        high_level_call_index: int | None = None,
        metadata: dict[str, Any] | None = None,
        parent_span_id: str | None = None,
    ) -> Iterator[Span]:
        stack = self._stack()
        if parent_span_id is None and stack:
            parent_span_id = stack[-1].span_id
        active = Span(
            span_id=uuid.uuid4().hex,
            component=component,
            start_perf_ns=time.perf_counter_ns(),
            parent_span_id=parent_span_id,
            method=self.method if method is None else method,
            task=self.task if task is None else task,
            episode_id=self.episode_id if episode_id is None else episode_id,
            model_seed=self.model_seed if model_seed is None else model_seed,
            action_step=action_step,
            high_level_call_index=high_level_call_index,
            metadata=dict(metadata or {}),
        )
        stack.append(active)
        try:
            yield active
        except BaseException as exc:
            active.metadata.setdefault("exception", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            end_perf_ns = time.perf_counter_ns()
            popped = stack.pop()
            if popped is not active:
                raise RuntimeError("performance trace span stack is corrupted")
            self.record_completed(active, end_perf_ns=end_perf_ns)

    def record_completed(self, span: Span, *, end_perf_ns: int) -> dict[str, Any]:
        if end_perf_ns < span.start_perf_ns:
            raise ValueError("end_perf_ns precedes start_perf_ns")
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "span_id": span.span_id,
            "parent_span_id": span.parent_span_id,
            "component": span.component,
            "method": span.method,
            "task": span.task,
            "episode_id": span.episode_id,
            "model_seed": span.model_seed,
            "action_step": span.action_step,
            "high_level_call_index": span.high_level_call_index,
            "start_perf_ns": span.start_perf_ns,
            "end_perf_ns": end_perf_ns,
            "duration_sec": (end_perf_ns - span.start_perf_ns) / 1_000_000_000,
            "metadata": span.metadata,
        }
        if self.output_path is not None:
            with self._write_lock:
                _write_jsonl(self.output_path, record)
        return record


def _parse_metadata(value: str) -> dict[str, Any]:
    if not value:
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("metadata JSON must be an object")
    return parsed


def _token_payload(args: argparse.Namespace) -> dict[str, Any]:
    parent_span_id = None
    if args.parent_token:
        parent_span_id = json.loads(args.parent_token.read_text())["span_id"]
    return {
        "schema_version": SCHEMA_VERSION,
        "events": str(args.events.resolve()),
        "run_id": args.run_id,
        "span_id": uuid.uuid4().hex,
        "parent_span_id": parent_span_id,
        "component": args.component,
        "method": args.method,
        "task": args.task or None,
        "episode_id": args.episode_id,
        "model_seed": args.model_seed,
        "action_step": args.action_step,
        "high_level_call_index": args.high_level_call_index,
        "start_perf_ns": time.perf_counter_ns(),
        "metadata": _parse_metadata(args.metadata_json),
    }


def _begin(args: argparse.Namespace) -> int:
    payload = _token_payload(args)
    args.token.parent.mkdir(parents=True, exist_ok=True)
    args.token.write_text(json.dumps(payload, sort_keys=True) + "\n")
    print(payload["span_id"])
    return 0


def _finish(args: argparse.Namespace) -> int:
    payload = json.loads(args.token.read_text())
    metadata = dict(payload.pop("metadata", {}))
    metadata.update(_parse_metadata(args.metadata_json))
    start_perf_ns = int(payload.pop("start_perf_ns"))
    events = Path(payload.pop("events"))
    end_perf_ns = time.perf_counter_ns()
    record = {
        **payload,
        "start_perf_ns": start_perf_ns,
        "end_perf_ns": end_perf_ns,
        "duration_sec": (end_perf_ns - start_perf_ns) / 1_000_000_000,
        "metadata": metadata,
    }
    _write_jsonl(events, record)
    args.token.unlink()
    print(json.dumps({"component": record["component"], "duration_sec": record["duration_sec"]}))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    begin = subparsers.add_parser("begin")
    begin.add_argument("--events", type=Path, required=True)
    begin.add_argument("--token", type=Path, required=True)
    begin.add_argument("--run-id", required=True)
    begin.add_argument("--component", required=True)
    begin.add_argument("--method", default="")
    begin.add_argument("--task", default="")
    begin.add_argument("--episode-id", type=_optional_int, default=None)
    begin.add_argument("--model-seed", type=_optional_int, default=None)
    begin.add_argument("--action-step", type=_optional_int, default=None)
    begin.add_argument("--high-level-call-index", type=_optional_int, default=None)
    begin.add_argument("--parent-token", type=Path)
    begin.add_argument("--metadata-json", default="")
    finish = subparsers.add_parser("finish")
    finish.add_argument("--token", type=Path, required=True)
    finish.add_argument("--metadata-json", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return _begin(args) if args.command == "begin" else _finish(args)


if __name__ == "__main__":
    raise SystemExit(main())
