#!/usr/bin/env python3
"""Best-effort one-second resource sampling for RoboMME GPU jobs."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Any


SCHEMA_VERSION = 1
_STOP = threading.Event()


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, payload.encode("utf-8"))
    finally:
        os.close(descriptor)


def _meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    text = _read_text(Path("/proc/meminfo"))
    if text is None:
        return values
    for line in text.splitlines():
        key, raw = line.split(":", 1)
        fields = raw.split()
        if fields:
            values[key] = int(fields[0]) * 1024
    return values


def _cpu_total_idle() -> tuple[int, int] | None:
    text = _read_text(Path("/proc/stat"))
    if not text:
        return None
    fields = text.splitlines()[0].split()
    if not fields or fields[0] != "cpu":
        return None
    numbers = [int(value) for value in fields[1:]]
    if len(numbers) < 4:
        return None
    return sum(numbers), numbers[3] + (numbers[4] if len(numbers) > 4 else 0)


def _system_cpu_percent(
    previous: tuple[int, int] | None,
    current: tuple[int, int] | None,
) -> float | None:
    if previous is None or current is None:
        return None
    total_delta = current[0] - previous[0]
    idle_delta = current[1] - previous[1]
    if total_delta <= 0:
        return None
    return round(100.0 * (1.0 - idle_delta / total_delta), 3)


def _allowed_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _cgroup_cpu_quota() -> dict[str, Any]:
    v2 = _read_text(Path("/sys/fs/cgroup/cpu.max"))
    if v2:
        quota_text, period_text = v2.split()[:2]
        quota = None if quota_text == "max" else int(quota_text)
        period = int(period_text)
        return {
            "cgroup_version": 2,
            "cpu_quota_us": quota,
            "cpu_period_us": period,
            "cpu_quota_cores": None if quota is None else quota / period,
        }
    quota_text = _read_text(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period_text = _read_text(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    if quota_text and period_text:
        quota_raw = int(quota_text)
        period = int(period_text)
        quota = None if quota_raw < 0 else quota_raw
        return {
            "cgroup_version": 1,
            "cpu_quota_us": quota,
            "cpu_period_us": period,
            "cpu_quota_cores": None if quota is None else quota / period,
        }
    return {
        "cgroup_version": None,
        "cpu_quota_us": None,
        "cpu_period_us": None,
        "cpu_quota_cores": None,
    }


def _resolve_pid(pid: int | None, pid_file: Path | None) -> int | None:
    if pid_file is not None:
        text = _read_text(pid_file)
        if text:
            try:
                return int(text)
            except ValueError:
                return None
    return pid


def _process_stats(pid: int | None) -> dict[str, Any] | None:
    if pid is None:
        return None
    status = _read_text(Path(f"/proc/{pid}/status"))
    stat = _read_text(Path(f"/proc/{pid}/stat"))
    if status is None or stat is None:
        return {"pid": pid, "available": False}
    rss_kib = None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            rss_kib = int(line.split()[1])
            break
    fields = stat.split()
    cpu_ticks = int(fields[13]) + int(fields[14]) if len(fields) > 14 else None
    return {
        "pid": pid,
        "available": True,
        "rss_bytes": None if rss_kib is None else rss_kib * 1024,
        "cpu_ticks": cpu_ticks,
    }


def _gpu_samples() -> tuple[list[dict[str, Any]], str | None]:
    query = (
        "index,name,utilization.gpu,memory.used,power.draw,temperature.gpu"
    )
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return [], f"nvidia-smi: {type(exc).__name__}: {exc}"
    records: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 6:
            continue
        records.append(
            {
                "gpu_index": int(fields[0]),
                "gpu_name": fields[1],
                "utilization_percent": _number(fields[2]),
                "memory_used_mib": _number(fields[3]),
                "power_draw_watts": _number(fields[4]),
                "temperature_celsius": _number(fields[5]),
            }
        )
    return records, None


def _number(value: str) -> float | None:
    if value in {"", "N/A", "[Not Supported]"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def collect_sample(
    *,
    run_id: str,
    policy_pid: int | None,
    evaluator_pid: int | None,
    previous_cpu: tuple[int, int] | None,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    errors: list[str] = []
    current_cpu = _cpu_total_idle()
    memory = _meminfo()
    gpu, gpu_error = _gpu_samples()
    if gpu_error:
        errors.append(gpu_error)
    try:
        load_average = list(os.getloadavg())
    except OSError as exc:
        load_average = []
        errors.append(f"load_average: {exc}")
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "sample_perf_ns": time.perf_counter_ns(),
        "load_average": load_average,
        "allowed_cpu_count": _allowed_cpu_count(),
        **_cgroup_cpu_quota(),
        "system_cpu_utilization_percent": _system_cpu_percent(
            previous_cpu, current_cpu
        ),
        "ram_total_bytes": memory.get("MemTotal"),
        "ram_available_bytes": memory.get("MemAvailable"),
        "policy_process": _process_stats(policy_pid),
        "evaluator_process": _process_stats(evaluator_pid),
        "gpus": gpu,
        "errors": errors,
    }
    return record, current_cpu


def _stop_handler(_signum: int, _frame: Any) -> None:
    _STOP.set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--policy-pid", type=int)
    parser.add_argument("--evaluator-pid", type=int)
    parser.add_argument("--policy-pid-file", type=Path)
    parser.add_argument("--evaluator-pid-file", type=Path)
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.interval_sec <= 0:
        raise ValueError("interval-sec must be positive")
    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)
    previous_cpu = _cpu_total_idle()
    while not _STOP.is_set():
        started = time.perf_counter()
        try:
            sample, previous_cpu = collect_sample(
                run_id=args.run_id,
                policy_pid=_resolve_pid(args.policy_pid, args.policy_pid_file),
                evaluator_pid=_resolve_pid(args.evaluator_pid, args.evaluator_pid_file),
                previous_cpu=previous_cpu,
            )
        except Exception as exc:
            sample = {
                "schema_version": SCHEMA_VERSION,
                "run_id": args.run_id,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "sample_perf_ns": time.perf_counter_ns(),
                "errors": [f"sampler: {type(exc).__name__}: {exc}"],
            }
        _append_jsonl(args.output, sample)
        if args.once:
            break
        _STOP.wait(max(0.0, args.interval_sec - (time.perf_counter() - started)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
