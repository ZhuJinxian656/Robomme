#!/usr/bin/env python3
"""Summarize RoboMME performance traces without third-party dependencies."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                if isinstance(value, dict):
                    records.append(value)
    return records


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(values: Iterable[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "total_sec": 0.0, "mean_sec": None,
                "median_sec": None, "p90_sec": None, "p95_sec": None,
                "max_sec": None}
    return {
        "count": len(finite),
        "total_sec": sum(finite),
        "mean_sec": statistics.fmean(finite),
        "median_sec": statistics.median(finite),
        "p90_sec": percentile(finite, 0.90),
        "p95_sec": percentile(finite, 0.95),
        "max_sec": max(finite),
    }


def describe_metric(values: Iterable[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None,
                "p90": None, "p95": None, "max": None}
    return {
        "count": len(finite),
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "p90": percentile(finite, 0.90),
        "p95": percentile(finite, 0.95),
        "max": max(finite),
    }


def add_exclusive_durations(events: list[dict[str, Any]]) -> None:
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event.get("parent_span_id"):
            children[str(event["parent_span_id"])].append(event)
    for event in events:
        child_total = sum(float(child.get("duration_sec", 0.0))
                          for child in children.get(str(event.get("span_id")), []))
        event["exclusive_duration_sec"] = max(
            0.0, float(event.get("duration_sec", 0.0)) - child_total
        )


def component_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[str(event.get("component", "unknown"))].append(event)
    return {
        component: {
            "inclusive": describe(float(item["duration_sec"]) for item in items),
            "exclusive": describe(float(item["exclusive_duration_sec"])
                                  for item in items),
        }
        for component, items in sorted(grouped.items())
    }


def resource_phase_summary(events: list[dict[str, Any]],
                           resources: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for component in ("startup.qwen_model_load", "episode.qwen_infer",
                      "episode.env_step_and_render"):
        intervals = [(int(event["start_perf_ns"]), int(event["end_perf_ns"]))
                     for event in events if event.get("component") == component]
        selected = [sample for sample in resources
                    if any(start <= int(sample.get("sample_perf_ns", -1)) <= end
                           for start, end in intervals)]
        cpu = [float(sample["system_cpu_utilization_percent"])
               for sample in selected
               if sample.get("system_cpu_utilization_percent") is not None]
        gpu_values: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for sample in selected:
            for gpu in sample.get("gpus", []):
                index = str(gpu.get("gpu_index"))
                for metric in ("utilization_percent", "memory_used_mib",
                               "power_draw_watts", "temperature_celsius"):
                    if gpu.get(metric) is not None:
                        gpu_values[index][metric].append(float(gpu[metric]))
        result[component] = {
            "resource_sample_count": len(selected),
            "system_cpu_utilization_percent": describe_metric(cpu),
            "gpus": {
                index: {metric: {"count": len(values),
                                 "mean": statistics.fmean(values),
                                 "max": max(values)}
                        for metric, values in metrics.items()}
                for index, metrics in sorted(gpu_values.items())
            },
        }
    return result


def high_level_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    def infer_latency(record: dict[str, Any]) -> float | None:
        value = record.get("engine_infer_sec", record.get("qwen_infer_sec"))
        return None if value is None else float(value)

    executed = [record for record in records
                if record.get("qwen_inference_executed", True)
                and infer_latency(record) is not None]
    by_model: dict[str, list[float]] = defaultdict(list)
    by_images: dict[str, list[float]] = defaultdict(list)
    cold: list[float] = []
    warm: list[float] = []
    for record in executed:
        latency = float(infer_latency(record))
        by_model[str(record.get("model_type", "unknown"))].append(latency)
        key = (f"memory={record.get('memory_image_count', 0)},"
               f"recent={record.get('recent_image_count', 0)},"
               f"total={record.get('total_image_count', record.get('image_count', 0))}")
        by_images[key].append(latency)
        target = cold if (record.get("call_label") == "cold"
                          or record.get("high_level_call_index") == 0) else warm
        target.append(latency)
    return {
        "executed_call_count": len(executed),
        "reused_response_count": sum(bool(record.get("reused_last_response"))
                                     for record in records),
        "all_inference_latency": describe(float(infer_latency(record))
                                          for record in executed),
        "cold_inference_latency": describe(cold),
        "warm_inference_latency": describe(warm),
        "by_model": {key: describe(value) for key, value in sorted(by_model.items())},
        "latency_by_image_counts": {
            key: describe(value) for key, value in sorted(by_images.items())
        },
    }


def closed_loop_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [record for record in records
              if record.get("task") is not None and record.get("status") is not None]
    conditions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in usable:
        condition = str(record.get("memer_read_mode")
                        or record.get("method") or "unknown")
        conditions[condition].append(record)
        tasks[str(record["task"])].append(record)

    observed_episodes = {(str(record["task"]), record.get("episode_id")) for record in usable}
    if len(tasks) == 1 and len(observed_episodes) == 1:
        scope = "single-task/single-episode mechanism diagnosis / hypothesis generation"
    else:
        scope = (f"{len(tasks)}-task/{len(observed_episodes)}-episode profiling diagnostic / "
                 "baseline weakness validation")

    def aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
        success = sum(record.get("status") == "success" for record in items)
        unsuccessful = sum(record.get("status") not in {"success", "unknown", "error"}
                           for record in items)
        return {
            "episode_count": len(items),
            "success_count": success,
            "failure_or_timeout_count": unsuccessful,
            "unknown_or_error_count": len(items) - success - unsuccessful,
            "success_rate": success / len(items) if items else None,
            "success_percent": 100.0 * success / len(items) if items else None,
            "episodes": items,
        }
    return {
        "training_performed": False,
        "benchmark_reproduced": False,
        "scope": scope,
        "overall": aggregate(usable),
        "by_condition": {key: aggregate(value)
                         for key, value in sorted(conditions.items())},
        "by_task": {key: aggregate(value) for key, value in sorted(tasks.items())},
    }


def runtime_projection(components: dict[str, Any],
                       closed_loop: dict[str, Any]) -> dict[str, Any]:
    episode_median = components.get("episode.total", {}).get("inclusive", {}).get(
        "median_sec")
    startup_median = components.get("startup.total", {}).get("inclusive", {}).get(
        "median_sec")
    qwen_load = components.get("startup.qwen_model_load", {}).get("inclusive", {}).get(
        "median_sec")
    observed = closed_loop.get("overall", {}).get("episode_count", 0)
    env_total = components.get("episode.env_step_and_render", {}).get(
        "inclusive", {}).get("total_sec", 0.0)
    conditions, episodes = 4, 6 * 3 * 4
    base = {
        "training_performed": False,
        "benchmark_reproduced": False,
        "pilot": {"tasks": 6, "episodes_per_task": 3, "conditions": conditions},
        "future_pilot_launched": False,
        "assumptions": [
            "Uses observed median complete-episode latency.",
            "Cold-start-inclusive assumes a fresh startup for every episode.",
            "Model-reuse assumes one GroundSG server and one startup per condition.",
            "The planning range is not a statistical confidence interval.",
        ],
    }
    if episode_median is None:
        return {**base, "status": "insufficient_measured_episode_data"}
    startup = float(startup_median or 0.0)
    load = float(qwen_load or 0.0)
    cold_seconds = episodes * (float(episode_median) + startup)
    reused_seconds = max(0.0, episodes * float(episode_median)
                         + conditions * startup - (conditions - 1) * load)
    return {
        **base,
        "status": "measured_projection_not_executed",
        "cold_start_inclusive": {
            "wall_clock_sec": cold_seconds,
            "wall_clock_hours": cold_seconds / 3600,
            "projected_gpu_hours_two_gpus": 2 * cold_seconds / 3600,
        },
        "model_reuse": {
            "wall_clock_sec": reused_seconds,
            "wall_clock_hours": reused_seconds / 3600,
            "projected_gpu_hours_two_gpus": 2 * reused_seconds / 3600,
        },
        "uncertainty_range": {"low_wall_clock_sec": 0.8 * reused_seconds,
                              "high_wall_clock_sec": 1.25 * cold_seconds},
        "projected_cpu_render_wall_sec": float(env_total) / max(1, observed) * episodes,
    }


def fmt(value: Any) -> str:
    return "not measured" if value is None else f"{float(value):.3f} s"


def render_markdown(summary: dict[str, Any], projection: dict[str, Any]) -> str:
    components = summary["components"]
    def metric(component: str, name: str = "total_sec") -> Any:
        return components.get(component, {}).get("inclusive", {}).get(name)
    qwen = summary["high_level"]
    resources = summary["resource_phases"]
    env_cpu = resources.get("episode.env_step_and_render", {}).get(
        "system_cpu_utilization_percent", {}).get("mean")
    env_cpu_text = "not measured" if env_cpu is None else f"{float(env_cpu):.1f}%"
    phase_gpu = {
        component: {
            index: metrics.get("utilization_percent", {}).get("mean")
            for index, metrics in resources.get(component, {}).get("gpus", {}).items()
        }
        for component in ("startup.qwen_model_load", "episode.qwen_infer",
                          "episode.env_step_and_render")
    }
    lines = [
        "# RoboMME performance summary", "",
        f"> {summary['scope']}; not a benchmark result.", "",
        "## Total wall-clock breakdown", "",
        f"- Trace envelope: {fmt(summary['trace_envelope_wall_sec'])}.",
        f"- Startup total: {fmt(metric('startup.total'))}.",
        f"- Complete episode total: {fmt(metric('episode.total'))}.",
        f"- Validation total: {fmt(metric('validation.total'))}.",
        "- Totals are inclusive; nested spans must not be added as independent wall time. Exclusive values are in the JSON report.", "",
        "## Startup versus steady-state", "",
        f"- Qwen model loading: {fmt(metric('startup.qwen_model_load'))}.",
        f"- Median complete episode: {fmt(metric('episode.total', 'median_sec'))}.", "",
        "## CPU simulator/render", "",
        f"- env.step/render total: {fmt(metric('episode.env_step_and_render'))}.",
        f"- env.step/render median: {fmt(metric('episode.env_step_and_render', 'median_sec'))}.", "",
        "## GroundSG", "",
        f"- First call: {fmt(summary['groundsg']['first'].get('median_sec'))}.",
        f"- Median warm call: {fmt(summary['groundsg']['warm'].get('median_sec'))}.", "",
        "## Qwen inference and image counts", "",
        f"- First/cold call: {fmt(qwen['cold_inference_latency'].get('median_sec'))}.",
        f"- Median warm call: {fmt(qwen['warm_inference_latency'].get('median_sec'))}.",
        f"- p95: {fmt(qwen['all_inference_latency'].get('p95_sec'))}.",
        "- Memory/recent/total-image latency groups are in timing_summary.json.", "",
        "## Image I/O, video, validation", "",
        f"- PNG writes: {fmt(metric('episode.mem_execution_frame_write'))}.",
        f"- Video encoding: {fmt(metric('episode.video_encode'))}.",
        f"- Video decode: {fmt(metric('validation.video_decode'))}.",
        f"- Hashing: {fmt(metric('validation.hashing'))}.", "",
        "## Resource utilization by phase", "",
        f"- Mean system CPU utilization during env.step/render: {env_cpu_text}.",
        f"- Mean GPU utilization by phase and GPU index: `{phase_gpu}`.",
        "- Phase-aligned sample counts and GPU memory/power/temperature are in `resource_phases`; missing samples are not inferred.", "",
        "## Bottleneck interpretation", "",
        "A startup/render/Qwen/GroundSG/image-I/O/mixed classification must be made only from populated measured totals. This report does not infer one from missing data.", "",
        "## Future 6 × 3 × 4 pilot", "",
        f"- Status: `{projection.get('status')}`.",
        f"- Model-reuse wall time: {fmt(projection.get('model_reuse', {}).get('wall_clock_sec'))}.",
        f"- Cold-start-inclusive wall time: {fmt(projection.get('cold_start_inclusive', {}).get('wall_clock_sec'))}.",
        "- This projection does not launch the pilot.", "",
        "`training_performed=false`; `benchmark_reproduced=false`.",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timing-events", type=Path, action="append", required=True)
    parser.add_argument("--resource-samples", type=Path, action="append", default=[])
    parser.add_argument("--episode-log", type=Path, action="append", default=[])
    parser.add_argument("--high-level-log", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    events = read_jsonl(args.timing_events)
    resources = read_jsonl(args.resource_samples)
    episodes = read_jsonl(args.episode_log)
    high_level = read_jsonl(args.high_level_log)
    add_exclusive_durations(events)
    components = component_summary(events)
    low_level = [event for event in events
                 if event.get("component") == "episode.low_level_infer"]
    first = [float(event["duration_sec"]) for event in low_level
             if event.get("metadata", {}).get("call_label") == "first_after_server_restore"]
    warm = [float(event["duration_sec"]) for event in low_level
            if event.get("metadata", {}).get("call_label") == "warm"]
    envelope = None
    if events:
        envelope = (max(int(event["end_perf_ns"]) for event in events)
                    - min(int(event["start_perf_ns"]) for event in events)) / 1e9
    closed_loop = closed_loop_summary(episodes)
    summary = {
        "schema_version": 1,
        "training_performed": False,
        "benchmark_reproduced": False,
        "scope": closed_loop["scope"],
        "event_count": len(events),
        "resource_sample_count": len(resources),
        "trace_envelope_wall_sec": envelope,
        "components": components,
        "high_level": high_level_summary(high_level),
        "groundsg": {"first": describe(first), "warm": describe(warm)},
        "resource_phases": resource_phase_summary(events, resources),
        "manifests": [json.loads(path.read_text(encoding="utf-8"))
                      for path in args.manifest if path.is_file()],
    }
    projection = runtime_projection(components, closed_loop)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "timing_summary.json": summary,
        "runtime_projection.json": projection,
        "closed_loop_summary.json": closed_loop,
    }
    for name, payload in payloads.items():
        (args.output_dir / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    (args.output_dir / "timing_summary.md").write_text(
        render_markdown(summary, projection), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(args.output_dir), "events": len(events)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
