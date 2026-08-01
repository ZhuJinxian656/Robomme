#!/usr/bin/env python3
"""Consolidate measured profile, causal, and replay artifacts into reports."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def component(summary: dict[str, Any], name: str, metric: str = "total_sec") -> float | None:
    value = summary.get("components", {}).get(name, {}).get("inclusive", {}).get(metric)
    return None if value is None else float(value)


def fmt(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.3f} s"


def pearson(points: list[tuple[float, float, int]]) -> float | None:
    expanded = [(x, y) for x, y, count in points for _ in range(max(1, count))]
    if len(expanded) < 2 or len({x for x, _ in expanded}) < 2:
        return None
    x_mean = sum(x for x, _ in expanded) / len(expanded)
    y_mean = sum(y for _, y in expanded) / len(expanded)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in expanded)
    x_var = sum((x - x_mean) ** 2 for x, _ in expanded)
    y_var = sum((y - y_mean) ** 2 for _, y in expanded)
    return numerator / math.sqrt(x_var * y_var) if x_var and y_var else None


def latency_image_relation(summary: dict[str, Any]) -> dict[str, Any]:
    groups = summary.get("high_level", {}).get("latency_by_image_counts", {})
    points: list[tuple[float, float, int]] = []
    pattern = re.compile(r"total=(\d+)")
    for key, stats in groups.items():
        match = pattern.search(key)
        if match and stats.get("mean_sec") is not None:
            points.append((float(match.group(1)), float(stats["mean_sec"]), int(stats["count"])))
    return {"groups": groups, "pearson_total_images_vs_latency": pearson(points)}


def dominant_category(summary: dict[str, Any]) -> tuple[str, dict[str, float]]:
    values = {
        "startup": sum(component(summary, name) or 0.0 for name in (
            "startup.resource_audit", "startup.sapien_overlay_check",
            "startup.renderer_native_probe", "startup.renderer_swiftshader_setup",
            "startup.policy_server_restore_to_ready", "startup.qwen_model_load")),
        "CPU render": component(summary, "episode.env_step_and_render") or 0.0,
        "Qwen": component(summary, "episode.qwen_infer") or 0.0,
        "GroundSG": component(summary, "episode.low_level_infer") or 0.0,
        "image I/O": component(summary, "episode.mem_execution_frame_write") or 0.0,
        "video/validation": sum(component(summary, name) or 0.0 for name in (
            "episode.video_encode", "validation.total")),
    }
    ordered = sorted(values.items(), key=lambda item: item[1], reverse=True)
    if not ordered or ordered[0][1] <= 0:
        return "unclassified (insufficient measurements)", values
    if len(ordered) > 1 and ordered[1][1] >= 0.75 * ordered[0][1]:
        return f"mixed: {ordered[0][0]} and {ordered[1][0]}", values
    return f"{ordered[0][0]}-bound in this measured job", values


def performance_report(summary: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    relation = latency_image_relation(summary)
    classification, categories = dominant_category(summary)
    resource = summary.get("resource_phases", {})
    env_gpu = resource.get("episode.env_step_and_render", {}).get("gpus", {}).get("1", {})
    gpu_util = env_gpu.get("utilization_percent", {}).get("mean")
    qwen = summary.get("high_level", {})
    ground = summary.get("groundsg", {})
    values = {
        "trace_envelope": summary.get("trace_envelope_wall_sec"),
        "resource_audit": component(summary, "startup.resource_audit"),
        "renderer_native_probe": component(summary, "startup.renderer_native_probe"),
        "renderer_swiftshader_setup": component(summary, "startup.renderer_swiftshader_setup"),
        "groundsg_restore": component(summary, "startup.policy_server_restore_to_ready"),
        "qwen_load": component(summary, "startup.qwen_model_load"),
        "qwen_infer_total": component(summary, "episode.qwen_infer"),
        "env_total": component(summary, "episode.env_step_and_render"),
        "png_total": component(summary, "episode.mem_execution_frame_write"),
        "video_total": component(summary, "episode.video_encode"),
        "validation_total": component(summary, "validation.total"),
        "first_qwen": qwen.get("cold_inference_latency", {}).get("median_sec"),
        "warm_qwen_median": qwen.get("warm_inference_latency", {}).get("median_sec"),
        "qwen_p95": qwen.get("all_inference_latency", {}).get("p95_sec"),
        "first_groundsg": ground.get("first", {}).get("median_sec"),
        "warm_groundsg_median": ground.get("warm", {}).get("median_sec"),
        "env_median": component(summary, "episode.env_step_and_render", "median_sec"),
        "gpu1_env_utilization_percent": gpu_util,
        "image_latency_correlation": relation["pearson_total_images_vs_latency"],
    }
    gpu_text = (
        "No phase-aligned GPU sample was available."
        if gpu_util is None
        else f"Physical GPU 1 averaged {float(gpu_util):.1f}% utilization during sampled env.step/render spans; this measures whether it was computing or waiting, subject to the one-second sampler resolution."
    )
    lines = [
        "# Performance assessment", "",
        "> Measured mechanism-diagnosis run; not a benchmark result.", "",
        "## Approximately ten-minute job breakdown", "",
        f"- Complete measured trace envelope: {fmt(values['trace_envelope'])}.",
        f"- Resource audit: {fmt(values['resource_audit'])}.",
        f"- Native renderer probe: {fmt(values['renderer_native_probe'])}.",
        f"- SwiftShader setup: {fmt(values['renderer_swiftshader_setup'])}.",
        f"- GroundSG restore-to-ready: {fmt(values['groundsg_restore'])}.",
        f"- Qwen model loads: {fmt(values['qwen_load'])}.",
        f"- Qwen engine.infer: {fmt(values['qwen_infer_total'])}.",
        f"- Environment step/render: {fmt(values['env_total'])}.",
        f"- Execution-frame PNG writes: {fmt(values['png_total'])}.",
        f"- Video encoding: {fmt(values['video_total'])}.",
        f"- Validation: {fmt(values['validation_total'])}.", "",
        "Inclusive nested values above are not summed as independent wall time; exclusive component statistics are retained in timing_summary.json.", "",
        "## GPU 1 during simulator steps", "", gpu_text, "",
        "## Qwen latency versus image count", "",
        f"The measured Pearson association between total image count and grouped mean latency is `{relation['pearson_total_images_vs_latency']}`. Per memory/recent/total image-count groups are preserved in timing_summary.json; no trend is claimed when this value is unavailable or based on too few groups.", "",
        "## First and warm calls", "",
        f"- First Qwen: {fmt(values['first_qwen'])}.",
        f"- Median warm Qwen: {fmt(values['warm_qwen_median'])}.",
        f"- Qwen p95: {fmt(values['qwen_p95'])}.",
        f"- First GroundSG: {fmt(values['first_groundsg'])}.",
        f"- Median warm GroundSG: {fmt(values['warm_groundsg_median'])}.",
        f"- Median env.step/render: {fmt(values['env_median'])}.", "",
        "## Bottleneck classification", "",
        f"The measured classification is **{classification}**. Category totals are `{categories}`. This classification applies only to this exact job and renderer.", "",
        "Uncertainty comes from one-second resource sampling, one episode per condition, cold-cache variation, and inclusive timing nesting.", "",
        "`training_performed=false`; `benchmark_reproduced=false`.",
    ]
    return "\n".join(lines) + "\n", values


def semantic_subgoal(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    without_grounding = re.sub(r"<\s*\d+\s*,\s*\d+\s*>|<bbox>",
                               "<grounding>", value.lower())
    return " ".join(without_grounding.split())


def replay_differences(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in predictions:
        grouped[int(record["high_level_call_index"])][record["condition"]] = record
    semantic: list[int] = []
    transition_timing: list[int] = []
    grounding: list[int] = []
    keyframes: list[int] = []
    previous: dict[str, str | None] = {}
    for index in sorted(grouped):
        conditions = grouped[index]
        full = conditions.get("released_full")
        if not full:
            continue
        full_semantic = semantic_subgoal(full.get("parsed_subgoal"))
        for mode in ("recent_only", "matched_random"):
            other = conditions.get(mode)
            if not other:
                continue
            other_semantic = semantic_subgoal(other.get("parsed_subgoal"))
            if other_semantic != full_semantic:
                full_stayed = previous.get("released_full") == full_semantic
                other_stayed = previous.get(mode) == other_semantic
                if previous and full_stayed != other_stayed:
                    transition_timing.append(index)
                else:
                    semantic.append(index)
            if other.get("parsed_grounded_coordinates") != full.get("parsed_grounded_coordinates"):
                grounding.append(index)
            if other.get("predicted_keyframe_positions") != full.get("predicted_keyframe_positions"):
                keyframes.append(index)
        for mode, record in conditions.items():
            previous[mode] = semantic_subgoal(record.get("parsed_subgoal"))
    return {
        "semantic_subgoal_change_calls": sorted(set(semantic)),
        "subgoal_transition_timing_change_calls": sorted(set(transition_timing)),
        "grounding_coordinate_change_calls": sorted(set(grounding)),
        "keyframe_write_change_calls": sorted(set(keyframes)),
    }


def causal_report(closed: dict[str, Any], replay: dict[str, Any],
                  predictions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    differences = replay_differences(predictions)
    divergence = replay.get("divergence_call_indices", {})
    first = replay.get("first_divergence_call_index", {})
    outcomes = {
        key: {"success_count": value.get("success_count"),
              "episode_count": value.get("episode_count"),
              "success_percent": value.get("success_percent"),
              "episodes": [{"status": item.get("status"),
                            "actions": item.get("actual_action_count")}
                           for item in value.get("episodes", [])]}
        for key, value in closed.get("by_condition", {}).items()
    }
    any_divergence = any(divergence.values())
    evidence = ("a causal effect on this specific fixed trajectory"
                if any_divergence else "implementation validation and a hypothesis, with no detected fixed-trajectory decision effect")
    lines = [
        "# Causal assessment", "",
        "> ButtonUnmask episode 0 only; not a benchmark or general success-rate claim.", "",
        "## Fixed-trajectory decisions", "",
        f"Divergence calls were `{divergence}`; first divergences were `{first}`.", "",
        "## Difference type", "",
        f"- Semantic subgoal changes: `{differences['semantic_subgoal_change_calls']}`.",
        f"- Subgoal-transition timing changes: `{differences['subgoal_transition_timing_change_calls']}`.",
        f"- Grounding-coordinate changes: `{differences['grounding_coordinate_change_calls']}`.",
        f"- Predicted keyframe-write changes: `{differences['keyframe_write_change_calls']}`.",
        "- Fixed replay never evolves a counterfactual trajectory; closed-loop transition timing can further diverge after the first changed output.", "",
        "## Closed-loop outcomes", "",
        f"The independently reset condition outcomes were `{outcomes}`.", "",
        "## Supported conclusion", "",
        f"The evidence supports **{evidence}**. It does not support generalization beyond ButtonUnmask episode 0.", "",
        f"Determinism checks: `{replay.get('determinism_checks')}`.", "",
        "`training_performed=false`; `benchmark_reproduced=false`.",
    ]
    return "\n".join(lines) + "\n", {"outcomes": outcomes, **differences}


def next_decision(perf: dict[str, Any], replay: dict[str, Any],
                  causal_values: dict[str, Any]) -> str:
    divergence = replay.get("divergence_call_indices", {})
    outcomes = causal_values["outcomes"]
    full_recent_same = not divergence.get("released_full_vs_recent_only")
    full = outcomes.get("released_full", {})
    recent = outcomes.get("recent_only", {})
    random = outcomes.get("matched_random", {})
    correlation = perf.get("image_latency_correlation")
    recommendations: list[str] = []
    if full_recent_same:
        recommendations.append("Released-full approximately equaled recent-only on fixed replay: prioritize testing whether MemER writes memory that it does not consume.")
    if (full.get("success_count") or 0) > max(recent.get("success_count") or 0,
                                               random.get("success_count") or 0):
        recommendations.append("Released-full had the stronger closed-loop result: prioritize correct-evidence retrieval and memory validity, treating this as a one-episode hypothesis.")
    if (random.get("success_count") or 0) < (recent.get("success_count") or 0):
        recommendations.append("Matched-random was worse than recent-only: prioritize interference and stale-memory robustness.")
    if correlation is not None and correlation >= 0.5:
        recommendations.append("Qwen latency grew with total image count: prioritize fixed-budget latest-K or retrieval experiments.")
    if (perf.get("env_total") or 0) > max(perf.get("qwen_infer_total") or 0, 0):
        recommendations.append("Environment step/render dominated Qwen inference: prioritize evaluation parallelism and CPU allocation before a large matrix.")
    timing_path = "GroundSG timing was not the largest measured component."
    if perf.get("first_groundsg") and perf.get("env_median") and perf["first_groundsg"] > perf["env_median"]:
        timing_path = "GroundSG remains a major first-call cost; do not misattribute executor limitations to high-level memory."
        recommendations.append(timing_path)
    if not recommendations:
        recommendations.append("Measurements do not trigger a single dominant branch; retain the memory-consumption and renderer hypotheses for the next pilot.")
    lines = ["# Next experiment decision", "",
             "## Conditional recommendation from the measured diagnostic", ""]
    lines.extend(f"- {item}" for item in recommendations)
    lines.extend(["", "## Staged evidence plan", "",
                  "1. Current: one-episode mechanism diagnosis and hypothesis generation.",
                  "2. Next: 6 tasks × 3 episodes to identify stable baseline weaknesses.",
                  "3. Then: 10–20 episodes on the selected weakness for validation.",
                  "4. Finally: complete benchmark and comparison with the new method.", "",
                  "Do not skip directly from this diagnostic to a benchmark-level claim.", ""])
    return "\n".join(lines)


def copy_artifact(source: Path, destination: Path) -> None:
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--compatibility-run", type=Path, required=True)
    parser.add_argument("--causal-run", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.output_root.resolve()
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    compatibility = load(args.compatibility_run / "timing_summary.json")
    closed = load(args.causal_run / "closed_loop_summary.json")
    replay = load(args.replay_dir / "replay_summary.json")
    predictions = jsonl(args.replay_dir / "replay_predictions.jsonl")
    performance_md, performance_values = performance_report(compatibility)
    causal_md, causal_values = causal_report(closed, replay, predictions)
    (reports / "performance_assessment.md").write_text(performance_md, encoding="utf-8")
    (reports / "causal_assessment.md").write_text(causal_md, encoding="utf-8")
    (reports / "next_experiment_decision.md").write_text(
        next_decision(performance_values, replay, causal_values), encoding="utf-8"
    )
    copies = {
        args.compatibility_run / "environment_manifest.json": root / "environment_manifest.json",
        args.compatibility_run / "source_manifest.json": root / "source_manifest.json",
        args.compatibility_run / "resource_manifest.json": root / "resource_manifest.json",
        args.compatibility_run / "timing_summary.json": root / "timing_summary.json",
        args.compatibility_run / "timing_summary.md": root / "timing_summary.md",
        args.compatibility_run / "runtime_projection.json": root / "runtime_projection.json",
        args.causal_run / "closed_loop_summary.json": root / "closed_loop_summary.json",
        args.replay_dir / "replay_predictions.jsonl": root / "replay_predictions.jsonl",
        args.replay_dir / "replay_summary.json": root / "replay_summary.json",
        args.replay_dir / "replay_summary.md": root / "replay_summary.md",
    }
    for source, destination in copies.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        copy_artifact(source, destination)
    readme = f"""# RoboMME MemER profile and causal diagnostic

This directory is a single-task, single-episode mechanism diagnosis and hypothesis-generation result. It is not a benchmark reproduction or a general success-rate comparison.

- Compatibility profile: `{args.compatibility_run.resolve()}`
- Closed-loop causal conditions: `{args.causal_run.resolve()}`
- Fixed-trajectory replay: `{args.replay_dir.resolve()}`
- Reports: `{reports}`

The next evidence stage is 6 tasks × 3 episodes; it was projected but not launched here. A selected weakness should then receive 10–20 episodes before any complete benchmark comparison.

`training_performed=false`; `benchmark_reproduced=false`.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    required = list(copies.values()) + [
        reports / "performance_assessment.md", reports / "causal_assessment.md",
        reports / "next_experiment_decision.md", root / "README.md",
    ]
    manifests = sorted(root.rglob("run_manifest.json"))
    successful_manifests = [path for path in manifests if load(path).get("status") == "success"]
    audit = {
        "schema_version": 1,
        "training_performed": False,
        "benchmark_reproduced": False,
        "scope": "single-task/single-episode causal diagnostic",
        "required_files": {str(path): path.is_file() for path in required},
        "run_manifests": [str(path) for path in manifests],
        "successful_run_manifest_count": len(successful_manifests),
        "all_discovered_runs_successful": len(successful_manifests) == len(manifests) and bool(manifests),
        "future_six_by_three_pilot_launched": False,
    }
    audit["artifacts_complete"] = all(audit["required_files"].values())
    (root / "completion_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"reports": str(reports), "artifacts_complete": audit["artifacts_complete"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
