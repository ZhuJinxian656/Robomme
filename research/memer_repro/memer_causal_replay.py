#!/usr/bin/env python3
"""Fixed-trajectory causal replay for RoboMME MemER read interventions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BOX_PATTERN = re.compile(r"<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>")
FRAME_PATTERN = re.compile(r"step_(\d+)_image\.png$")
MEMER_READ_MODES = ("released_full", "recent_only", "matched_random")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            records.append(value)
    return records


def frame_index(path: str | Path) -> int:
    match = FRAME_PATTERN.search(str(path))
    if match is None:
        raise ValueError(f"not a retained execution frame: {path}")
    return int(match.group(1))


def normalize_text(value: str | None) -> str | None:
    if value is None:
        return None
    return " ".join(re.sub(r"[^a-z0-9<>., -]+", " ", value.lower()).split())


def coordinates(value: str | None) -> list[list[int]]:
    return [] if not value else [[int(x), int(y)] for x, y in BOX_PATTERN.findall(value)]


def coordinate_difference(left: str | None, right: str | None) -> float | None:
    a_points, b_points = coordinates(left), coordinates(right)
    if not a_points or len(a_points) != len(b_points):
        return None
    values = [math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))
              for a, b in zip(a_points, b_points)]
    return sum(values) / len(values)


def locate_trace(run_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    matches = sorted(run_dir.rglob("*high_level*.jsonl"))
    if len(matches) == 1:
        return matches[0]
    released = [path for path in matches if "released_full" in str(path)]
    if len(released) == 1:
        return released[0]
    if not matches:
        raise FileNotFoundError("no high-level trace found; pass --high-level-trace")
    raise ValueError(f"multiple high-level traces found: {matches}")


def locate_frames(run_dir: Path, records: list[dict[str, Any]]) -> list[str]:
    episode_dir = records[0].get("episode_dir") if records else None
    candidates = (
        list(Path(episode_dir).glob("step_*_image.png"))
        if episode_dir and Path(episode_dir).is_dir()
        else []
    )
    if not candidates:
        candidates = list(run_dir.rglob("step_*_image.png"))
    unique: dict[int, Path] = {}
    for path in candidates:
        index = frame_index(path)
        if index in unique and unique[index].resolve() != path.resolve():
            raise ValueError(f"ambiguous retained frame {index}: {unique[index]}, {path}")
        unique[index] = path.resolve()
    if not unique:
        raise FileNotFoundError("retained execution frames are required for replay")
    ordered = sorted(unique)
    if ordered != list(range(ordered[-1] + 1)):
        raise ValueError(f"retained execution frames are not contiguous: {ordered}")
    return [str(unique[index]) for index in ordered]


def resolve_memory(snapshot: list[dict[str, Any]], frames: list[str]) -> dict[int, str]:
    result: dict[int, str] = {}
    for item in snapshot:
        index = int(item["index"])
        supplied = Path(str(item.get("path", "")))
        if supplied.is_file():
            result[index] = str(supplied.resolve())
        elif 0 <= index < len(frames):
            result[index] = frames[index]
        else:
            raise FileNotFoundError(f"memory frame {index} is not retained")
    return result


def clone_model(loaded: Any, args: argparse.Namespace, mode: str) -> Any:
    return type(loaded)(
        adapter_path=args.adapter_path,
        base_model_path=args.base_model_path,
        implementation="robomme_exact",
        fail_on_parse_error=True,
        read_mode=mode,
        intervention_seed=args.intervention_seed,
        attn_impl=args.attention_implementation,
        gpu_device=args.gpu_device,
        engine=loaded.engine,
        infer_request_cls=loaded.infer_request_cls,
        request_config_cls=loaded.request_config_cls,
    )


def replay_one(loaded: Any, original: dict[str, Any],
               frames: list[str], mode: str, args: argparse.Namespace,
               request_log: Path) -> dict[str, Any]:
    call_index = int(original.get("high_level_call_index",
                                  original.get("call_index", 0)))
    recent = [int(value) for value in original.get("recent_frame_indices", [])]
    if not recent:
        recent = [int(value) for value
                  in original.get("prompt", {}).get("recent_indices", [])]
    if not recent:
        raise ValueError(f"call {call_index} has no recorded recent-frame indices")
    model = clone_model(loaded, args, mode)
    model.save_dir = str(request_log.parent)
    model.save_json_path = str(request_log)
    episode_dir = Path(str(original.get("episode_dir", "")))
    video = episode_dir / "step_0_video.mp4"
    model.video_path = str(video) if video.is_file() else None
    model.task_goal = original.get("task_goal")
    model.task_name = original.get("task")
    model.episode_id = original.get("episode_id")
    model.current_action_step = original.get("action_timestep")
    model.high_level_call_index = call_index
    model.execution_frame_paths = frames[: max(recent) + 1]
    model.key_frame_paths = resolve_memory(list(original.get("memory_before", [])), frames)
    model.subgoals = []
    model.candidate_write_events = []
    started = time.perf_counter_ns()
    error: str | None = None
    parsed_subgoal: str | None = None
    raw_response: str | None = None
    try:
        parsed_subgoal = model.call(action_step=model.current_action_step)
        raw_response = model.last_response
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raw_response = model.last_response
    latency = (time.perf_counter_ns() - started) / 1e9
    reconstructed = list(model.last_request_audit.get("recent_indices", []))
    if reconstructed != recent:
        raise ValueError(f"call {call_index}: recent indices {reconstructed} != {recent}")
    parsed_json: dict[str, Any] | None = None
    if raw_response:
        try:
            value = json.loads(raw_response)
            parsed_json = value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            pass
    original_raw = original.get("raw_response")
    original_subgoal = original.get("returned_subgoal") or original.get("subgoal_after")
    oracle = original.get("oracle_grounded_subgoal")
    original_current = (original.get("parsed_json", {}).get("current_subtask")
                        if isinstance(original.get("parsed_json"), dict) else None)
    current = parsed_json.get("current_subtask") if parsed_json else None
    return {
        "schema_version": 1,
        "training_performed": False,
        "benchmark_reproduced": False,
        "task": original.get("task"),
        "episode_id": original.get("episode_id"),
        "high_level_call_index": call_index,
        "action_timestep": original.get("action_timestep"),
        "condition": mode,
        "original_recent_indices": recent,
        "original_selected_memory": original.get("memory_before", []),
        "visible_memory_indices": model.last_intervention_audit.get("visible_memory_indices", []),
        "total_image_count": model.last_request_audit.get("image_count"),
        "raw_response": raw_response,
        "parsed_subgoal": parsed_subgoal,
        "parsed_grounded_coordinates": coordinates(current),
        "predicted_keyframe_positions": (parsed_json.get("keyframe_positions")
                                         if parsed_json else None),
        "parse_status": "success" if error is None else "error",
        "error": error,
        "inference_latency_sec": latency,
        "equality_with_original_released_full_raw": raw_response == original_raw,
        "equality_with_original_released_full_parsed": (
            normalize_text(parsed_subgoal) == normalize_text(original_subgoal)),
        "normalized_agreement_with_oracle": (
            normalize_text(parsed_subgoal) == normalize_text(oracle)
            if oracle is not None else None),
        "subgoal_transition_change_relative_to_original": (
            normalize_text(parsed_subgoal) != normalize_text(original_subgoal)),
        "grounding_coordinate_difference_relative_to_original": (
            coordinate_difference(current, original_current)),
        "released_selected_memory_indices": model.last_intervention_audit.get(
            "released_selected_memory_indices", []),
        "replacement_used": model.last_intervention_audit.get("replacement_used"),
        "memory_snapshot_evolved": False,
    }


def summarize(records: list[dict[str, Any]],
              determinism: list[dict[str, Any]]) -> dict[str, Any]:
    by_call: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        by_call[int(record["high_level_call_index"])][str(record["condition"])] = record
    divergences: dict[str, list[int]] = defaultdict(list)
    for call_index, conditions in sorted(by_call.items()):
        reference = conditions.get("released_full")
        if reference is None:
            continue
        for mode in ("recent_only", "matched_random"):
            other = conditions.get(mode)
            if other and (other.get("raw_response") != reference.get("raw_response")
                          or other.get("parsed_subgoal") != reference.get("parsed_subgoal")):
                divergences[f"released_full_vs_{mode}"].append(call_index)
    outcomes: dict[str, dict[str, Any]] = {}
    for mode in MEMER_READ_MODES:
        selected = [record for record in records if record["condition"] == mode]
        outcomes[mode] = {
            "call_count": len(selected),
            "parse_error_count": sum(record["parse_status"] != "success"
                                     for record in selected),
            "mean_inference_latency_sec": (
                sum(float(record["inference_latency_sec"]) for record in selected)
                / len(selected) if selected else None),
        }
    return {
        "schema_version": 1,
        "training_performed": False,
        "benchmark_reproduced": False,
        "scope": "fixed-trajectory ButtonUnmask episode causal diagnostic",
        "trajectory_held_fixed": True,
        "recent_observations_held_fixed": True,
        "pre_call_memory_snapshots_held_fixed": True,
        "counterfactual_state_shared_across_conditions": False,
        "conditions": outcomes,
        "divergence_call_indices": dict(divergences),
        "first_divergence_call_index": {
            key: values[0] if values else None for key, values in divergences.items()},
        "determinism_checks": determinism,
        "all_determinism_checks_passed": (
            all(item["raw_identical"] and item["parsed_identical"]
                for item in determinism) if determinism else None),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = ["# MemER fixed-trajectory causal replay", "",
             "> Single-task, single-episode causal diagnostic; not a benchmark result.", "",
             "The trajectory, recent observations, timestep, and original pre-call memory snapshot were fixed. Counterfactual writes were not carried to later calls.", "",
             "## Divergence", ""]
    for comparison, indices in sorted(summary["divergence_call_indices"].items()):
        lines.append(f"- `{comparison}`: first `{indices[0] if indices else 'none'}`; calls `{indices}`.")
    if not summary["divergence_call_indices"]:
        lines.append("- No condition divergence was measured.")
    lines.extend(["", "## Determinism", ""])
    for item in summary["determinism_checks"]:
        lines.append(f"- Call {item['high_level_call_index']}: raw_identical={str(item['raw_identical']).lower()}, parsed_identical={str(item['parsed_identical']).lower()}.")
    lines.extend(["", "## Interpretation limit", "",
                  "This can establish an immediate memory-read effect only on this trajectory, not a benchmark success-rate improvement.", "",
                  "`training_performed=false`; `benchmark_reproduced=false`."])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--high-level-trace", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--intervention-seed", type=int, default=7)
    parser.add_argument("--attention-implementation", default="sdpa")
    parser.add_argument("--gpu-device", default="cuda:0")
    return parser.parse_args()


def main() -> int:
    replay_started_perf_ns = time.perf_counter_ns()
    args = parse_args()
    from examples.robomme.subgoal_prediction.qwenvl.api_memer import Qwen3VLModelMemER
    trace_path = locate_trace(args.run_dir.resolve(), args.high_level_trace)
    originals = read_jsonl(trace_path)
    if not originals:
        raise ValueError("high-level trace is empty")
    frames = locate_frames(args.run_dir.resolve(), originals)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = Qwen3VLModelMemER(
        adapter_path=args.adapter_path,
        base_model_path=args.base_model_path,
        implementation="robomme_exact",
        fail_on_parse_error=True,
        read_mode="released_full",
        intervention_seed=args.intervention_seed,
        attn_impl=args.attention_implementation,
        gpu_device=args.gpu_device,
    )
    records: list[dict[str, Any]] = []
    request_log = args.output_dir / "replay_requests.jsonl"
    for original in originals:
        for mode in MEMER_READ_MODES:
            records.append(replay_one(loaded, original, frames, mode, args, request_log))
    positions = sorted({0, len(originals) // 2, len(originals) - 1})
    released = {int(record["high_level_call_index"]): record for record in records
                if record["condition"] == "released_full"}
    determinism: list[dict[str, Any]] = []
    for position in positions:
        repeated = replay_one(loaded, originals[position], frames,
                              "released_full", args, request_log)
        call_index = int(repeated["high_level_call_index"])
        first = released[call_index]
        determinism.append({
            "high_level_call_index": call_index,
            "raw_identical": first["raw_response"] == repeated["raw_response"],
            "parsed_identical": first["parsed_subgoal"] == repeated["parsed_subgoal"],
        })
    with (args.output_dir / "replay_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
    summary = summarize(records, determinism)
    summary["complete_replay_wall_clock_sec"] = (
        time.perf_counter_ns() - replay_started_perf_ns
    ) / 1_000_000_000
    (args.output_dir / "replay_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "replay_summary.md").write_text(
        render_markdown(summary), encoding="utf-8")
    print(json.dumps({"predictions": len(records), "trace": str(trace_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
