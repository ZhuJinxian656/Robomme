#!/usr/bin/env python3
"""Strict post-run audit for the RoboMME MemER profile/causal goal."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from typing import Any


READ_MODES = {"released_full", "recent_only", "matched_random"}
MANIFEST_FIELDS = {
    "training_performed",
    "benchmark_reproduced",
    "task",
    "episode",
    "seed",
    "method",
    "memer_read_mode",
    "source_commit",
    "checkpoint_paths",
    "checkpoint_revisions",
    "renderer",
    "requested_max_steps",
    "effective_action_limit",
    "actual_action_count",
    "wall_clock_duration_sec",
}
TIMING_FIELDS = {
    "schema_version",
    "run_id",
    "span_id",
    "parent_span_id",
    "component",
    "method",
    "task",
    "episode_id",
    "model_seed",
    "action_step",
    "high_level_call_index",
    "start_perf_ns",
    "end_perf_ns",
    "duration_sec",
    "metadata",
}
BASE_COMPONENTS = {
    "episode.total",
    "episode.initialization",
    "episode.low_level_add_buffer",
    "episode.low_level_infer",
    "episode.env_step_and_render",
    "episode.observation_copy_and_record",
    "episode.video_encode",
    "episode.cleanup",
    "validation.video_decode",
    "validation.hashing",
    "validation.total",
}
QWEN_COMPONENTS = {
    "startup.qwen_model_load",
    "episode.mem_execution_frame_write",
    "episode.qwen_request_build",
    "episode.qwen_infer",
    "episode.qwen_parse_and_memory_update",
}
HIGH_LEVEL_FIELDS = {
    "model_type",
    "qwen_inference_executed",
    "reused_last_response",
    "request_construction_sec",
    "image_writing_sec",
    "engine_infer_sec",
    "response_parsing_sec",
    "memory_image_count",
    "recent_image_count",
    "total_image_count",
    "image_indices_in_prompt_order",
    "raw_response_character_count",
    "raw_response_token_count",
    "high_level_call_index",
    "action_timestep",
    "gpu_device",
    "attention_implementation",
    "parse_status",
    "fallback_used",
}


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object: {path}:{line_number}")
        records.append(value)
    return records


def expected_condition_dirs(root: Path) -> list[tuple[Path, str, str]]:
    compatibility = root / "compatibility_profile" / "runs"
    causal = root / "closed_loop_causal" / "runs"
    return [
        (compatibility / "oracle" / "ButtonUnmask" / "ep0", "oracle", "released"),
        (compatibility / "qwenvl" / "ButtonUnmask" / "ep0", "qwenvl", "released"),
        (
            compatibility / "memer_released_full" / "ButtonUnmask" / "ep0",
            "memer",
            "released",
        ),
        (
            causal / "memer_released_full" / "ButtonUnmask" / "ep0",
            "memer",
            "strict",
        ),
        (
            causal / "memer_recent_only" / "ButtonUnmask" / "ep0",
            "memer",
            "strict",
        ),
        (
            causal / "memer_matched_random" / "ButtonUnmask" / "ep0",
            "memer",
            "strict",
        ),
    ]


def expected_manifest_paths(root: Path) -> list[Path]:
    condition_manifests = [directory / "run_manifest.json" for directory, _, _ in expected_condition_dirs(root)]
    return [
        root / "compatibility_profile" / "run_manifest.json",
        *condition_manifests[:3],
        root / "closed_loop_causal" / "run_manifest.json",
        *condition_manifests[3:],
        root / "fixed_trajectory_replay" / "run_manifest.json",
    ]


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def audit_manifests(root: Path) -> tuple[list[str], list[str], list[str]]:
    expected = expected_manifest_paths(root)
    discovered = sorted(root.rglob("run_manifest.json"))
    missing = [_relative(path, root) for path in expected if not path.is_file()]
    unexpected = [
        _relative(path, root) for path in discovered if path.resolve() not in {item.resolve() for item in expected}
    ]
    errors: list[str] = []
    source_commits: set[str] = set()
    for path in expected:
        if not path.is_file():
            continue
        manifest = load(path)
        label = _relative(path, root)
        absent = sorted(MANIFEST_FIELDS - manifest.keys())
        if absent:
            errors.append(f"{label}: missing fields {absent}")
        if manifest.get("status") != "success" or manifest.get("exit_code") != 0:
            errors.append(f"{label}: run did not finish successfully")
        if manifest.get("training_performed") is not False:
            errors.append(f"{label}: training_performed is not false")
        if manifest.get("benchmark_reproduced") is not False:
            errors.append(f"{label}: benchmark_reproduced is not false")
        if manifest.get("required_gpus") != 2:
            errors.append(f"{label}: required_gpus is not 2")
        if str(manifest.get("task")) != "ButtonUnmask":
            errors.append(f"{label}: wrong task")
        if str(manifest.get("episode")) != "0":
            errors.append(f"{label}: wrong episode")
        if int(manifest.get("seed", -1)) != 7:
            errors.append(f"{label}: wrong seed")
        if not isinstance(manifest.get("checkpoint_paths"), dict) or not manifest.get("checkpoint_paths"):
            errors.append(f"{label}: checkpoint paths are absent")
        if not isinstance(manifest.get("checkpoint_revisions"), dict) or not manifest.get("checkpoint_revisions"):
            errors.append(f"{label}: checkpoint revisions are absent")
        if not manifest.get("renderer"):
            errors.append(f"{label}: renderer is absent")
        if manifest.get("actual_action_count") is None:
            errors.append(f"{label}: actual action count is absent")
        wall = manifest.get("wall_clock_duration_sec")
        if wall is None or float(wall) <= 0:
            errors.append(f"{label}: wall-clock duration is not positive")
        source_commit = str(manifest.get("source_commit", ""))
        if len(source_commit) != 40:
            errors.append(f"{label}: invalid source commit")
        else:
            source_commits.add(source_commit)
    if len(source_commits) > 1:
        errors.append(f"run manifests disagree on source commit: {sorted(source_commits)}")
    return missing, unexpected, errors


def audit_conditions(root: Path) -> tuple[list[str], dict[str, list[str]]]:
    errors: list[str] = []
    labels_by_run: dict[str, list[str]] = defaultdict(list)
    for directory, method, semantics in expected_condition_dirs(root):
        label = _relative(directory, root)
        diagnostics = jsonl(directory / "episode.jsonl")
        events = jsonl(directory / "timing_events.jsonl")
        resources = jsonl(directory / "resource_samples.jsonl")
        if not resources:
            errors.append(f"{label}: resource samples are absent")
        validation_path = directory / "validation.json"
        if len(diagnostics) != 1:
            errors.append(f"{label}: expected one episode diagnostic")
            continue
        if not validation_path.is_file():
            errors.append(f"{label}: validation.json is absent")
            continue
        diagnostic = diagnostics[0]
        validation = load(validation_path)
        if diagnostic.get("status") in {None, "unknown", "error"}:
            errors.append(f"{label}: invalid episode status {diagnostic.get('status')!r}")
        if diagnostic.get("step_budget_semantics") != semantics:
            errors.append(f"{label}: wrong step budget semantics")
        expected_limit = 257 if semantics == "released" else 512
        if int(diagnostic.get("effective_action_limit", -1)) != expected_limit:
            errors.append(f"{label}: wrong effective action limit")
        action_count = int(diagnostic.get("actual_action_count", -1))
        if action_count < 1 or action_count > expected_limit:
            errors.append(f"{label}: action count is outside the effective limit")
        if int(validation.get("decoded_video_frames", 0)) < 2:
            errors.append(f"{label}: video did not decode")
        video = Path(str(validation.get("video", "")))
        if not video.is_file():
            errors.append(f"{label}: validated video is absent")

        components = {str(event.get("component")) for event in events}
        required_components = set(BASE_COMPONENTS)
        if method != "oracle":
            required_components.update(QWEN_COMPONENTS)
        absent_components = sorted(required_components - components)
        if absent_components:
            errors.append(f"{label}: missing timing components {absent_components}")
        for event in events:
            missing_fields = TIMING_FIELDS - event.keys()
            if missing_fields:
                errors.append(f"{label}: timing event missing {sorted(missing_fields)}")
                break
            if float(event.get("duration_sec", -1)) < 0:
                errors.append(f"{label}: timing event has a negative duration")
                break
        env_steps = [event for event in events if event.get("component") == "episode.env_step_and_render"]
        low_infer = [event for event in events if event.get("component") == "episode.low_level_infer"]
        add_buffer = [event for event in events if event.get("component") == "episode.low_level_add_buffer"]
        if len(env_steps) != action_count:
            errors.append(f"{label}: env-step span count does not equal action count")
        if not low_infer or len(low_infer) != len(add_buffer):
            errors.append(f"{label}: low-level add_buffer/infer spans are missing or unpaired")
        for event in low_infer:
            metadata = event.get("metadata", {})
            if not {
                "call_label",
                "action_chunk_length_returned",
                "executed_chunk_length",
                "observation_history_buffer_size",
            }.issubset(metadata):
                errors.append(f"{label}: low-level inference metadata is incomplete")
                break
            labels_by_run[directory.parents[3].name].append(str(metadata["call_label"]))

        high_records = jsonl(directory / "per_high_level_call.jsonl")
        if method != "oracle" and not high_records:
            errors.append(f"{label}: high-level log is empty")
        for record in high_records:
            absent = sorted(HIGH_LEVEL_FIELDS - record.keys())
            if absent:
                errors.append(f"{label}: high-level record missing {absent}")
                break
            if record.get("qwen_inference_executed"):
                latency = record.get("engine_infer_sec")
                if latency is None or float(latency) <= 0:
                    errors.append(f"{label}: real Qwen call lacks positive engine.infer latency")
                    break
        if "compatibility_profile" in directory.parts and method == "memer":
            if any(record.get("fallback_used") or record.get("parse_status") != "success" for record in high_records):
                errors.append(f"{label}: compatibility MemER parse/fallback regression")
    return errors, dict(labels_by_run)


def audit_first_warm_labels(labels_by_run: dict[str, list[str]]) -> list[str]:
    errors: list[str] = []
    for run_name in ("compatibility_profile", "closed_loop_causal"):
        labels = labels_by_run.get(run_name, [])
        if labels.count("first_after_server_restore") != 1:
            errors.append(f"{run_name}: expected exactly one first-after-restore GroundSG call")
        if "warm" not in labels:
            errors.append(f"{run_name}: no warm GroundSG call was recorded")
    return errors


def audit_replay(root: Path) -> list[str]:
    errors: list[str] = []
    replay_dir = root / "fixed_trajectory_replay"
    summary = load(replay_dir / "replay_summary.json")
    predictions = jsonl(replay_dir / "replay_predictions.jsonl")
    original = jsonl(
        root
        / "closed_loop_causal"
        / "runs"
        / "memer_released_full"
        / "ButtonUnmask"
        / "ep0"
        / "per_high_level_call.jsonl"
    )
    for field in (
        "trajectory_held_fixed",
        "recent_observations_held_fixed",
        "pre_call_memory_snapshots_held_fixed",
    ):
        if summary.get(field) is not True:
            errors.append(f"replay: {field} is not true")
    if summary.get("counterfactual_state_shared_across_conditions") is not False:
        errors.append("replay: counterfactual conditions shared mutable state")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in predictions:
        grouped[int(record["high_level_call_index"])].append(record)
    if not original or len(predictions) != 3 * len(original):
        errors.append("replay: prediction count is not three per original call")
    for call_index, records in grouped.items():
        if {str(record.get("condition")) for record in records} != READ_MODES:
            errors.append(f"replay call {call_index}: conditions are incomplete")
        recent = {json.dumps(record.get("original_recent_indices"), sort_keys=True) for record in records}
        memory = {json.dumps(record.get("original_selected_memory"), sort_keys=True) for record in records}
        if len(recent) != 1 or len(memory) != 1:
            errors.append(f"replay call {call_index}: fixed inputs differ across conditions")
        if any(record.get("memory_snapshot_evolved") is not False for record in records):
            errors.append(f"replay call {call_index}: counterfactual state evolved")
    determinism = summary.get("determinism_checks", [])
    if len(determinism) != 3 or any(
        "raw_identical" not in item or "parsed_identical" not in item for item in determinism
    ):
        errors.append("replay: first/middle/final determinism checks are incomplete")
    return errors


def audit_summaries(root: Path) -> list[str]:
    errors: list[str] = []
    compatibility = load(root / "compatibility_profile" / "closed_loop_summary.json")
    causal = load(root / "closed_loop_summary.json")
    if int(compatibility.get("overall", {}).get("episode_count", -1)) != 3:
        errors.append("compatibility summary does not contain exactly three episodes")
    causal_conditions = causal.get("by_condition", {})
    if set(causal_conditions) != READ_MODES:
        errors.append("causal summary does not contain exactly the three MemER read modes")
    elif any(int(value.get("episode_count", -1)) != 1 for value in causal_conditions.values()):
        errors.append("causal summary does not contain one episode per read mode")
    for path in (
        root / "timing_summary.json",
        root / "runtime_projection.json",
        root / "replay_summary.json",
        root / "closed_loop_summary.json",
    ):
        payload = load(path)
        if payload.get("training_performed") is not False:
            errors.append(f"{path.name}: training_performed is not false")
        if payload.get("benchmark_reproduced") is not False:
            errors.append(f"{path.name}: benchmark_reproduced is not false")
    projection = load(root / "runtime_projection.json")
    if projection.get("pilot") != {"tasks": 6, "episodes_per_task": 3, "conditions": 4}:
        errors.append("runtime projection does not describe the required 6x3x4 pilot")
    if projection.get("future_pilot_launched") is not False:
        errors.append("runtime projection incorrectly says the future pilot was launched")
    return errors


def audit_job_level_evidence(root: Path) -> list[str]:
    errors: list[str] = []
    required_startup = {
        "job.total",
        "startup.total",
        "startup.resource_audit",
        "startup.sapien_overlay_check",
        "startup.renderer_native_probe",
        "startup.policy_server_restore_to_ready",
    }
    for run_name in ("compatibility_profile", "closed_loop_causal"):
        run_dir = root / run_name
        events = jsonl(run_dir / "timing_events.jsonl")
        resources = jsonl(run_dir / "resource_samples.jsonl")
        components = {str(event.get("component")) for event in events}
        absent = sorted(required_startup - components)
        if absent:
            errors.append(f"{run_name}: missing job/startup timing components {absent}")
        if not resources:
            errors.append(f"{run_name}: root resource samples are absent")
        elif not any(len(sample.get("gpus", [])) == 2 for sample in resources):
            errors.append(f"{run_name}: no resource sample contains both allocated GPUs")
    replay_dir = root / "fixed_trajectory_replay"
    replay_events = jsonl(replay_dir / "timing_events.jsonl")
    if {event.get("component") for event in replay_events} != {"replay.total"}:
        errors.append("fixed_trajectory_replay: replay.total timing is absent or contaminated")
    if not jsonl(replay_dir / "resource_samples.jsonl"):
        errors.append("fixed_trajectory_replay: resource samples are absent")

    environment = load(root / "environment_manifest.json")
    gpus = environment.get("gpus", [])
    if len(gpus) != 2 or any("H800" not in str(gpu.get("name")) for gpu in gpus):
        errors.append("environment manifest does not record exactly two H800 GPUs")
    if int(environment.get("allowed_cpu_count", 0)) < 1:
        errors.append("environment manifest has no allowed CPU count")
    if "cgroup_cpu_max" not in environment or "cgroup_cpu_quota_cores" not in environment:
        errors.append("environment manifest has no cgroup CPU quota")
    if int(environment.get("system_ram_total_bytes", 0)) <= 0:
        errors.append("environment manifest has no system RAM total")
    if not environment.get("renderer") or environment.get("sapien_version") != "3.0.0b1":
        errors.append("environment manifest has invalid renderer or SAPIEN version")
    source = load(root / "source_manifest.json")
    if source.get("branch") != "codex/robomme-memer-profile-causal-v1":
        errors.append("source manifest records the wrong branch")
    if len(str(source.get("source_commit", ""))) != 40:
        errors.append("source manifest records an invalid commit")
    if not load(root / "resource_manifest.json"):
        errors.append("resource manifest is empty")
    return errors


def required_output_paths(root: Path) -> list[Path]:
    return [
        root / "environment_manifest.json",
        root / "source_manifest.json",
        root / "resource_manifest.json",
        root / "timing_summary.json",
        root / "timing_summary.md",
        root / "runtime_projection.json",
        root / "replay_predictions.jsonl",
        root / "replay_summary.json",
        root / "replay_summary.md",
        root / "closed_loop_summary.json",
        root / "reports" / "performance_assessment.md",
        root / "reports" / "causal_assessment.md",
        root / "reports" / "next_experiment_decision.md",
        root / "README.md",
    ]


def build_completion_audit(root: Path, repo_root: Path) -> dict[str, Any]:
    root = root.resolve()
    required_files = {str(path): path.is_file() for path in required_output_paths(root)}
    manifest_missing, manifest_unexpected, manifest_errors = audit_manifests(root)
    condition_errors, labels_by_run = audit_conditions(root)
    first_warm_errors = audit_first_warm_labels(labels_by_run)
    replay_errors = audit_replay(root)
    job_level_errors = audit_job_level_evidence(root)
    summary_errors = audit_summaries(root)
    status = subprocess.run(
        ["git", "-C", str(repo_root.resolve()), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    source_worktree_clean = not status.stdout.strip()
    checks = {
        "required_files_complete": all(required_files.values()),
        "expected_manifest_set_exact": not manifest_missing and not manifest_unexpected,
        "all_manifests_valid": not manifest_errors,
        "all_condition_traces_and_videos_valid": not condition_errors,
        "groundsg_first_warm_labels_valid": not first_warm_errors,
        "fixed_trajectory_replay_valid": not replay_errors,
        "job_level_timing_resources_environment_valid": not job_level_errors,
        "summaries_and_projection_valid": not summary_errors,
        "source_worktree_clean": source_worktree_clean,
    }
    return {
        "schema_version": 2,
        "training_performed": False,
        "benchmark_reproduced": False,
        "scope": "single-task/single-episode causal diagnostic",
        "required_files": required_files,
        "expected_run_manifest_count": 9,
        "manifest_missing": manifest_missing,
        "manifest_unexpected": manifest_unexpected,
        "manifest_errors": manifest_errors,
        "condition_errors": condition_errors,
        "groundsg_label_errors": first_warm_errors,
        "replay_errors": replay_errors,
        "job_level_errors": job_level_errors,
        "summary_errors": summary_errors,
        "future_six_by_three_pilot_launched": False,
        "checks": checks,
        "acceptance_passed": all(checks.values()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = build_completion_audit(args.output_root, args.repo_root)
    path = args.output_root / "completion_audit.json"
    path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"completion_audit": str(path), "acceptance_passed": audit["acceptance_passed"]}))
    return 0 if audit["acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
