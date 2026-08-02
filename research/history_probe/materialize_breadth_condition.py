#!/usr/bin/env python3
"""Materialize one validated Gate B condition into the required output layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any


ALLOWED_EPISODE_STATUSES = {"success", "timeout", "fail"}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            json.dump(row, handle, sort_keys=True)
            handle.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matching_audit(
    rows: list[dict[str, Any]],
    *,
    task: str,
    episode: int,
    condition: str,
    source_commit: str,
    phase: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row.get("task") == task
        and int(row.get("episode_id", -1)) == episode
        and row.get("policy_condition") == condition
        and row.get("source_commit") == source_commit
        and row.get("phase") == phase
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one {phase} audit for {task}/ep{episode}/{condition} "
            f"at {source_commit}, found {len(matches)}"
        )
    return matches[0]


def synthesize_high_level_trace(
    records: list[dict[str, Any]], *, method: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        high = record["high_level_output"]
        rows.append(
            {
                "schema_version": 1,
                "task": record["task"],
                "episode": record["episode"],
                "method": method,
                "condition": record["condition"],
                "high_level_call_index": record["high_level_call_index"],
                "simulator_timestep_before": record["simulator_timestep_before"],
                "raw_vlm_output": high.get("raw_vlm_output"),
                "parsed_semantic_subgoal": high.get("parsed_semantic_subgoal"),
                "canonical_task_stage": high.get("canonical_task_stage"),
                "grounding_coordinates": high.get("grounding_coordinates"),
                "semantic_observability": (
                    "directly_observed" if method in {"oracle", "qwenvl", "memer"}
                    else "unobservable"
                ),
                "grounding_observability": (
                    "directly_observed" if method in {"oracle", "qwenvl", "memer"}
                    else "unobservable"
                ),
                "source": "ExperienceRecord",
                "training_performed": False,
                "benchmark_reproduced": False,
            }
        )
    return rows


def hardlink_or_copy(source: Path, target: Path) -> str:
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-condition-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--source-commit", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw = args.raw_condition_dir.resolve()
    output_root = args.output_root.resolve()
    target = output_root / "breadth_runs" / args.task / args.condition
    if target.exists():
        raise FileExistsError(f"refusing to overwrite materialized condition: {target}")

    required_raw = {
        "run_manifest": raw / "run_manifest.json",
        "profile_validation": raw / "validation.json",
        "episode": raw / "episode.jsonl",
        "timing": raw / "timing_events.jsonl",
    }
    missing = [str(path) for path in required_raw.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"raw condition is incomplete: {missing}")

    manifest = read_json(required_raw["run_manifest"])
    profile_validation = read_json(required_raw["profile_validation"])
    episodes = read_jsonl(required_raw["episode"])
    if len(episodes) != 1:
        raise ValueError(f"expected exactly one episode row, found {len(episodes)}")
    episode_row = episodes[0]
    expected = {
        "task": args.task,
        "episode": args.episode,
        "seed": 7,
        "step_budget_semantics": "strict",
        "requested_max_steps": 1300,
        "effective_action_limit": 1300,
    }
    observed = {
        "task": manifest.get("task"),
        "episode": int(manifest.get("episode", -1)),
        "seed": int(manifest.get("seed", -1)),
        "step_budget_semantics": manifest.get("step_budget_semantics"),
        "requested_max_steps": int(manifest.get("requested_max_steps", -1)),
        "effective_action_limit": int(manifest.get("effective_action_limit", -1)),
    }
    if observed != expected:
        raise ValueError(f"condition protocol mismatch: {observed} != {expected}")
    if manifest.get("status") != "success" or int(manifest.get("exit_code", -1)) != 0:
        raise ValueError("raw condition job did not complete successfully")
    if manifest.get("source_commit") != args.source_commit:
        raise ValueError("raw manifest source commit mismatch")
    if manifest.get("training_performed") is not False:
        raise ValueError("training_performed must be false")
    if manifest.get("benchmark_reproduced") is not False:
        raise ValueError("benchmark_reproduced must be false")
    if int(manifest.get("required_gpus", -1)) != 1:
        raise ValueError("Gate B condition must use exactly one GPU")

    if episode_row.get("task") != args.task or int(episode_row.get("episode_id", -1)) != args.episode:
        raise ValueError("episode identity mismatch")
    if int(episode_row.get("seed", -1)) != 7:
        raise ValueError("episode seed mismatch")
    if episode_row.get("step_budget_semantics") != "strict":
        raise ValueError("episode did not use strict action-budget semantics")
    status = episode_row.get("status")
    if status not in ALLOWED_EPISODE_STATUSES:
        raise ValueError(f"unsupported episode status: {status!r}")
    action_count = int(episode_row.get("actual_action_count", -1))
    if action_count < 1 or action_count > 1300:
        raise ValueError(f"invalid strict action count: {action_count}")
    if profile_validation.get("status") != status:
        raise ValueError("profile validation status disagrees with episode status")

    experience_dir = (
        output_root
        / "experience_records"
        / args.task
        / str(args.episode)
        / args.condition
    )
    experience_path = experience_dir / "experience_records.jsonl"
    experience_validation_path = experience_dir / "validation.json"
    if not experience_path.is_file() or not experience_validation_path.is_file():
        raise FileNotFoundError(f"missing ExperienceRecords for {args.task}/{args.condition}")
    records = read_jsonl(experience_path)
    experience_validation = read_json(experience_validation_path)
    if experience_validation.get("acceptance_passed") is not True:
        raise ValueError("ExperienceRecord validation did not pass")
    if int(experience_validation.get("executed_action_count", -1)) != action_count:
        raise ValueError("ExperienceRecord action coverage disagrees with episode action count")
    if sum(int(row["execution"]["executed_action_count"]) for row in records) != action_count:
        raise ValueError("ExperienceRecord rows do not cover the exact action count")
    for row in records:
        if (
            row.get("task") != args.task
            or int(row.get("episode", -1)) != args.episode
            or row.get("condition") != args.condition
            or row.get("provenance", {}).get("source_commit") != args.source_commit
        ):
            raise ValueError("ExperienceRecord identity or provenance mismatch")

    isolation = output_root / "episode_isolation"
    initialization = matching_audit(
        read_jsonl(isolation / "initialization_audits.jsonl"),
        task=args.task,
        episode=args.episode,
        condition=args.condition,
        source_commit=args.source_commit,
        phase="episode_initialization",
    )
    reset = matching_audit(
        read_jsonl(isolation / "reset_audits.jsonl"),
        task=args.task,
        episode=args.episode,
        condition=args.condition,
        source_commit=args.source_commit,
        phase="episode_exit_reset",
    )
    if any(
        int(initialization.get(name, -1)) != 0
        for name in (
            "memory_bank_size",
            "candidate_event_count",
            "recent_buffer_size",
            "subgoal_history_size",
        )
    ):
        raise ValueError("condition did not initialize with empty episode memory")
    if reset.get("reset_status") != "verified_reset" or reset.get("empty_after_reset") is not True:
        raise ValueError("condition did not finish with a verified empty reset")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.materializing-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary materialization path exists: {temporary}")
    temporary.mkdir()
    shutil.copy2(experience_path, temporary / "experience_records.jsonl")
    shutil.copy2(required_raw["episode"], temporary / "episode.jsonl")
    shutil.copy2(required_raw["timing"], temporary / "timing_events.jsonl")
    if (raw / "resource_samples.jsonl").is_file():
        shutil.copy2(raw / "resource_samples.jsonl", temporary / "resource_samples.jsonl")

    raw_high = raw / "per_high_level_call.jsonl"
    if raw_high.is_file() and raw_high.stat().st_size:
        shutil.copy2(raw_high, temporary / "high_level_trace.jsonl")
        high_level_source = str(raw_high)
    else:
        write_jsonl(
            temporary / "high_level_trace.jsonl",
            synthesize_high_level_trace(records, method=args.method),
        )
        high_level_source = "synthesized_from_ExperienceRecords"

    write_json(temporary / "initialization_audit.json", initialization)
    write_json(temporary / "reset_audit.json", reset)
    combined_validation = {
        "schema_version": 1,
        "acceptance_passed": True,
        "task": args.task,
        "episode": args.episode,
        "condition": args.condition,
        "method": args.method,
        "episode_status": status,
        "actual_action_count": action_count,
        "strict_action_budget": True,
        "empty_episode_start": True,
        "complete_exit_reset": True,
        "profile_validation": profile_validation,
        "experience_record_validation": experience_validation,
        "training_performed": False,
        "benchmark_reproduced": False,
    }
    write_json(temporary / "validation.json", combined_validation)

    video_dir = temporary / "video"
    video_dir.mkdir()
    video_sources = sorted(raw.glob("evaluation/**/videos/*.mp4"))
    if len(video_sources) != 1:
        raise ValueError(f"expected exactly one condition video, found {len(video_sources)}")
    video_materialization = hardlink_or_copy(video_sources[0], video_dir / video_sources[0].name)

    direct_manifest = dict(manifest)
    direct_manifest.update(
        {
            "run_dir": str(target),
            "raw_condition_dir": str(raw),
            "raw_run_manifest_path": str(required_raw["run_manifest"]),
            "condition": args.condition,
            "method": args.method,
            "materialized": True,
            "video_materialization": video_materialization,
            "training_performed": False,
            "benchmark_reproduced": False,
        }
    )
    write_json(temporary / "run_manifest.json", direct_manifest)
    provenance_sources = {
        name: {"path": str(path), "sha256": sha256(path)}
        for name, path in {
            **required_raw,
            "experience_records": experience_path,
            "experience_validation": experience_validation_path,
            "video": video_sources[0],
        }.items()
    }
    write_json(
        temporary / "provenance.json",
        {
            "schema_version": 1,
            "source_commit": args.source_commit,
            "high_level_trace_source": high_level_source,
            "sources": provenance_sources,
            "training_performed": False,
            "benchmark_reproduced": False,
        },
    )
    os.replace(temporary, target)
    print(
        json.dumps(
            {
                "materialized": str(target),
                "status": status,
                "actions": action_count,
                "records": len(records),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
