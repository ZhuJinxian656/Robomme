from __future__ import annotations

import json
from pathlib import Path

from research.memer_repro.generate_assessments import replay_differences
from research.memer_repro.job_manifest import finish_manifest, start_manifest
from research.memer_repro.memer_causal_replay import summarize as replay_summary
from research.memer_repro.resource_sampler import collect_sample
from research.memer_repro.summarize_performance import (
    add_exclusive_durations,
    closed_loop_summary,
)


def test_exclusive_time_subtracts_only_direct_child_spans() -> None:
    events = [
        {"span_id": "parent", "parent_span_id": None, "duration_sec": 10.0},
        {"span_id": "child", "parent_span_id": "parent", "duration_sec": 4.0},
        {"span_id": "grandchild", "parent_span_id": "child", "duration_sec": 1.0},
    ]

    add_exclusive_durations(events)

    assert events[0]["exclusive_duration_sec"] == 6.0
    assert events[1]["exclusive_duration_sec"] == 3.0
    assert events[2]["exclusive_duration_sec"] == 1.0


def test_closed_loop_summary_reports_multi_task_episode_percentages() -> None:
    records = [
        {"task": "A", "episode_id": 0, "method": "oracle", "status": "success"},
        {"task": "A", "episode_id": 1, "method": "oracle", "status": "timeout"},
        {"task": "B", "episode_id": 0, "method": "oracle", "status": "success"},
    ]

    summary = closed_loop_summary(records)

    assert summary["overall"]["success_percent"] == 200 / 3
    assert summary["by_task"]["A"]["success_percent"] == 50.0
    assert summary["by_task"]["B"]["success_percent"] == 100.0
    assert summary["training_performed"] is False
    assert summary["scope"].startswith("2-task/3-episode")


def test_replay_summary_detects_first_fixed_trajectory_divergence() -> None:
    records = []
    for call in (0, 1):
        records.extend(
            [
                {
                    "high_level_call_index": call,
                    "condition": "released_full",
                    "raw_response": f"full-{call}",
                    "parsed_subgoal": "same",
                    "parse_status": "success",
                    "inference_latency_sec": 1.0,
                },
                {
                    "high_level_call_index": call,
                    "condition": "recent_only",
                    "raw_response": f"full-{call}" if call == 0 else "different",
                    "parsed_subgoal": "same" if call == 0 else "changed",
                    "parse_status": "success",
                    "inference_latency_sec": 1.0,
                },
                {
                    "high_level_call_index": call,
                    "condition": "matched_random",
                    "raw_response": f"full-{call}",
                    "parsed_subgoal": "same",
                    "parse_status": "success",
                    "inference_latency_sec": 1.0,
                },
            ]
        )

    summary = replay_summary(records, [])

    assert summary["first_divergence_call_index"]["released_full_vs_recent_only"] == 1
    assert summary["trajectory_held_fixed"] is True
    assert summary["counterfactual_state_shared_across_conditions"] is False


def test_causal_difference_classification_separates_grounding_and_timing() -> None:
    predictions = [
        {
            "high_level_call_index": 0,
            "condition": "released_full",
            "parsed_subgoal": "move",
            "parsed_grounded_coordinates": [],
            "predicted_keyframe_positions": [],
        },
        {
            "high_level_call_index": 0,
            "condition": "recent_only",
            "parsed_subgoal": "move",
            "parsed_grounded_coordinates": [],
            "predicted_keyframe_positions": [],
        },
        {
            "high_level_call_index": 1,
            "condition": "released_full",
            "parsed_subgoal": "press <10, 20>",
            "parsed_grounded_coordinates": [[10, 20]],
            "predicted_keyframe_positions": [1],
        },
        {
            "high_level_call_index": 1,
            "condition": "recent_only",
            "parsed_subgoal": "move",
            "parsed_grounded_coordinates": [],
            "predicted_keyframe_positions": [2],
        },
    ]

    differences = replay_differences(predictions)

    assert differences["semantic_subgoal_change_calls"] == []
    assert differences["subgoal_transition_timing_change_calls"] == [1]
    assert differences["grounding_coordinate_change_calls"] == [1]
    assert differences["keyframe_write_change_calls"] == [1]


def test_resource_sampler_is_best_effort_without_gpu_runtime() -> None:
    sample, current_cpu = collect_sample(
        run_id="test",
        policy_pid=None,
        evaluator_pid=None,
        previous_cpu=None,
    )

    assert sample["run_id"] == "test"
    assert sample["allowed_cpu_count"] >= 1
    assert isinstance(sample["errors"], list)
    assert current_cpu is None or len(current_cpu) == 2


def test_manifest_final_metadata_cannot_override_safety_flags(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    start_manifest(
        run_dir,
        stage="profile",
        source_commit="c" * 40,
        required_gpus=2,
        entrypoint="runner.sh",
        metadata={"task": "ButtonUnmask", "training_performed": True},
    )
    episode_log = run_dir / "episode.jsonl"
    episode_log.write_text(
        json.dumps(
            {
                "actual_action_count": 257,
                "wall_clock_duration_sec": 12.5,
                "status": "timeout",
                "effective_action_limit": 257,
                "requested_max_steps": 256,
                "step_budget_semantics": "released",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = finish_manifest(
        run_dir,
        requested_status="success",
        exit_code=0,
        episode_log=episode_log,
        metadata={"benchmark_reproduced": True},
    )

    assert result["actual_action_count"] == 257
    assert result["wall_clock_duration_sec"] == 12.5
    assert result["training_performed"] is False
    assert result["benchmark_reproduced"] is False
