from __future__ import annotations

import json
from pathlib import Path

from research.memer_repro.completion_audit import (
    READ_MODES,
    audit_first_warm_labels,
    audit_manifests,
    audit_replay,
    expected_manifest_paths,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(value) + "\n" for value in values),
        encoding="utf-8",
    )


def manifest() -> dict:
    return {
        "status": "success",
        "exit_code": 0,
        "required_gpus": 2,
        "training_performed": False,
        "benchmark_reproduced": False,
        "task": "ButtonUnmask",
        "episode": 0,
        "seed": 7,
        "method": "memer",
        "memer_read_mode": "released_full",
        "source_commit": "c" * 40,
        "checkpoint_paths": {"memer": "/checkpoint"},
        "checkpoint_revisions": {"memer": "r" * 40},
        "renderer": "SwiftShader CPU Vulkan fallback",
        "requested_max_steps": 512,
        "effective_action_limit": 512,
        "actual_action_count": 249,
        "wall_clock_duration_sec": 10.0,
    }


def test_expected_manifest_set_has_two_roots_six_conditions_and_replay(
    tmp_path: Path,
) -> None:
    paths = expected_manifest_paths(tmp_path)

    assert len(paths) == 9
    assert paths[0] == tmp_path / "compatibility_profile" / "run_manifest.json"
    assert paths[4] == tmp_path / "closed_loop_causal" / "run_manifest.json"
    assert paths[-1] == tmp_path / "fixed_trajectory_replay" / "run_manifest.json"


def test_manifest_audit_requires_exact_successful_field_complete_set(
    tmp_path: Path,
) -> None:
    paths = expected_manifest_paths(tmp_path)
    for path in paths:
        write_json(path, manifest())

    missing, unexpected, errors = audit_manifests(tmp_path)

    assert missing == []
    assert unexpected == []
    assert errors == []

    broken = manifest()
    broken.pop("renderer")
    write_json(paths[2], broken)
    assert any("renderer" in error for error in audit_manifests(tmp_path)[2])


def test_first_warm_audit_requires_one_first_call_per_server_restore() -> None:
    valid = {
        "compatibility_profile": ["first_after_server_restore", "warm", "warm"],
        "closed_loop_causal": ["first_after_server_restore", "warm"],
    }

    assert audit_first_warm_labels(valid) == []
    valid["compatibility_profile"].append("first_after_server_restore")
    assert "expected exactly one" in audit_first_warm_labels(valid)[0]


def test_replay_audit_proves_three_fixed_independent_conditions_per_call(
    tmp_path: Path,
) -> None:
    original_path = (
        tmp_path
        / "closed_loop_causal"
        / "runs"
        / "memer_released_full"
        / "ButtonUnmask"
        / "ep0"
        / "per_high_level_call.jsonl"
    )
    originals = [{"high_level_call_index": index} for index in range(3)]
    write_jsonl(original_path, originals)
    predictions = []
    for index in range(3):
        for mode in sorted(READ_MODES):
            predictions.append(
                {
                    "high_level_call_index": index,
                    "condition": mode,
                    "original_recent_indices": [index],
                    "original_selected_memory": [{"index": 0}],
                    "memory_snapshot_evolved": False,
                }
            )
    replay_dir = tmp_path / "fixed_trajectory_replay"
    write_jsonl(replay_dir / "replay_predictions.jsonl", predictions)
    write_json(
        replay_dir / "replay_summary.json",
        {
            "trajectory_held_fixed": True,
            "recent_observations_held_fixed": True,
            "pre_call_memory_snapshots_held_fixed": True,
            "counterfactual_state_shared_across_conditions": False,
            "determinism_checks": [{"raw_identical": True, "parsed_identical": True} for _ in range(3)],
        },
    )

    assert audit_replay(tmp_path) == []

    predictions[1]["original_recent_indices"] = [999]
    write_jsonl(replay_dir / "replay_predictions.jsonl", predictions)
    assert any("fixed inputs differ" in error for error in audit_replay(tmp_path))
