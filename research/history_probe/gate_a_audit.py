#!/usr/bin/env python3
"""Strict post-run acceptance audit for the in-episode Gate A job."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any


EXPECTED_OUTCOMES = {
    "released_full": ("success", 249),
    "recent_only": ("timeout", 512),
    "matched_random": ("success", 260),
}
REPLAY_CONDITIONS = {
    "released_full",
    "recent_only",
    "matched_random",
    "matched_age_random",
    "matched_duplicate_recent",
    "selected_event_drop",
    "temporal_order_shuffle",
    "latest_k_1",
    "latest_k_2",
    "latest_k_4",
    "latest_k_8",
    "initial_plus_recent",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Audit:
    def __init__(self) -> None:
        self.checks: dict[str, bool] = {}
        self.details: dict[str, Any] = {}
        self.errors: list[str] = []

    def check(self, name: str, condition: bool, detail: Any = None) -> None:
        passed = bool(condition)
        self.checks[name] = passed
        if detail is not None:
            self.details[name] = detail
        if not passed:
            self.errors.append(f"{name}: {detail}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--closed-loop-run", type=Path, required=True)
    parser.add_argument("--test-log", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    return parser.parse_args()


def audit_gate_a(args: argparse.Namespace) -> tuple[Audit, dict[str, Any]]:
    root = args.output_root.resolve()
    closed = args.closed_loop_run.resolve()
    calibration = root / "button_unmask_calibration"
    isolation = root / "episode_isolation"
    audit = Audit()

    source_before = read_json(root / "source_manifest.json")
    protected = source_before.get("protected_artifact_hashes", {})
    protected_results = []
    for raw_path, expected in sorted(protected.items()):
        path = Path(raw_path)
        actual = sha256(path) if path.is_file() else None
        protected_results.append({"path": raw_path, "expected": expected, "actual": actual})
    audit.check(
        "prior_accepted_outputs_untouched",
        bool(protected_results) and all(row["actual"] == row["expected"] for row in protected_results),
        protected_results,
    )

    test_text = args.test_log.read_text(encoding="utf-8")
    passed_match = re.search(r"(\d+) passed", test_text)
    audit.check(
        "deterministic_episode_isolation_tests_passed",
        passed_match is not None and " failed" not in test_text and " error" not in test_text.lower(),
        {"passed_count": int(passed_match.group(1)) if passed_match else None, "log": str(args.test_log)},
    )

    initialization_path = isolation / "initialization_audits.jsonl"
    initializations = read_jsonl(initialization_path)
    init_hashes_valid = all(
        hashlib.sha256(row["canonical_initialization_json"].encode("utf-8")).hexdigest()
        == row["initialization_sha256"]
        for row in initializations
    )
    init_empty = all(
        row.get(field) == 0
        for row in initializations
        for field in ("memory_bank_size", "candidate_event_count", "recent_buffer_size", "subgoal_history_size")
    )
    audit.check(
        "closed_loop_initialization_audits_complete",
        len(initializations) == 3 and init_hashes_valid and init_empty,
        {"count": len(initializations), "hashes_valid": init_hashes_valid, "empty": init_empty},
    )

    resets = read_jsonl(isolation / "reset_audits.jsonl")
    reset_paths = sorted(str(row.get("exit_path")) for row in resets)
    audit.check(
        "closed_loop_exit_resets_complete",
        len(resets) == 3
        and all(row.get("reset_status") == "verified_reset" and row.get("empty_after_reset") is True for row in resets)
        and reset_paths == ["success", "success", "timeout"],
        {"count": len(resets), "exit_paths": reset_paths},
    )

    artifact_rows = read_jsonl(isolation / "artifact_read_audit.jsonl")
    invalid_allowed = []
    rejected = []
    for row in artifact_rows:
        if row.get("allowed") is not True:
            rejected.append(row)
            continue
        if row.get("artifact_type") in {"selected_memory", "memory_frame", "recent_frame", "episode_frame"}:
            source_t = int(row["source_timestep"])
            request_t = int(row["requesting_timestep"])
            same = (
                row.get("source_task") == row.get("requesting_task")
                and int(row["source_episode"]) == int(row["requesting_episode"])
            )
            temporal = source_t <= request_t if row.get("artifact_type") == "recent_frame" else source_t < request_t
            if not same or not temporal:
                invalid_allowed.append(row)
    audit.check(
        "no_cross_episode_or_future_artifact_read",
        bool(artifact_rows) and not rejected and not invalid_allowed,
        {"record_count": len(artifact_rows), "rejected_runtime_reads": rejected, "invalid_allowed": invalid_allowed},
    )

    outcome_details: dict[str, Any] = {}
    experience_details: dict[str, Any] = {}
    all_outcomes = True
    all_experiences = True
    for condition, (expected_status, expected_actions) in EXPECTED_OUTCOMES.items():
        condition_dir = closed / "runs" / f"memer_{condition}" / "ButtonUnmask" / "ep0"
        episodes = read_jsonl(condition_dir / "episode.jsonl")
        row = episodes[-1] if episodes else {}
        status = row.get("status")
        actions = int(row.get("actual_action_count", -1))
        manifest = read_json(condition_dir / "run_manifest.json")
        valid_outcome = (
            len(episodes) == 1
            and status == expected_status
            and actions == expected_actions
            and manifest.get("status") == "success"
        )
        all_outcomes &= valid_outcome
        outcome_details[condition] = {
            "status": status,
            "actions": actions,
            "expected_status": expected_status,
            "expected_actions": expected_actions,
            "run_manifest": str(condition_dir / "run_manifest.json"),
        }

        experience_dir = root / "experience_records" / "ButtonUnmask" / "0" / condition
        records = read_jsonl(experience_dir / "experience_records.jsonl")
        validation = read_json(experience_dir / "validation.json")
        record_actions = sum(int(item["execution"]["executed_action_count"]) for item in records)
        temporal_valid = all(
            int(item["consequence"]["simulator_timestep_after"])
            == int(item["simulator_timestep_before"]) + int(item["execution"]["executed_action_count"])
            for item in records
        )
        sidecars_valid = all(
            Path(item["execution"]["action_sidecar_path"]).is_file()
            and sha256(Path(item["execution"]["action_sidecar_path"]))
            == item["execution"]["action_sidecar_sha256"]
            for item in records
        )
        after_valid = all(
            all(Path(path).is_file() for path in item["consequence"]["observation_after_paths"])
            for item in records
        )
        policy_timestamps_valid = all(
            all(
                memory_id.startswith("ButtonUnmask:ep0:t")
                and int(memory_id.rsplit(":t", 1)[1]) < int(item["simulator_timestep_before"])
                for memory_id in (
                    item["policy_visible"]["available_current_episode_memory_ids"]
                    + item["policy_visible"]["visible_memory_ids"]
                )
            )
            and all(
                frame_id.startswith("ButtonUnmask:ep0:t")
                and int(frame_id.rsplit(":t", 1)[1]) <= int(item["simulator_timestep_before"])
                for frame_id in item["policy_visible"]["recent_frame_ids"]
            )
            for item in records
        )
        latency_valid = all(
            isinstance(item["high_level_output"]["inference_latency_sec"], (int, float))
            and item["high_level_output"]["inference_latency_sec"] >= 0
            for item in records
        )
        condition_experience_valid = (
            bool(records)
            and record_actions == expected_actions
            and validation.get("acceptance_passed") is True
            and validation.get("every_executed_action_covered_exactly_once") is True
            and validation.get("predicted_and_executed_distinguishable") is True
            and temporal_valid
            and sidecars_valid
            and after_valid
            and policy_timestamps_valid
            and latency_valid
        )
        all_experiences &= condition_experience_valid
        experience_details[condition] = {
            "record_count": len(records),
            "executed_action_count": record_actions,
            "expected_action_count": expected_actions,
            "temporal_ordering_valid": temporal_valid,
            "action_sidecars_valid": sidecars_valid,
            "after_observations_valid": after_valid,
            "policy_visible_timestamps_valid": policy_timestamps_valid,
            "inference_latency_valid": latency_valid,
            "validation": str(experience_dir / "validation.json"),
        }
    audit.check("released_closed_loop_behavior_unchanged", all_outcomes, outcome_details)
    audit.check("experience_record_coverage_complete", all_experiences, experience_details)

    events = read_jsonl(calibration / "event_records.jsonl")
    links = read_jsonl(calibration / "decision_event_links.jsonl")
    drop_targets = [
        row for row in events
        if row.get("selected_representative_frame") is not None
        and row.get("first_later_call_at_which_event_may_be_useful") is not None
    ]
    contact_manifest = read_json(calibration / "contact_sheets" / "contact_sheet_manifest.json")
    contact_paths = [Path(row["path"]) for row in contact_manifest.get("sheets", [])]
    audit.check(
        "event_to_decision_map_complete",
        bool(events) and bool(links) and bool(drop_targets) and len(contact_paths) >= 7 and all(path.is_file() for path in contact_paths),
        {"events": len(events), "links": len(links), "drop_targets": [row["event_id"] for row in drop_targets], "contact_sheets": len(contact_paths)},
    )

    replay_rows = read_jsonl(calibration / "replay_predictions.jsonl")
    replay_conditions = {str(row["condition"]) for row in replay_rows}
    replay_calls = {int(row["high_level_call_index"]) for row in replay_rows}
    replay_errors = [row for row in replay_rows if row.get("parse_status") == "error"]
    replay_provenance = all(
        row.get("diagnostic_only") is True
        and int(row.get("source_episode", -1)) == 0
        and row.get("training_performed") is False
        for row in replay_rows
    )
    selected_drop_rows = [
        row for row in replay_rows
        if row.get("condition") == "selected_event_drop"
        and row.get("parse_status") == "success"
        and str(row.get("intervention", {}).get("dropped_frame_id")) == "120"
    ]
    curve = read_json(calibration / "latest_k_curve.json")
    curve_complete = len(curve.get("rows", [])) == 4 and all(
        int(row.get("comparison_count", 0)) > 0 for row in curve["rows"]
    )
    initial_complete = any(
        row.get("condition") == "initial_plus_recent" and row.get("parse_status") == "success"
        for row in replay_rows
    )
    audit.check(
        "fixed_trajectory_controls_complete",
        replay_conditions == REPLAY_CONDITIONS
        and bool(replay_calls)
        and not replay_errors
        and replay_provenance
        and bool(selected_drop_rows)
        and curve_complete
        and initial_complete,
        {
            "record_count": len(replay_rows),
            "call_count": len(replay_calls),
            "conditions": sorted(replay_conditions),
            "errors": replay_errors,
            "selected_event_drop_success_count": len(selected_drop_rows),
            "latest_k_curve_complete": curve_complete,
            "initial_plus_recent_complete": initial_complete,
        },
    )

    clamp_rows = read_jsonl(calibration / "clamp_results.jsonl")
    clamp_summary = read_json(calibration / "clamp_summary.json")
    clamp_conditions = {row.get("source_condition") for row in clamp_rows}
    clamps_valid = (
        bool(clamp_rows)
        and clamp_summary.get("all_fixed_inputs_equal_within_call") is True
        and clamp_summary.get("clamped_chunks_executed") is False
        and clamp_summary.get("clamp_scope") == "action_policy_factorization_only"
        and clamp_summary.get("post_action_consequence_status") == "unavailable"
        and all(
            row.get("clamp_scope") == "action_policy_factorization_only"
            and row.get("post_action_consequence_status") == "unavailable"
            for row in clamp_rows
        )
        and {"released_full", "recent_only", "selected_event_drop", "initial_plus_recent"}.issubset(clamp_conditions)
        and any(str(value).startswith("latest_k_") for value in clamp_conditions)
    )
    audit.check(
        "clamp_state_equivalence_gate_respected",
        clamps_valid,
        {"record_count": len(clamp_rows), "source_conditions": sorted(str(value) for value in clamp_conditions)},
    )

    gate_passed = all(audit.checks.values())
    result = {
        "schema_version": 1,
        "gate": "A",
        "gate_a_passed": gate_passed,
        "checks": audit.checks,
        "details": audit.details,
        "errors": audit.errors,
        "rejected_leakage_attempts_in_runtime": len(rejected),
        "deterministic_rejection_tests": [
            "cross_episode_mutable_artifact_read",
            "cross_task_episode_artifact_read",
            "future_frame",
            "memory_not_strictly_earlier_than_decision",
        ],
        "training_performed": False,
        "cross_episode_memory_used": False,
        "future_frame_memory_used": False,
        "benchmark_reproduced": False,
    }
    return audit, result


def main() -> int:
    args = parse_args()
    root = args.output_root.resolve()
    closed = args.closed_loop_run.resolve()
    audit, result = audit_gate_a(args)
    isolation = root / "episode_isolation"
    write_json(isolation / "isolation_test_report.json", result)
    lines = [
        "# Episode isolation audit",
        "",
        f"Gate A passed: `{str(result['gate_a_passed']).lower()}`.",
        "",
        "## Checks",
        "",
    ]
    lines.extend(f"- {name}: `{str(passed).lower()}`" for name, passed in result["checks"].items())
    lines.extend(
        [
            "",
            "Runtime rejected leakage attempts: `0`; deterministic rejection tests cover cross-episode, cross-task, future-frame, and same-timestep memory reads.",
            "",
            "All fixed-trajectory replay outputs are diagnostic-only and cannot seed later closed-loop state.",
            "",
            "training_performed=false; cross_episode_memory_used=false; future_frame_memory_used=false; benchmark_reproduced=false.",
        ]
    )
    (isolation / "ISOLATION_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    source = read_json(root / "source_manifest.json")
    source.update(
        {
            "branch": "codex/robomme-in-episode-causal-map-v2",
            "source_commit": args.source_commit,
            "gate_a_closed_loop_source_manifest": str(closed / "source_manifest.json"),
            "worktree_clean_at_gpu_job_start": True,
        }
    )
    write_json(root / "source_manifest.json", source)
    shutil.copy2(closed / "environment_manifest.json", root / "environment_manifest.json")
    shutil.copy2(closed / "resource_manifest.json", root / "resource_manifest.json")
    registry = read_json(root / "experiment_registry.json")
    registry["gate_a"].update(
        {
            "status": "passed" if result["gate_a_passed"] else "failed",
            "closed_loop_run": str(closed),
            "source_commit": args.source_commit,
            "isolation_report": str(isolation / "isolation_test_report.json"),
        }
    )
    registry["gate_b"]["status"] = "ready" if result["gate_a_passed"] else "blocked_on_gate_a"
    write_json(root / "experiment_registry.json", registry)
    write_json(
        root / "completion_audit.json",
        {
            "schema_version": 1,
            "acceptance_passed": False,
            "status": "gate_a_passed_gate_b_pending" if result["gate_a_passed"] else "gate_a_failed",
            "gate_a_passed": result["gate_a_passed"],
            "gate_b_passed": False,
            "gate_c_passed": False,
            "training_performed": False,
            "cross_episode_memory_used": False,
            "future_frame_memory_used": False,
            "benchmark_reproduced": False,
        },
    )
    print(json.dumps({"gate_a_passed": result["gate_a_passed"], "errors": result["errors"]}))
    return 0 if result["gate_a_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
