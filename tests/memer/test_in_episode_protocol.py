from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from examples.robomme.in_episode_protocol import (
    ArtifactReadAuditor,
    EpisodeLeakageError,
    ExperienceRecorder,
    FrameRef,
    build_initialization_audit,
    clamp_execution_scope,
    consequence_assimilation_satisfied,
    implementation_target_decision,
    initial_plus_recent,
    latest_k,
    matched_age_random,
    matched_duplicate_recent,
    selected_event_drop,
    select_adaptive_tasks,
    temporal_order_shuffle,
    validate_failure_label,
)


def frame(index: int, *, episode: int = 0, event: str | None = None) -> FrameRef:
    return FrameRef(
        frame_id=f"frame-{index}",
        path=f"/episode-{episode}/step_{index}_image.png",
        task="ButtonUnmask",
        episode_id=episode,
        timestep=index,
        event_id=event,
    )


def test_initialization_hash_is_stable_and_excludes_runtime_identity() -> None:
    kwargs = {
        "task": "ButtonUnmask",
        "episode_id": 0,
        "seed": 7,
        "policy_condition": "released_full",
        "memory_bank_size": 0,
        "candidate_event_count": 0,
        "recent_buffer_size": 0,
        "subgoal_history_size": 0,
        "recurrent_state_reset_status": "not_applicable",
        "fast_weight_reset_status": "not_applicable",
        "vlm_cache_reset_status": "unobservable",
        "intervention_rng_initialization": {"seed": 7, "call_index": 0},
        "first_valid_frame_id": "ButtonUnmask:ep0:t0",
        "simulator_reset_identifier": "ButtonUnmask:ep0",
        "policy_checkpoint_revision": {"memer": "abc"},
    }
    first = build_initialization_audit(**kwargs)
    second = build_initialization_audit(**kwargs)
    assert first["initialization_sha256"] == second["initialization_sha256"]
    assert "timestamp" not in first["canonical_initialization_json"]
    assert "0x" not in first["canonical_initialization_json"]


def test_initialization_hash_rejects_unproven_reset_word() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        build_initialization_audit(
            task="ButtonUnmask",
            episode_id=0,
            seed=7,
            policy_condition="released_full",
            memory_bank_size=0,
            candidate_event_count=0,
            recent_buffer_size=0,
            subgoal_history_size=0,
            recurrent_state_reset_status="assumed_reset",
            fast_weight_reset_status="not_applicable",
            vlm_cache_reset_status="unobservable",
            intervention_rng_initialization={"seed": 7},
            first_valid_frame_id="frame-0",
            simulator_reset_identifier="reset-0",
            policy_checkpoint_revision="abc",
        )


def test_artifact_audit_allows_current_episode_and_immutable_reads(tmp_path: Path) -> None:
    auditor = ArtifactReadAuditor(tmp_path / "artifact_read_audit.jsonl")
    earlier = auditor.audit(
        requested="frame-3",
        artifact_type="selected_memory",
        source_task="ButtonUnmask",
        source_episode=0,
        source_timestep=3,
        requesting_task="ButtonUnmask",
        requesting_episode=0,
        requesting_timestep=5,
    )
    checkpoint = auditor.audit(
        requested="checkpoint-1300",
        artifact_type="model_checkpoint",
        source_task=None,
        source_episode=None,
        source_timestep=None,
        requesting_task="ButtonUnmask",
        requesting_episode=0,
        requesting_timestep=0,
    )
    assert earlier["allowed"] is True
    assert checkpoint["allowed"] is True


@pytest.mark.parametrize(
    ("source_episode", "source_timestep", "reason"),
    [(1, 2, "cross_episode_mutable_artifact"), (0, 6, "future_frame")],
)
def test_artifact_audit_records_then_rejects_leakage(
    tmp_path: Path, source_episode: int, source_timestep: int, reason: str
) -> None:
    path = tmp_path / "artifact_read_audit.jsonl"
    auditor = ArtifactReadAuditor(path)
    with pytest.raises(EpisodeLeakageError, match=reason):
        auditor.audit(
            requested="bad-frame",
            artifact_type="selected_memory",
            source_task="ButtonUnmask",
            source_episode=source_episode,
            source_timestep=source_timestep,
            requesting_task="ButtonUnmask",
            requesting_episode=0,
            requesting_timestep=5,
        )
    assert f'"rejection_reason": "{reason}"' in path.read_text()


def test_same_timestep_is_allowed_only_as_current_observation(tmp_path: Path) -> None:
    auditor = ArtifactReadAuditor(tmp_path / "audit.jsonl")
    with pytest.raises(EpisodeLeakageError, match="strictly_earlier"):
        auditor.audit(
            requested="frame-5",
            artifact_type="selected_memory",
            source_task="ButtonUnmask",
            source_episode=0,
            source_timestep=5,
            requesting_task="ButtonUnmask",
            requesting_episode=0,
            requesting_timestep=5,
        )
    assert auditor.audit(
        requested="frame-5",
        artifact_type="recent_frame",
        source_task="ButtonUnmask",
        source_episode=0,
        source_timestep=5,
        requesting_task="ButtonUnmask",
        requesting_episode=0,
        requesting_timestep=5,
        allow_current_observation=True,
    )["allowed"]


def test_matched_age_random_is_deterministic_same_episode_and_no_replacement() -> None:
    selected = [frame(3), frame(12)]
    recent = [frame(18), frame(19)]
    history = [frame(index) for index in range(20)]
    first, audit = matched_age_random(
        selected,
        history,
        recent,
        task="ButtonUnmask",
        episode_id=0,
        decision_timestep=20,
        exclusion_window=1,
        seed=7,
        call_index=2,
    )
    second, second_audit = matched_age_random(
        selected,
        history,
        recent,
        task="ButtonUnmask",
        episode_id=0,
        decision_timestep=20,
        exclusion_window=1,
        seed=7,
        call_index=2,
    )
    assert first == second
    assert audit["derived_seed"] == second_audit["derived_seed"]
    assert len(set(item.frame_id for item in first)) == 2
    assert all(item.episode_id == 0 and item.timestep < 20 for item in first)


def test_matched_age_rejects_cross_episode_selected_frame() -> None:
    with pytest.raises(EpisodeLeakageError, match="cross-episode"):
        matched_age_random(
            [frame(3, episode=1)],
            [frame(index) for index in range(6)],
            [],
            task="ButtonUnmask",
            episode_id=0,
            decision_timestep=6,
            exclusion_window=0,
            seed=7,
            call_index=0,
        )


def test_duplicate_recent_matches_count_without_nonlocal_evidence() -> None:
    visible, audit = matched_duplicate_recent(5, [frame(8), frame(9)])
    assert [item.frame_id for item in visible] == [
        "frame-8", "frame-9", "frame-8", "frame-9", "frame-8"
    ]
    assert audit["duplication_counts"] == {"frame-8": 3, "frame-9": 2}


def test_event_drop_shuffle_latest_k_and_initial_anchor() -> None:
    selected = [frame(2), frame(5, event="reveal"), frame(9)]
    dropped, drop_audit = selected_event_drop(selected, dropped_frame_id="frame-5")
    assert [item.frame_id for item in dropped] == ["frame-2", "frame-9"]
    assert drop_audit["dropped_event_id"] == "reveal"
    shuffled, shuffle_audit = temporal_order_shuffle(
        selected, seed=7, task="ButtonUnmask", episode_id=0, call_index=2
    )
    assert set(shuffled) == set(selected)
    assert shuffle_audit["original_order"] != shuffle_audit["shuffled_order"]
    assert temporal_order_shuffle(
        selected, seed=7, task="ButtonUnmask", episode_id=0, call_index=2
    )[0] == shuffled
    assert [item.frame_id for item in latest_k(selected, 2)[0]] == ["frame-5", "frame-9"]
    assert initial_plus_recent([frame(0), frame(1)], first_execution_frame_id="frame-0")[0] == [frame(0)]


def test_experience_record_covers_exact_executed_prefix(tmp_path: Path) -> None:
    recorder = ExperienceRecorder(
        tmp_path,
        task="ButtonUnmask",
        episode_id=0,
        seed=7,
        method="memer",
        condition="released_full",
        source_commit="abc",
        checkpoint_revisions={"memer": "checkpoint-1300"},
        run_manifest_path="run_manifest.json",
        diagnostic_only=False,
    )
    policy_visible = {
        "observation_before_paths": [],
        "observation_before_ids": ["ButtonUnmask:ep0:t0"],
        "available_current_episode_memory_ids": [],
        "visible_memory_ids": [],
        "recent_frame_ids": ["ButtonUnmask:ep0:t0"],
        "task_instruction": "press the button",
    }
    evaluator_only = {
        "oracle_object_state_before": None,
        "oracle_task_progress_before": None,
        "oracle_simple_subgoal_before": "press",
        "oracle_grounded_subgoal_before": "press <1, 2>",
        "annotation_status": "partial",
    }
    predicted = np.arange(32, dtype=np.float32).reshape(4, 8)
    recorder.start_chunk(
        high_level_call_index=0,
        simulator_timestep_before=0,
        policy_visible=policy_visible,
        evaluator_only=evaluator_only,
        high_level_output={},
        predicted_action_chunk=predicted,
    )
    for action in predicted[:3]:
        recorder.append_executed_action(action)
    record = recorder.finish_chunk(
        simulator_timestep_after=3,
        early_chunk_termination_reason="success",
        consequence={"observation_after_paths": [], "observation_after_ids": ["ButtonUnmask:ep0:t3"]},
    )
    summary = recorder.validate_and_write_summary()
    assert record["execution"]["executed_action_count"] == 3
    assert record["low_level_output"]["predicted_action_chunk_shape"] == [4, 8]
    assert summary["acceptance_passed"] is True
    sidecar = np.load(record["execution"]["action_sidecar_path"])
    np.testing.assert_array_equal(sidecar["predicted"], predicted)
    np.testing.assert_array_equal(sidecar["executed"], predicted[:3])


def test_clamp_state_equivalence_gate_and_action_only_fallback() -> None:
    allowed = clamp_execution_scope(
        simulator_state_hash_equal=True,
        robot_state_equal=True,
        task_state_equal=True,
        object_state_equal=True,
        rng_state_equal=True,
    )
    rejected = clamp_execution_scope(
        simulator_state_hash_equal=False,
        robot_state_equal=True,
        task_state_equal=None,
        object_state_equal=None,
        rng_state_equal=None,
    )
    assert allowed["may_execute_clamped_chunk"] is True
    assert rejected == {
        "simulator_state_equivalent": False,
        "clamp_scope": "action_policy_factorization_only",
        "post_action_consequence_status": "unavailable",
        "may_execute_clamped_chunk": False,
    }


def test_consequence_assimilation_requires_all_operational_criteria() -> None:
    event = {
        "category": "consequence_assimilation",
        "action_actually_executed": True,
        "informative_consequence_occurred": True,
        "consequence_policy_observable": True,
        "later_decision_available": True,
        "later_decision_ignored_or_contradicted_consequence": True,
    }
    assert consequence_assimilation_satisfied(event)
    validate_failure_label(event)
    event["consequence_policy_observable"] = False
    assert not consequence_assimilation_satisfied(event)
    with pytest.raises(ValueError, match="operational criteria"):
        validate_failure_label(event)


def test_adaptive_task_selection_is_scored_bounded_and_not_mechanical() -> None:
    base = {
        "oracle_feasible": True,
        "full_recent_divergence": True,
        "full_control_divergence": True,
        "factorization_clear": True,
        "consequence_assimilation_evidence": True,
        "architecture_contrast": True,
        "infrastructure_clean": True,
        "events_clear": True,
    }
    profiles = [{"task": name, **base} for name in ("A", "B", "C", "D")]
    selected = select_adaptive_tasks(profiles, threshold=5.0, limit=3)
    assert len(selected) == 3
    assert [item["task"] for item in selected] == ["A", "B", "C"]


def test_recommendation_threshold_and_mandatory_f_fallback() -> None:
    evidence = {
        "proposed_target": "C",
        "recurrence": True,
        "executor_control": True,
        "causal_support": True,
        "simpler_baselines_ruled_out": False,
        "information_mechanism_consistency": True,
        "protocol_integrity": True,
    }
    rejected = implementation_target_decision(evidence)
    assert rejected["selected_target"] == "F"
    assert rejected["mandatory_f_fallback_applied"] is True
    evidence["simpler_baselines_ruled_out"] = True
    assert implementation_target_decision(evidence)["selected_target"] == "C"


def test_recurrent_target_has_additional_threshold() -> None:
    evidence = {
        "proposed_target": "D",
        "recurrence": True,
        "executor_control": True,
        "causal_support": True,
        "simpler_baselines_ruled_out": True,
        "information_mechanism_consistency": True,
        "protocol_integrity": True,
        "e3_or_e4_supported": True,
        "fixed_budget_buffer_insufficient": False,
        "structured_belief_insufficient": True,
        "compressed_or_fast_state_needed": True,
        "repeats_beyond_one_trajectory": True,
    }
    assert implementation_target_decision(evidence)["selected_target"] == "F"
    evidence["fixed_budget_buffer_insufficient"] = True
    assert implementation_target_decision(evidence)["selected_target"] == "D"
