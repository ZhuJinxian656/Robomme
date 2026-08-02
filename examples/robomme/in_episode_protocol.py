"""Strict within-episode causal-diagnosis primitives for RoboMME.

This module is deliberately dependency-light. It contains no model or simulator
code and performs no training.  The released evaluation path imports it only
when the new diagnostic flags are set.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


RESET_STATUSES = ("verified_reset", "not_applicable", "unobservable")
MEMER_DIAGNOSTIC_READ_MODES = (
    "released_full",
    "recent_only",
    "matched_random",
    "matched_age_random",
    "matched_duplicate_recent",
    "selected_event_drop",
    "temporal_order_shuffle",
    "latest_k",
    "initial_plus_recent",
)
FAILURE_CATEGORIES = (
    "write_index",
    "read_use",
    "validity_budget",
    "task_belief_reason",
    "ground",
    "execute",
    "consequence_assimilation",
)
OBSERVABILITY_VALUES = (
    "not_applicable",
    "unobservable",
    "insufficient_evidence",
    "causally_inferred",
    "directly_observed",
)


class EpisodeProtocolError(RuntimeError):
    """Base class for a strict in-episode protocol violation."""


class EpisodeLeakageError(EpisodeProtocolError):
    """A policy attempted to consume cross-episode or future information."""


class ExperienceValidationError(EpisodeProtocolError):
    """An ExperienceRecord is incomplete or temporally invalid."""


def canonical_json(value: Any) -> str:
    """Return stable canonical JSON suitable for initialization hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        json.dump(dict(record), handle, sort_keys=True)
        handle.write("\n")


def _check_reset_status(name: str, value: str) -> None:
    if value not in RESET_STATUSES:
        raise ValueError(f"{name} must be one of {RESET_STATUSES}, got {value!r}")


def build_initialization_audit(
    *,
    task: str,
    episode_id: int,
    seed: int,
    policy_condition: str,
    memory_bank_size: int,
    candidate_event_count: int,
    recent_buffer_size: int,
    subgoal_history_size: int,
    recurrent_state_reset_status: str,
    fast_weight_reset_status: str,
    vlm_cache_reset_status: str,
    intervention_rng_initialization: Mapping[str, Any],
    first_valid_frame_id: str,
    simulator_reset_identifier: str,
    policy_checkpoint_revision: Mapping[str, Any] | str,
    low_level_policy_reset_status: str = "verified_reset",
) -> dict[str, Any]:
    """Build and hash the canonical state observed at episode initialization."""
    for name, value in (
        ("recurrent_state_reset_status", recurrent_state_reset_status),
        ("fast_weight_reset_status", fast_weight_reset_status),
        ("vlm_cache_reset_status", vlm_cache_reset_status),
        ("low_level_policy_reset_status", low_level_policy_reset_status),
    ):
        _check_reset_status(name, value)
    counts = {
        "memory_bank_size": memory_bank_size,
        "candidate_event_count": candidate_event_count,
        "recent_buffer_size": recent_buffer_size,
        "subgoal_history_size": subgoal_history_size,
    }
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()):
        raise ValueError(f"episode initialization counts must be non-negative integers: {counts}")
    canonical_state = {
        "schema_version": 1,
        "task": task,
        "episode_id": episode_id,
        "seed": seed,
        "policy_condition": policy_condition,
        **counts,
        "recurrent_state_reset_status": recurrent_state_reset_status,
        "fast_weight_reset_status": fast_weight_reset_status,
        "vlm_cache_reset_status": vlm_cache_reset_status,
        "low_level_policy_reset_status": low_level_policy_reset_status,
        "intervention_rng_initialization": dict(intervention_rng_initialization),
        "first_valid_frame_id": first_valid_frame_id,
        "simulator_reset_identifier": simulator_reset_identifier,
        "policy_checkpoint_revision": policy_checkpoint_revision,
    }
    return {
        **canonical_state,
        "canonical_initialization_json": canonical_json(canonical_state),
        "initialization_sha256": stable_sha256(canonical_state),
    }


@dataclasses.dataclass(frozen=True)
class EpisodeRef:
    task: str
    episode_id: int
    timestep: int


@dataclasses.dataclass(frozen=True)
class FrameRef:
    frame_id: str
    path: str
    task: str
    episode_id: int
    timestep: int
    event_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class ArtifactReadAuditor:
    """Validate and log reads of episode-derived mutable artifacts."""

    IMMUTABLE_TYPES = {
        "model_checkpoint",
        "tokenizer",
        "processor",
        "simulator_asset",
        "static_config",
        "source_code",
        "immutable_cache",
        "shader_runtime",
    }

    def __init__(self, path: str | Path | None):
        self.path = Path(path).expanduser().resolve() if path else None
        self.records: list[dict[str, Any]] = []

    def audit(
        self,
        *,
        requested: str,
        artifact_type: str,
        source_task: str | None,
        source_episode: int | None,
        source_timestep: int | None,
        requesting_task: str,
        requesting_episode: int,
        requesting_timestep: int,
        allow_current_observation: bool = False,
        diagnostic_only: bool = False,
    ) -> dict[str, Any]:
        reason: str | None = None
        if artifact_type in self.IMMUTABLE_TYPES:
            allowed = True
        elif source_task is None or source_episode is None or source_timestep is None:
            allowed = False
            reason = "missing_episode_provenance"
        elif source_task != requesting_task:
            allowed = False
            reason = "cross_task_episode_artifact"
        elif source_episode != requesting_episode:
            allowed = False
            reason = "cross_episode_mutable_artifact"
        elif source_timestep > requesting_timestep:
            allowed = False
            reason = "future_frame"
        elif source_timestep == requesting_timestep and not allow_current_observation:
            allowed = False
            reason = "memory_not_strictly_earlier_than_decision"
        else:
            allowed = True

        record = {
            "schema_version": 1,
            "requested_path_or_memory_id": requested,
            "artifact_type": artifact_type,
            "source_task": source_task,
            "source_episode": source_episode,
            "source_timestep": source_timestep,
            "requesting_task": requesting_task,
            "requesting_episode": requesting_episode,
            "requesting_timestep": requesting_timestep,
            "allowed": allowed,
            "rejection_reason": reason,
            "diagnostic_only": diagnostic_only,
        }
        self.records.append(record)
        if self.path is not None:
            append_jsonl(self.path, record)
        if not allowed:
            raise EpisodeLeakageError(
                f"rejected {artifact_type} read {requested!r}: {reason}; "
                f"source={source_task}/ep{source_episode}/t{source_timestep}, "
                f"request={requesting_task}/ep{requesting_episode}/t{requesting_timestep}"
            )
        return record


def derive_intervention_seed(seed: int, task: str, episode_id: int, call_index: int, mode: str) -> int:
    material = f"{seed}:{task}:{episode_id}:{call_index}:{mode}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _frame_key(frame: FrameRef) -> tuple[str, int, int, str]:
    return frame.task, frame.episode_id, frame.timestep, frame.frame_id


def validate_control_pool(
    frames: Sequence[FrameRef], *, task: str, episode_id: int, decision_timestep: int
) -> None:
    for frame in frames:
        if frame.task != task or frame.episode_id != episode_id:
            raise EpisodeLeakageError(f"control frame is cross-episode: {frame.as_dict()}")
        if frame.timestep >= decision_timestep:
            raise EpisodeLeakageError(f"control frame is not earlier than the decision: {frame.as_dict()}")


def matched_age_random(
    selected: Sequence[FrameRef],
    history: Sequence[FrameRef],
    recent: Sequence[FrameRef],
    *,
    task: str,
    episode_id: int,
    decision_timestep: int,
    exclusion_window: int,
    seed: int,
    call_index: int,
) -> tuple[list[FrameRef], dict[str, Any]]:
    """Match each selected frame's age with same-episode non-selected history."""
    if exclusion_window < 0:
        raise ValueError("exclusion_window must be non-negative")
    validate_control_pool(selected, task=task, episode_id=episode_id, decision_timestep=decision_timestep)
    selected_keys = {_frame_key(frame) for frame in selected}
    recent_keys = {_frame_key(frame) for frame in recent}
    selected_times = [frame.timestep for frame in selected]
    eligible = [
        frame
        for frame in history
        if frame.task == task
        and frame.episode_id == episode_id
        and frame.timestep < decision_timestep
        and _frame_key(frame) not in selected_keys
        and _frame_key(frame) not in recent_keys
        and all(abs(frame.timestep - value) > exclusion_window for value in selected_times)
    ]
    rng_seed = derive_intervention_seed(seed, task, episode_id, call_index, "matched_age_random")
    rng = random.Random(rng_seed)
    remaining = list(eligible)
    replacements: list[FrameRef] = []
    rows: list[dict[str, Any]] = []
    replacement_used = False
    for target in selected:
        pool = remaining if remaining else eligible
        if not pool:
            raise EpisodeProtocolError("matched_age_random has no eligible same-episode history")
        minimum_error = min(abs(item.timestep - target.timestep) for item in pool)
        tied = [item for item in pool if abs(item.timestep - target.timestep) == minimum_error]
        chosen = rng.choice(sorted(tied, key=_frame_key))
        if not remaining:
            replacement_used = True
        elif chosen in remaining:
            remaining.remove(chosen)
        replacements.append(chosen)
        rows.append(
            {
                "target_frame_id": target.frame_id,
                "target_selected_frame_age": decision_timestep - target.timestep,
                "replacement_frame_id": chosen.frame_id,
                "replacement_frame_age": decision_timestep - chosen.timestep,
                "absolute_age_error": minimum_error,
            }
        )
    replacements.sort(key=lambda item: item.timestep)
    return replacements, {
        "intervention_mode": "matched_age_random",
        "eligible_pool": [item.as_dict() for item in eligible],
        "exclusion_window": exclusion_window,
        "replacement_used": replacement_used,
        "intervention_seed": seed,
        "derived_seed": rng_seed,
        "matches": rows,
    }


def matched_duplicate_recent(
    selected_count: int, recent: Sequence[FrameRef]
) -> tuple[list[FrameRef], dict[str, Any]]:
    if selected_count < 0:
        raise ValueError("selected_count must be non-negative")
    if selected_count and not recent:
        raise EpisodeProtocolError("matched_duplicate_recent needs at least one recent frame")
    duplicated = [recent[index % len(recent)] for index in range(selected_count)] if recent else []
    counts: dict[str, int] = {}
    for frame in duplicated:
        counts[frame.frame_id] = counts.get(frame.frame_id, 0) + 1
    return duplicated, {
        "intervention_mode": "matched_duplicate_recent",
        "requested_visible_memory_count": selected_count,
        "duplicated_recent_frame_ids": [frame.frame_id for frame in duplicated],
        "duplication_counts": counts,
    }


def selected_event_drop(
    selected: Sequence[FrameRef], *, dropped_frame_id: str
) -> tuple[list[FrameRef], dict[str, Any]]:
    matches = [frame for frame in selected if frame.frame_id == dropped_frame_id]
    if len(matches) != 1:
        raise EpisodeProtocolError(
            f"selected_event_drop requires exactly one matching frame, found {len(matches)}"
        )
    retained = [frame for frame in selected if frame.frame_id != dropped_frame_id]
    dropped = matches[0]
    return retained, {
        "intervention_mode": "selected_event_drop",
        "dropped_event_id": dropped.event_id,
        "dropped_frame_id": dropped.frame_id,
        "dropped_frame_timestep": dropped.timestep,
        "other_retained_memory_ids": [frame.frame_id for frame in retained],
    }


def temporal_order_shuffle(
    selected: Sequence[FrameRef], *, seed: int, task: str, episode_id: int, call_index: int
) -> tuple[list[FrameRef], dict[str, Any]]:
    if len(selected) < 2:
        raise EpisodeProtocolError("temporal_order_shuffle requires at least two visible memory frames")
    derived = derive_intervention_seed(seed, task, episode_id, call_index, "temporal_order_shuffle")
    order = list(selected)
    random.Random(derived).shuffle(order)
    if order == list(selected):
        order = order[1:] + order[:1]
    return order, {
        "intervention_mode": "temporal_order_shuffle",
        "original_order": [frame.frame_id for frame in selected],
        "shuffled_order": [frame.frame_id for frame in order],
        "intervention_seed": seed,
        "derived_seed": derived,
    }


def latest_k(selected: Sequence[FrameRef], k: int) -> tuple[list[FrameRef], dict[str, Any]]:
    if isinstance(k, bool) or not isinstance(k, int) or k not in (1, 2, 4, 8):
        raise ValueError("latest_k requires K in {1, 2, 4, 8}")
    retained = sorted(selected, key=lambda item: item.timestep)[-k:]
    return retained, {
        "intervention_mode": "latest_k",
        "latest_k": k,
        "available_memory_count": len(selected),
        "visible_memory_count": len(retained),
        "visible_memory_ids": [frame.frame_id for frame in retained],
    }


def initial_plus_recent(
    history: Sequence[FrameRef], *, first_execution_frame_id: str
) -> tuple[list[FrameRef], dict[str, Any]]:
    matches = [frame for frame in history if frame.frame_id == first_execution_frame_id]
    if len(matches) != 1:
        raise EpisodeProtocolError(
            f"initial_plus_recent requires one first execution frame, found {len(matches)}"
        )
    return matches, {
        "intervention_mode": "initial_plus_recent",
        "anchor_frame_id": first_execution_frame_id,
        "visible_memory_count": 1,
        "image_count_matched": False,
    }


def array_sha256(array: np.ndarray | Sequence[Any]) -> str:
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(canonical_json(list(value.shape)).encode("ascii"))
    digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _jsonable_array(array: np.ndarray | Sequence[Any]) -> list[Any]:
    return np.asarray(array).tolist()


class ExperienceRecorder:
    """Write exactly one ExperienceRecord per low-level action chunk."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        task: str,
        episode_id: int,
        seed: int,
        method: str,
        condition: str,
        source_commit: str,
        checkpoint_revisions: Mapping[str, Any],
        run_manifest_path: str,
        diagnostic_only: bool,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.action_dir = self.output_dir / "action_chunks"
        self.action_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / "experience_records.jsonl"
        self.identity = {
            "task": task,
            "episode": episode_id,
            "seed": seed,
            "method": method,
            "condition": condition,
        }
        self.provenance = {
            "source_commit": source_commit,
            "checkpoint_revisions": dict(checkpoint_revisions),
            "run_manifest_path": run_manifest_path,
            "diagnostic_only": diagnostic_only,
        }
        self.records: list[dict[str, Any]] = []
        self.active: dict[str, Any] | None = None

    def start_chunk(
        self,
        *,
        high_level_call_index: int,
        simulator_timestep_before: int,
        policy_visible: Mapping[str, Any],
        evaluator_only: Mapping[str, Any],
        high_level_output: Mapping[str, Any],
        predicted_action_chunk: Sequence[Any],
    ) -> None:
        if self.active is not None:
            raise ExperienceValidationError("cannot start a chunk while another chunk is active")
        predicted = np.asarray(predicted_action_chunk)
        self.active = {
            "schema_version": 1,
            **self.identity,
            "high_level_call_index": high_level_call_index,
            "simulator_timestep_before": simulator_timestep_before,
            "policy_visible": dict(policy_visible),
            "evaluator_only": dict(evaluator_only),
            "high_level_output": dict(high_level_output),
            "low_level_output": {
                "predicted_action_chunk": _jsonable_array(predicted),
                "predicted_action_chunk_shape": list(predicted.shape),
                "predicted_action_chunk_hash": array_sha256(predicted),
            },
            "_predicted_array": predicted,
            "_executed": [],
        }

    def append_executed_action(self, action: Sequence[Any]) -> None:
        if self.active is None:
            raise ExperienceValidationError("executed action has no active chunk")
        self.active["_executed"].append(np.asarray(action).copy())

    def finish_chunk(
        self,
        *,
        simulator_timestep_after: int,
        early_chunk_termination_reason: str | None,
        consequence: Mapping[str, Any],
    ) -> dict[str, Any]:
        if self.active is None:
            raise ExperienceValidationError("cannot finish without an active chunk")
        active = self.active
        executed = np.asarray(active.pop("_executed"))
        predicted = active.pop("_predicted_array")
        if len(executed) == 0:
            raise ExperienceValidationError("an ExperienceRecord cannot contain zero executed actions")
        index = len(self.records)
        sidecar = self.action_dir / f"chunk_{index:04d}.npz"
        np.savez(sidecar, predicted=predicted, executed=executed)
        active["execution"] = {
            "actually_executed_actions": _jsonable_array(executed),
            "executed_action_count": len(executed),
            "executed_action_hash": array_sha256(executed),
            "early_chunk_termination_reason": early_chunk_termination_reason,
            "action_sidecar_path": str(sidecar),
            "action_sidecar_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        }
        active["consequence"] = dict(consequence)
        active["consequence"]["simulator_timestep_after"] = simulator_timestep_after
        active["provenance"] = dict(self.provenance)
        validate_experience_record(active)
        append_jsonl(self.path, active)
        self.records.append(active)
        self.active = None
        return active

    def validate_and_write_summary(self) -> dict[str, Any]:
        if self.active is not None:
            raise ExperienceValidationError("unfinished action chunk at validation")
        summary = validate_experience_records(self.records)
        target = self.output_dir / "validation.json"
        target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return summary


_POLICY_VISIBLE_FIELDS = {
    "observation_before_paths",
    "observation_before_ids",
    "available_current_episode_memory_ids",
    "visible_memory_ids",
    "recent_frame_ids",
    "task_instruction",
}
_EVALUATOR_ONLY_FIELDS = {
    "oracle_object_state_before",
    "oracle_task_progress_before",
    "oracle_simple_subgoal_before",
    "oracle_grounded_subgoal_before",
    "annotation_status",
}


def validate_experience_record(record: Mapping[str, Any]) -> None:
    required_top = {
        "schema_version",
        "task",
        "episode",
        "seed",
        "method",
        "condition",
        "high_level_call_index",
        "simulator_timestep_before",
        "policy_visible",
        "evaluator_only",
        "high_level_output",
        "low_level_output",
        "execution",
        "consequence",
        "provenance",
    }
    missing = required_top - set(record)
    if missing:
        raise ExperienceValidationError(f"ExperienceRecord missing fields: {sorted(missing)}")
    policy_visible = record["policy_visible"]
    evaluator_only = record["evaluator_only"]
    if set(policy_visible) != _POLICY_VISIBLE_FIELDS:
        raise ExperienceValidationError(
            f"policy_visible fields must be exact; missing={sorted(_POLICY_VISIBLE_FIELDS - set(policy_visible))}, "
            f"extra={sorted(set(policy_visible) - _POLICY_VISIBLE_FIELDS)}"
        )
    if set(evaluator_only) != _EVALUATOR_ONLY_FIELDS:
        raise ExperienceValidationError("evaluator_only fields do not match the required schema")
    serialized_policy = canonical_json(policy_visible)
    for name in _EVALUATOR_ONLY_FIELDS - {"annotation_status"}:
        if name in serialized_policy:
            raise ExperienceValidationError(f"evaluator-only field leaked into policy_visible: {name}")
    before = record["simulator_timestep_before"]
    after = record["consequence"].get("simulator_timestep_after")
    count = record["execution"].get("executed_action_count")
    if not isinstance(count, int) or count < 1:
        raise ExperienceValidationError("executed_action_count must be positive")
    if after != before + count:
        raise ExperienceValidationError(
            f"after timestep must follow the exact executed prefix: before={before}, count={count}, after={after}"
        )
    if len(record["execution"].get("actually_executed_actions", [])) != count:
        raise ExperienceValidationError("executed action array length does not match executed_action_count")


def validate_experience_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_actions = 0
    expected_before: int | None = None
    errors: list[str] = []
    for index, record in enumerate(records):
        try:
            validate_experience_record(record)
        except ExperienceValidationError as exc:
            errors.append(f"record {index}: {exc}")
            continue
        before = int(record["simulator_timestep_before"])
        after = int(record["consequence"]["simulator_timestep_after"])
        if expected_before is not None and before != expected_before:
            errors.append(f"record {index}: non-contiguous chunk coverage {before} != {expected_before}")
        expected_before = after
        total_actions += int(record["execution"]["executed_action_count"])
    return {
        "schema_version": 1,
        "record_count": len(records),
        "executed_action_count": total_actions,
        "every_executed_action_covered_exactly_once": not errors,
        "predicted_and_executed_distinguishable": all(
            "predicted_action_chunk" in record.get("low_level_output", {})
            and "actually_executed_actions" in record.get("execution", {})
            for record in records
        ),
        "after_observations_temporally_ordered": not errors,
        "errors": errors,
        "acceptance_passed": not errors and bool(records),
    }


def clamp_execution_scope(
    *,
    simulator_state_hash_equal: bool,
    robot_state_equal: bool,
    task_state_equal: bool | None,
    object_state_equal: bool | None,
    rng_state_equal: bool | None,
) -> dict[str, Any]:
    checks = [simulator_state_hash_equal, robot_state_equal]
    checks.extend(value for value in (task_state_equal, object_state_equal, rng_state_equal) if value is not None)
    equivalent = all(checks)
    return {
        "simulator_state_equivalent": equivalent,
        "clamp_scope": "environment_consequence_factorization" if equivalent else "action_policy_factorization_only",
        "post_action_consequence_status": "available" if equivalent else "unavailable",
        "may_execute_clamped_chunk": equivalent,
    }


def consequence_assimilation_satisfied(event: Mapping[str, Any]) -> bool:
    required = (
        "action_actually_executed",
        "informative_consequence_occurred",
        "consequence_policy_observable",
        "later_decision_available",
        "later_decision_ignored_or_contradicted_consequence",
    )
    return all(event.get(key) is True for key in required)


def validate_failure_label(record: Mapping[str, Any]) -> None:
    category = record.get("category")
    if category not in FAILURE_CATEGORIES:
        raise ValueError(f"unknown failure category: {category!r}")
    if category == "write_index":
        required = ("required_event_identified", "event_precedes_decision", "event_absent_from_selected_bank")
        if not all(record.get(name) is True for name in required):
            raise ValueError("Write / Index requires identified, earlier evidence absent from the selected bank")
    if category == "consequence_assimilation" and not consequence_assimilation_satisfied(record):
        raise ValueError("Consequence Assimilation operational criteria are not all satisfied")


def select_adaptive_tasks(
    profiles: Sequence[Mapping[str, Any]], *, threshold: float, limit: int = 3
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 3:
        raise ValueError("adaptive repeat limit must be between one and three")
    weights = {
        "oracle_feasible": 2.0,
        "full_recent_divergence": 1.5,
        "full_control_divergence": 1.5,
        "factorization_clear": 1.0,
        "consequence_assimilation_evidence": 1.5,
        "architecture_contrast": 1.0,
        "infrastructure_clean": 2.0,
        "events_clear": 1.5,
    }
    scored: list[dict[str, Any]] = []
    for profile in profiles:
        score = sum(weight for key, weight in weights.items() if profile.get(key) is True)
        row = dict(profile)
        row["information_score"] = score
        row["information_threshold"] = threshold
        if score >= threshold and profile.get("infrastructure_clean") is True:
            scored.append(row)
    return sorted(scored, key=lambda row: (-row["information_score"], str(row.get("task"))))[:limit]


def implementation_target_decision(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce the A--E evidence threshold and mandatory F fallback."""
    proposed = str(evidence.get("proposed_target", "F"))
    if proposed not in tuple("ABCDEF"):
        raise ValueError("proposed_target must be one of A-F")
    base_checks = {
        "recurrence": bool(evidence.get("recurrence")),
        "executor_control": bool(evidence.get("executor_control")),
        "causal_support": bool(evidence.get("causal_support")),
        "simpler_baselines_ruled_out": bool(evidence.get("simpler_baselines_ruled_out")),
        "information_mechanism_consistency": bool(evidence.get("information_mechanism_consistency")),
        "protocol_integrity": bool(evidence.get("protocol_integrity")),
    }
    extra: dict[str, bool] = {}
    if proposed == "D":
        extra = {
            "e3_or_e4_supported": bool(evidence.get("e3_or_e4_supported")),
            "fixed_budget_buffer_insufficient": bool(evidence.get("fixed_budget_buffer_insufficient")),
            "structured_belief_insufficient": bool(evidence.get("structured_belief_insufficient")),
            "compressed_or_fast_state_needed": bool(evidence.get("compressed_or_fast_state_needed")),
            "repeats_beyond_one_trajectory": bool(evidence.get("repeats_beyond_one_trajectory")),
        }
    if proposed == "E":
        extra = {
            "cross_task_high_level_sparse_useful": bool(evidence.get("cross_task_high_level_sparse_useful")),
            "cross_task_low_level_dense_useful": bool(evidence.get("cross_task_low_level_dense_useful")),
            "executor_difference_ruled_out": bool(evidence.get("executor_difference_ruled_out")),
            "channels_complementary": bool(evidence.get("channels_complementary")),
        }
    passed = proposed != "F" and all(base_checks.values()) and all(extra.values())
    selected = proposed if passed else "F"
    return {
        "selected_target": selected,
        "proposed_target": proposed,
        "base_thresholds": base_checks,
        "additional_thresholds": extra,
        "mandatory_f_fallback_applied": selected == "F" and proposed != "F",
        "threshold_passed": passed,
    }


def point_distance(left: Sequence[float] | None, right: Sequence[float] | None) -> float | None:
    if left is None or right is None or len(left) != len(right):
        return None
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(left, right)))
