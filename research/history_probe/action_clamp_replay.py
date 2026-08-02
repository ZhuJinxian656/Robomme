#!/usr/bin/env python3
"""Fixed-observation low-level action factorization for RoboMME Gate A.

This diagnostic never steps a simulator.  It restores the exact observation
and robot-state inputs retained in a released_full ExperienceRecord, varies
only the grounded high-level string, and compares predicted action chunks.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.robomme.in_episode_protocol import array_sha256, clamp_execution_scope, stable_sha256


POINT_PATTERN = re.compile(r"<\s*(\d+)\s*,\s*(\d+)\s*>")
LATEST_LABELS = ("latest_k_1", "latest_k_2", "latest_k_4", "latest_k_8")
STRONG_CONTROL_PRIORITY = (
    "matched_age_random",
    "matched_duplicate_recent",
    "matched_random",
)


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


def canonical_stage(subgoal: str | None) -> str | None:
    if subgoal is None:
        return None
    return " ".join(POINT_PATTERN.sub("<point>", subgoal).lower().split())


def points(subgoal: str | None) -> list[tuple[int, int]]:
    return [] if not subgoal else [(int(x), int(y)) for x, y in POINT_PATTERN.findall(subgoal)]


def semantic_text(subgoal: str | None) -> str | None:
    if subgoal is None:
        return None
    return " ".join(POINT_PATTERN.sub("", subgoal).split())


def compose_semantic_and_grounding(
    semantic_source: str | None, grounding_source: str | None
) -> str | None:
    """Combine one output's semantic skeleton with the other's ordered points.

    Grounding placeholders must remain at their original positions in the
    semantic source. Appending points changes token order for outputs with
    trailing text, so it is not a semantics-only clamp.
    """
    if semantic_source is None:
        return None
    semantic_points = points(semantic_source)
    grounding_points = points(grounding_source)
    if not semantic_points or len(semantic_points) != len(grounding_points):
        return None
    replacements = iter(grounding_points)
    return POINT_PATTERN.sub(
        lambda _match: "<{}, {}>".format(*next(replacements)), semantic_source
    )


def point_distance(left: str | None, right: str | None) -> float | None:
    left_points, right_points = points(left), points(right)
    if not left_points or len(left_points) != len(right_points):
        return None
    distances = [
        math.hypot(float(a[0] - b[0]), float(a[1] - b[1]))
        for a, b in zip(left_points, right_points)
    ]
    return float(sum(distances) / len(distances))


def action_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    if candidate.shape != reference.shape:
        return {
            "action_chunk_shape_equal": False,
            "action_chunk_l2_difference": None,
            "action_chunk_cosine_similarity": None,
            "action_chunk_exactly_equal": False,
        }
    a = np.asarray(candidate, dtype=np.float64).reshape(-1)
    b = np.asarray(reference, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denominator) if denominator else (1.0 if np.array_equal(a, b) else None)
    return {
        "action_chunk_shape_equal": True,
        "action_chunk_l2_difference": float(np.linalg.norm(a - b)),
        "action_chunk_cosine_similarity": cosine,
        "action_chunk_exactly_equal": bool(np.array_equal(candidate, reference)),
    }


def choose_latest_k(by_call: dict[int, dict[str, dict[str, Any]]]) -> tuple[str, dict[str, Any]]:
    """Choose the smallest K achieving the best semantic agreement with full."""
    scores: list[dict[str, Any]] = []
    for label in LATEST_LABELS:
        comparisons = []
        for conditions in by_call.values():
            full = conditions.get("released_full")
            candidate = conditions.get(label)
            if not full or not candidate or candidate.get("parse_status") != "success":
                continue
            comparisons.append(
                canonical_stage(full.get("parsed_subgoal"))
                == canonical_stage(candidate.get("parsed_subgoal"))
            )
        scores.append(
            {
                "condition": label,
                "comparison_count": len(comparisons),
                "semantic_stage_agreement_rate": (
                    sum(comparisons) / len(comparisons) if comparisons else None
                ),
            }
        )
    usable = [row for row in scores if row["semantic_stage_agreement_rate"] is not None]
    if not usable:
        raise ValueError("no successful latest-K replay records are available")
    best_rate = max(float(row["semantic_stage_agreement_rate"]) for row in usable)
    chosen = next(
        row for row in usable if float(row["semantic_stage_agreement_rate"]) == best_rate
    )
    return str(chosen["condition"]), {
        "rule": "smallest_K_with_best_full_semantic_stage_agreement",
        "chosen_condition": chosen["condition"],
        "best_semantic_stage_agreement_rate": best_rate,
        "candidates": scores,
    }


def choose_strong_control(by_call: dict[int, dict[str, dict[str, Any]]]) -> str:
    for label in STRONG_CONTROL_PRIORITY:
        if any(
            conditions.get(label, {}).get("parse_status") == "success"
            for conditions in by_call.values()
        ):
            return label
    raise ValueError("no successful same-episode matched control is available")


def select_calls(
    by_call: dict[int, dict[str, dict[str, Any]]],
    conditions: Iterable[str],
    maximum: int,
) -> list[int]:
    """Select first output divergences plus the final released decision."""
    selected: list[int] = []
    ordered_calls = sorted(by_call)
    for label in conditions:
        for call in ordered_calls:
            full = by_call[call].get("released_full")
            candidate = by_call[call].get(label)
            if not full or not candidate or candidate.get("parse_status") != "success":
                continue
            if (
                candidate.get("parsed_subgoal") != full.get("parsed_subgoal")
                or candidate.get("raw_response") != full.get("raw_response")
            ):
                selected.append(call)
                break
    semantic_divergence = next(
        (
            call
            for call in ordered_calls
            if by_call[call].get("released_full")
            and by_call[call].get("recent_only", {}).get("parse_status") == "success"
            and canonical_stage(by_call[call]["released_full"].get("parsed_subgoal"))
            != canonical_stage(by_call[call]["recent_only"].get("parsed_subgoal"))
        ),
        None,
    )
    selected.extend(call for call in (semantic_divergence, ordered_calls[-1] if ordered_calls else None) if call is not None)
    unique = list(dict.fromkeys(selected))
    if not unique and ordered_calls:
        unique = [ordered_calls[0]]
    return sorted(unique[:maximum])


def _wait_flag(response: dict[str, Any], flag: str, operation: str) -> None:
    if response.get(flag) is not True:
        raise RuntimeError(f"low-level server did not complete {operation}: {response}")


def infer_fixed_input(
    client: Any,
    observation: dict[str, np.ndarray],
    *,
    prompt: str,
    subgoal: str,
    exec_horizon: int,
) -> tuple[np.ndarray, float]:
    _wait_flag(client.reset(), "reset_finished", "reset")
    images = np.asarray(observation["images"]).astype(np.uint8)
    states = np.asarray(observation["robot_states"]).astype(np.float32)
    exec_start_idx = int(np.asarray(observation.get("exec_start_idx", 0)).reshape(()))
    buffer = {
        "images": images[:, None],
        "state": states,
        "add_buffer": True,
        "exec_start_idx": exec_start_idx,
    }
    _wait_flag(client.add_buffer(buffer), "add_buffer_finished", "add_buffer")
    element = {
        "observation/image": np.asarray(observation["current_image"]),
        "observation/wrist_image": np.asarray(observation["current_wrist_image"]),
        "observation/state": np.asarray(observation["current_robot_state"]),
        "prompt": prompt,
        "simple_subgoal": subgoal,
        "grounded_subgoal": subgoal,
    }
    started = time.perf_counter_ns()
    action_chunk = np.asarray(client.infer(element)["actions"])[:exec_horizon]
    return action_chunk, (time.perf_counter_ns() - started) / 1_000_000_000


def observation_hashes(observation: dict[str, np.ndarray], prompt: str) -> dict[str, Any]:
    hashes = {
        name: array_sha256(np.asarray(observation[name]))
        for name in (
            "images",
            "wrist_images",
            "robot_states",
            "current_image",
            "current_wrist_image",
            "current_robot_state",
        )
    }
    hashes["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    hashes["fixed_policy_input_sha256"] = stable_sha256(hashes)
    return hashes


def save_action_sidecar(output_dir: Path, call: int, action: np.ndarray) -> dict[str, Any]:
    digest = array_sha256(action)
    target = output_dir / "action_chunks" / f"call_{call:04d}_{digest[:16]}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        np.savez(target, predicted=action)
    return {
        "predicted_action_chunk_shape": list(action.shape),
        "predicted_action_chunk_hash": digest,
        "predicted_action_chunk_sidecar": str(target),
        "predicted_action_chunk_sidecar_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experience-records", type=Path, required=True)
    parser.add_argument("--replay-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18141)
    parser.add_argument("--exec-horizon", type=int, default=16)
    parser.add_argument("--maximum-calls", type=int, default=8)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    existing_outputs = [
        args.output_dir / "clamp_results.jsonl",
        args.output_dir / "clamp_summary.json",
        args.output_dir / "clamp_summary.md",
    ]
    if any(path.exists() for path in existing_outputs):
        raise FileExistsError(f"refusing to overwrite existing clamp outputs in {args.output_dir}")
    experiences = read_jsonl(args.experience_records.resolve())
    replay_rows = read_jsonl(args.replay_predictions.resolve())
    if not experiences or not replay_rows:
        raise ValueError("ExperienceRecords and replay predictions must both be non-empty")
    if any(row.get("task") != "ButtonUnmask" or int(row.get("episode", -1)) != 0 for row in experiences):
        raise ValueError("clamp input must be ButtonUnmask episode 0 ExperienceRecords")
    if any(row.get("diagnostic_only") is not True or int(row.get("source_episode", -1)) != 0 for row in replay_rows):
        raise ValueError("all replay rows must be diagnostic_only and sourced from episode 0")

    experience_by_call = {int(row["high_level_call_index"]): row for row in experiences}
    if len(experience_by_call) != len(experiences):
        raise ValueError("expected exactly one released_full ExperienceRecord per high-level call")
    by_call: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in replay_rows:
        by_call[int(row["high_level_call_index"])][str(row["condition"])] = row
    latest_label, latest_selection = choose_latest_k(by_call)
    strong_control = choose_strong_control(by_call)
    required_conditions = (
        "recent_only",
        strong_control,
        "selected_event_drop",
        latest_label,
        "initial_plus_recent",
    )
    calls = select_calls(by_call, required_conditions, args.maximum_calls)
    missing_experiences = [call for call in calls if call not in experience_by_call]
    if missing_experiences:
        raise ValueError(f"selected calls have no ExperienceRecord: {missing_experiences}")

    from openpi_client import websocket_client_policy

    client = websocket_client_policy.MMEVLAWebsocketClientPolicy(args.host, args.port)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scope = clamp_execution_scope(
        simulator_state_hash_equal=False,
        robot_state_equal=True,
        task_state_equal=None,
        object_state_equal=None,
        rng_state_equal=None,
    )
    records: list[dict[str, Any]] = []
    for call in calls:
        experience = experience_by_call[call]
        observation_path = Path(experience["policy_visible"]["observation_before_paths"][0])
        with np.load(observation_path, allow_pickle=False) as loaded:
            observation = {name: loaded[name] for name in loaded.files}
        if "current_wrist_image" not in observation:
            wrist_history = np.asarray(observation["wrist_images"])
            if len(wrist_history) == 0:
                raise ValueError(f"call {call}: no current wrist image in fixed input")
            observation["current_wrist_image"] = wrist_history[-1]
        prompt = str(experience["policy_visible"]["task_instruction"])
        input_hashes = observation_hashes(observation, prompt)
        full = by_call[call].get("released_full")
        if not full or full.get("parse_status") != "success" or not full.get("parsed_subgoal"):
            raise ValueError(f"call {call}: released_full replay output is unavailable")
        full_subgoal = str(full["parsed_subgoal"])
        inference_cache: dict[str, tuple[np.ndarray, float, dict[str, Any]]] = {}

        def predict(subgoal: str) -> tuple[np.ndarray, float, dict[str, Any]]:
            if subgoal not in inference_cache:
                action, latency = infer_fixed_input(
                    client,
                    observation,
                    prompt=prompt,
                    subgoal=subgoal,
                    exec_horizon=args.exec_horizon,
                )
                inference_cache[subgoal] = (
                    action,
                    latency,
                    save_action_sidecar(args.output_dir, call, action),
                )
            return inference_cache[subgoal]

        full_action, full_latency, full_sidecar = predict(full_subgoal)
        original_hash = experience["low_level_output"]["predicted_action_chunk_hash"]
        records.append(
            {
                "schema_version": 1,
                "task": "ButtonUnmask",
                "episode": 0,
                "high_level_call_index": call,
                "simulator_timestep_before": experience["simulator_timestep_before"],
                "source_condition": "released_full",
                "clamp": "released_full_reference",
                "high_level_output": full_subgoal,
                "fixed_policy_input": input_hashes,
                **full_sidecar,
                "inference_latency_sec": full_latency,
                "recomputed_full_matches_closed_loop_action_hash": full_sidecar["predicted_action_chunk_hash"] == original_hash,
                "canonical_semantic_stage_equality_with_full": True,
                "grounding_object_identity_equality_with_full": None,
                "grounding_object_identity_status": "unavailable",
                "point_distance_difference": 0.0,
                **action_metrics(full_action, full_action),
                "executed_action_equality": None,
                "post_action_visible_state_delta": None,
                "task_progress_delta": None,
                "whether_clamp_restores_released_full_behavior": True,
                "simulator_state_equivalence_hash": None,
                "robot_state_equality": True,
                "task_state_equality": None,
                "relevant_object_state_equality": None,
                "rng_state_equality": None,
                **scope,
                "source_commit": args.source_commit,
                "run_manifest_path": str(args.run_manifest.resolve()),
                "diagnostic_only": True,
                "training_performed": False,
                "benchmark_reproduced": False,
            }
        )
        for condition in required_conditions:
            alternative = by_call[call].get(condition)
            if not alternative or alternative.get("parse_status") != "success" or not alternative.get("parsed_subgoal"):
                records.append(
                    {
                        "schema_version": 1,
                        "task": "ButtonUnmask",
                        "episode": 0,
                        "high_level_call_index": call,
                        "source_condition": condition,
                        "clamp": "not_applicable",
                        "not_applicable_reason": (
                            alternative.get("not_applicable_reason") if alternative else "missing_replay_record"
                        ),
                        "post_action_consequence_status": "unavailable",
                        "clamp_scope": "action_policy_factorization_only",
                        "diagnostic_only": True,
                        "training_performed": False,
                        "benchmark_reproduced": False,
                    }
                )
                continue
            alternative_subgoal = str(alternative["parsed_subgoal"])
            variants = {
                "unclamped_alternative": alternative_subgoal,
                "semantic_clamp_to_full": compose_semantic_and_grounding(full_subgoal, alternative_subgoal),
                "grounding_clamp_to_full": compose_semantic_and_grounding(alternative_subgoal, full_subgoal),
                "full_high_level_output_clamp": full_subgoal,
            }
            for clamp_name, subgoal in variants.items():
                if subgoal is None:
                    records.append(
                        {
                            "schema_version": 1,
                            "task": "ButtonUnmask",
                            "episode": 0,
                            "high_level_call_index": call,
                            "source_condition": condition,
                            "clamp": clamp_name,
                            "not_applicable_reason": "semantic_or_grounding_parse_unavailable",
                            "post_action_consequence_status": "unavailable",
                            "clamp_scope": "action_policy_factorization_only",
                            "diagnostic_only": True,
                            "training_performed": False,
                            "benchmark_reproduced": False,
                        }
                    )
                    continue
                action, latency, sidecar = predict(subgoal)
                metrics = action_metrics(action, full_action)
                records.append(
                    {
                        "schema_version": 1,
                        "task": "ButtonUnmask",
                        "episode": 0,
                        "high_level_call_index": call,
                        "simulator_timestep_before": experience["simulator_timestep_before"],
                        "source_condition": condition,
                        "clamp": clamp_name,
                        "alternative_high_level_output": alternative_subgoal,
                        "released_full_high_level_output": full_subgoal,
                        "clamped_high_level_output": subgoal,
                        "fixed_policy_input": input_hashes,
                        **sidecar,
                        "inference_latency_sec": latency,
                        "canonical_semantic_stage_equality_with_full": canonical_stage(subgoal) == canonical_stage(full_subgoal),
                        "grounding_object_identity_equality_with_full": None,
                        "grounding_object_identity_status": "unavailable",
                        "point_distance_difference": point_distance(subgoal, full_subgoal),
                        **metrics,
                        "executed_action_equality": None,
                        "post_action_visible_state_delta": None,
                        "task_progress_delta": None,
                        "whether_clamp_restores_released_full_behavior": metrics["action_chunk_exactly_equal"],
                        "simulator_state_equivalence_hash": None,
                        "robot_state_equality": True,
                        "task_state_equality": None,
                        "relevant_object_state_equality": None,
                        "rng_state_equality": None,
                        **scope,
                        "source_commit": args.source_commit,
                        "run_manifest_path": str(args.run_manifest.resolve()),
                        "diagnostic_only": True,
                        "training_performed": False,
                        "benchmark_reproduced": False,
                    }
                )

    output_path = args.output_dir / "clamp_results.jsonl"
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")
    usable = [row for row in records if row.get("predicted_action_chunk_hash")]
    summary = {
        "schema_version": 1,
        "scope": "fixed-observation low-level action-policy factorization only",
        "selected_calls": calls,
        "required_conditions": list(required_conditions),
        "strongest_same_episode_control": strong_control,
        "latest_k_selection": latest_selection,
        "result_count": len(records),
        "usable_result_count": len(usable),
        "all_fixed_inputs_equal_within_call": all(
            len({row["fixed_policy_input"]["fixed_policy_input_sha256"] for row in usable if row["high_level_call_index"] == call}) == 1
            for call in calls
        ),
        "simulator_state_equivalence_verified": False,
        "clamp_scope": "action_policy_factorization_only",
        "post_action_consequence_status": "unavailable",
        "clamped_chunks_executed": False,
        "training_performed": False,
        "benchmark_reproduced": False,
    }
    write_json(args.output_dir / "clamp_summary.json", summary)
    lines = [
        "# ButtonUnmask fixed-input action clamps",
        "",
        "> These are post-hoc action-policy factorization diagnostics, not deployable policies.",
        "",
        f"Selected calls: `{calls}`. Strong control: `{strong_control}`. Latest-K: `{latest_label}`.",
        "",
        "The exact retained observation history, current front/wrist image, robot state, and task prompt were held fixed within each call. The low-level server was reset before every unique high-level input.",
        "",
        "Exact simulator-state snapshot/restore and complete-prefix deterministic replay were not available. Therefore no clamped action was executed, `clamp_scope=action_policy_factorization_only`, and `post_action_consequence_status=unavailable`.",
        "",
        f"Result rows: {len(records)}; action rows: {len(usable)}.",
        "",
        "training_performed=false; benchmark_reproduced=false.",
    ]
    (args.output_dir / "clamp_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"clamp_results": len(records), "selected_calls": calls, "latest_k": latest_label}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
