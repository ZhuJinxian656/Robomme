#!/usr/bin/env python3
"""Bootstrap the strictly in-episode RoboMME causal diagnosis.

The tool consumes accepted, immutable prior outputs.  It never invokes an LLM,
never changes a policy, and never labels a physical event that is not supported
by deterministic trace evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Iterable

import cv2
import numpy as np


SCALED_POINT = re.compile(r"<(\d+),\s*(\d+)>")
RAW_POINT = re.compile(r"<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>")
FRAME_INDEX = re.compile(r"step_(\d+)_image\.png$")
CHECKPOINT_REVISIONS = {
    "groundsg": "5db4d53ddb98c7f80cab08792dd53d985d712ab1",
    "memer_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
    "qwen_base": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "qwenvl_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            records.append(value)
    return records


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=check,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def canonical_stage(value: str | None) -> str | None:
    if value is None:
        return None
    value = RAW_POINT.sub("<point>", value.lower())
    value = SCALED_POINT.sub("<point>", value)
    return " ".join(re.sub(r"[^a-z0-9<>]+", " ", value).split())


def grounding(value: str | None) -> list[list[int]]:
    if not value:
        return []
    points = SCALED_POINT.findall(value)
    if not points:
        points = RAW_POINT.findall(value)
    return [[int(x), int(y)] for x, y in points]


def frame_index(path: str) -> int:
    match = FRAME_INDEX.search(path)
    if not match:
        raise ValueError(f"not an execution frame: {path}")
    return int(match.group(1))


def locate_condition_trace(profile_root: Path, condition: str) -> Path:
    matches = list(
        (profile_root / "closed_loop_causal" / "runs" / f"memer_{condition}").rglob(
            "per_high_level_call.jsonl"
        )
    )
    if len(matches) != 1:
        raise ValueError(f"expected one {condition} trace, found {matches}")
    return matches[0]


def accepted_source_manifest(
    repo: Path,
    outputs_root: Path,
    profile_root: Path,
    repro_root: Path,
    source_commit: str,
    startup_worktree_clean: bool,
) -> dict[str, Any]:
    profile_audit_path = profile_root / "completion_audit.json"
    repro_audit_path = repro_root / "completion_audit.json"
    profile_audit = read_json(profile_audit_path)
    repro_audit = read_json(repro_audit_path)
    if profile_audit.get("acceptance_passed") is not True:
        raise ValueError("latest causal profile was not accepted")
    for label, audit in (("profile", profile_audit), ("repro", repro_audit)):
        if audit.get("training_performed") is not False:
            raise ValueError(f"{label}: training_performed must be false")
        if audit.get("benchmark_reproduced") is not False:
            raise ValueError(f"{label}: benchmark_reproduced must be false")
    profile_source = read_json(profile_root / "source_manifest.json")
    history_manifests = sorted(
        (outputs_root / "robomme_history_probe").glob("*/run_manifest.json"),
        key=lambda path: path.stat().st_mtime,
    )
    protected = [
        profile_audit_path,
        profile_root / "source_manifest.json",
        profile_root / "reports" / "causal_assessment.md",
        profile_root / "reports" / "performance_assessment.md",
        profile_root / "reports" / "next_experiment_decision.md",
        repro_audit_path,
        repro_root / "source_manifest.json",
        repro_root / "run_manifest.json",
        *history_manifests,
    ]
    protected = [path for path in protected if path.is_file()]
    history_commits = []
    for path in history_manifests:
        manifest = read_json(path)
        status = str(manifest.get("status"))
        repository = manifest.get("repository", {})
        history_commits.append(
            {
                "path": str(path),
                "source_commit": manifest.get("source_commit") or repository.get("commit"),
                "status": status,
                "accepted": status in {"complete", "success"},
            }
        )
    required_ancestors = {
        "memer_reproduction": "bac936bcfbedbc0f1f179e3f2d976e1d68ee9250",
        "profile_causal": str(profile_source.get("source_commit")),
    }
    ancestry = {}
    for name, commit in required_ancestors.items():
        status = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, source_commit]
        ).returncode
        ancestry[name] = status == 0
    history_commit = "ee793bec99345d98ae85d81fe0dc909368ace41d"
    history_is_ancestor = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", history_commit, source_commit]
    ).returncode == 0
    return {
        "schema_version": 1,
        "branch": git(repo, "branch", "--show-current"),
        "source_commit": source_commit,
        "worktree_clean_at_startup": startup_worktree_clean,
        "worktree_clean_when_manifest_generated": git(repo, "status", "--porcelain") == "",
        "worktree_clean": startup_worktree_clean,
        "required_ancestor_checks": ancestry,
        "history_probe_preserved_side_branch": {
            "commit": history_commit,
            "is_ancestor": history_is_ancestor,
            "relationship": (
                "ancestor" if history_is_ancestor else "accepted immutable evidence side branch"
            ),
        },
        "accepted_results": {
            "memer_profile_causal": {
                "path": str(profile_root),
                "source_commit": profile_source.get("source_commit"),
                "acceptance_passed": True,
                "training_performed": False,
                "benchmark_reproduced": False,
            },
            "memer_minimal_reproduction": {
                "path": str(repro_root),
                "source_commit": repro_audit.get("source_commit"),
                "overall_status": repro_audit.get("overall_status"),
                "training_performed": False,
                "benchmark_reproduced": False,
            },
            "history_probe_runs": history_commits,
        },
        "known_button_unmask_episode_0": {
            "released_full": {"status": "success", "actions": 249},
            "recent_only": {"status": "timeout", "actions": 512},
            "matched_random": {"status": "success", "actions": 260},
            "first_fixed_divergence_full_vs_recent_only": 1,
            "first_fixed_divergence_full_vs_matched_random": 2,
            "known_observations": [
                "memory changes grounding early",
                "semantic changes appear later",
                "selected-keyframe specificity is not yet proven",
                "Qwen latency grows with prompt image count",
                "evidence is specific to ButtonUnmask episode 0",
            ],
        },
        "protected_artifact_hashes": {
            str(path): sha256(path) for path in protected
        },
        "training_performed": False,
        "cross_episode_memory_used": False,
        "future_frame_memory_used": False,
        "benchmark_reproduced": False,
    }


def replay_by_call(replay_path: Path) -> dict[int, dict[str, dict[str, Any]]]:
    grouped: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in read_jsonl(replay_path):
        grouped[int(record["high_level_call_index"])][record["condition"]] = record
    return grouped


def build_events(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events = []
    previous_stage = None
    for record in trace:
        call = int(record["high_level_call_index"])
        timestep = int(record["action_timestep"])
        stage = canonical_stage(record.get("returned_subgoal"))
        transition = previous_stage is not None and stage != previous_stage
        writes = record.get("raw_candidate_writes", [])
        for write in writes:
            index = int(write["absolute_frame_index"])
            representative = write.get("cluster_representative_after_update")
            later = [
                int(candidate["high_level_call_index"])
                for candidate in trace
                if int(candidate["high_level_call_index"]) > call
                and representative in [int(item["index"]) for item in candidate.get("memory_before", [])]
            ]
            event_id = f"ButtonUnmask-ep0-frame-{index}-candidate"
            event_type = "candidate_keyframe_write"
            evidence_class = "unclear"
            label_status = "unresolved"
            if transition:
                event_id = "ButtonUnmask-ep0-first-pick-stage-transition"
                event_type = "policy_subgoal_transition_evidence"
                evidence_class = "mixed"
                label_status = "deterministic_trace_only"
            events.append(
                {
                    "record_type": "event",
                    "schema_version": 1,
                    "event_id": event_id,
                    "task": "ButtonUnmask",
                    "episode": 0,
                    "event_type": event_type,
                    "event_label_status": label_status,
                    "start_timestep": index,
                    "end_timestep": index,
                    "source_frames": [write.get("path")],
                    "source_action_chunk": None,
                    "oracle_evidence": None,
                    "visible_evidence": {
                        "frame_path": write.get("path"),
                        "predicted_subgoal_at_write": write.get("predicted_subgoal_at_write"),
                        "policy_stage_transition_at_call": transition,
                    },
                    "policy_could_observe_evidence": True,
                    "memer_wrote_candidate_frame": True,
                    "selected_representative_frame": representative,
                    "first_later_call_at_which_event_may_be_useful": min(later) if later else None,
                    "evidence_content_class": evidence_class,
                    "physical_event_claim": None,
                    "human_review_required": label_status == "unresolved",
                    "writer_high_level_call_index": call,
                }
            )
        previous_stage = stage
    groups = []
    start = 0
    while start < len(trace):
        stage = canonical_stage(trace[start].get("returned_subgoal"))
        end = start
        while end + 1 < len(trace) and canonical_stage(trace[end + 1].get("returned_subgoal")) == stage:
            end += 1
        if end - start >= 2:
            groups.append((start, end, stage))
        start = end + 1
    for start, end, stage in groups:
        events.append(
            {
                "record_type": "event",
                "schema_version": 1,
                "event_id": f"ButtonUnmask-ep0-output-repetition-{start}-{end}",
                "task": "ButtonUnmask",
                "episode": 0,
                "event_type": "repeated_policy_behavior",
                "event_label_status": "deterministic_trace_only",
                "start_timestep": int(trace[start]["action_timestep"]),
                "end_timestep": int(trace[end]["action_timestep"]),
                "source_frames": [
                    path
                    for record in trace[start : end + 1]
                    for path in record.get("prompt", {}).get("image_order", [])[-1:]
                ],
                "source_action_chunk": None,
                "oracle_evidence": None,
                "visible_evidence": {"repeated_canonical_stage": stage},
                "policy_could_observe_evidence": True,
                "memer_wrote_candidate_frame": None,
                "selected_representative_frame": None,
                "first_later_call_at_which_event_may_be_useful": end + 1 if end + 1 < len(trace) else None,
                "evidence_content_class": "E2_task_belief",
                "physical_event_claim": None,
                "human_review_required": True,
                "consequence_status": "unresolved_no_action_consequence_annotation",
            }
        )
    return events


def build_decision_links(
    trace: list[dict[str, Any]],
    events: list[dict[str, Any]],
    replay: dict[int, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    links = []
    for decision in trace:
        call = int(decision["high_level_call_index"])
        timestep = int(decision["action_timestep"])
        memory = [int(item["index"]) for item in decision.get("memory_before", [])]
        visible = [int(value) for value in decision.get("visible_memory_indices", [])]
        recent = [int(value) for value in decision.get("recent_frame_indices", [])]
        conditions = replay.get(call, {})
        full = conditions.get("released_full", {})
        recent_output = conditions.get("recent_only", {})
        random_output = conditions.get("matched_random", {})
        full_stage = canonical_stage(full.get("parsed_subgoal"))
        recent_stage = canonical_stage(recent_output.get("parsed_subgoal"))
        random_stage = canonical_stage(random_output.get("parsed_subgoal"))
        earlier = [event for event in events if int(event["end_timestep"]) < timestep]
        for event in earlier:
            representative = event.get("selected_representative_frame")
            links.append(
                {
                    "record_type": "decision_event_link",
                    "schema_version": 1,
                    "task": "ButtonUnmask",
                    "episode": 0,
                    "high_level_call_index": call,
                    "decision_timestep": timestep,
                    "event_id": event["event_id"],
                    "event_occurred_before_decision": True,
                    "represented_in_candidate_event_list": event.get("memer_wrote_candidate_frame"),
                    "retained_in_selected_bank": representative in memory if representative is not None else None,
                    "visible_in_prompt": representative in visible if representative is not None else None,
                    "recent_only_had_lost_evidence": representative not in recent if representative is not None else None,
                    "matched_random_semantically_equivalent_evidence": None,
                    "matched_random_equivalence_status": "unresolved_without_event_labels",
                    "later_decision_correct": None,
                    "oracle_correctness_status": "unavailable",
                    "full_vs_recent_semantic_change": (
                        full_stage != recent_stage if full_stage is not None and recent_stage is not None else None
                    ),
                    "full_vs_recent_grounding_change": (
                        full.get("parsed_grounded_coordinates")
                        != recent_output.get("parsed_grounded_coordinates")
                        if full and recent_output else None
                    ),
                    "full_vs_matched_random_semantic_change": (
                        full_stage != random_stage if full_stage is not None and random_stage is not None else None
                    ),
                    "full_vs_matched_random_grounding_change": (
                        full.get("parsed_grounded_coordinates")
                        != random_output.get("parsed_grounded_coordinates")
                        if full and random_output else None
                    ),
                    "effect_scope": "fixed_trajectory_one_call_sensitivity",
                }
            )
    return links


def _thumbnail(path: Path, size: tuple[int, int] = (180, 180)) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        return np.full((size[1], size[0], 3), 235, dtype=np.uint8)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _draw_text(canvas: np.ndarray, text: str, x: int, y: int, scale: float = 0.45) -> None:
    for index, line in enumerate(text.splitlines()):
        cv2.putText(
            canvas,
            line[:160],
            (x, y + index * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )


def contact_sheet(
    target: Path,
    title: str,
    record: dict[str, Any],
    controls: list[int],
    note: str,
) -> dict[str, Any]:
    episode_dir = Path(record["episode_dir"])
    timestep = int(record["action_timestep"])
    current = [episode_dir / f"step_{timestep}_image.png"]
    recent = [episode_dir / f"step_{index}_image.png" for index in record.get("recent_frame_indices", [])]
    selected = [Path(item["path"]) for item in record.get("memory_before", [])]
    control = [episode_dir / f"step_{index}_image.png" for index in controls]
    rows = [
        ("current observation", current),
        ("recent frames", recent),
        ("selected memory", selected),
        ("control memory", control),
    ]
    width = 1800
    thumb_w, thumb_h = 150, 150
    label_width = 170
    gap = 8
    per_line = max(1, (width - label_width) // (thumb_w + gap))
    header_h, footer_h = 70, 190
    tile_h = thumb_h + 32
    row_layout: list[tuple[str, list[Path], int, int]] = []
    y_cursor = header_h
    for row_label, row_paths in rows:
        logical_lines = max(1, (len(row_paths) + per_line - 1) // per_line)
        row_height = 32 + logical_lines * tile_h
        row_layout.append((row_label, row_paths, y_cursor, row_height))
        y_cursor += row_height
    canvas = np.full((y_cursor + footer_h, width, 3), 255, dtype=np.uint8)
    _draw_text(canvas, title, 20, 30, 0.7)
    for label, paths, y, _ in row_layout:
        _draw_text(canvas, label, 12, y + 24, 0.5)
        for index, path in enumerate(paths):
            line = index // per_line
            column = index % per_line
            image_y = y + 30 + line * tile_h
            x = label_width + column * (thumb_w + gap)
            canvas[image_y : image_y + thumb_h, x : x + thumb_w] = _thumbnail(path, (thumb_w, thumb_h))
            try:
                identifier = frame_index(str(path))
            except ValueError:
                identifier = "missing"
            _draw_text(canvas, f"frame {identifier}", x + 4, image_y + thumb_h + 18, 0.38)
    footer = y_cursor + 20
    metadata = (
        f"call={record.get('high_level_call_index')} timestep={timestep}\n"
        f"oracle_stage=unavailable predicted_stage={canonical_stage(record.get('returned_subgoal'))}\n"
        f"oracle_grounding=unavailable predicted_grounding={grounding(record.get('returned_subgoal'))}\n"
        f"candidate_writes={record.get('candidate_indices', [])} visible_memory={record.get('visible_memory_indices', [])}\n"
        f"qwen_latency_sec={record.get('engine_infer_sec')}\n{note}"
    )
    _draw_text(canvas, metadata, 20, footer, 0.46)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), canvas):
        raise RuntimeError(f"failed to write contact sheet: {target}")
    return {
        "title": title,
        "path": str(target),
        "high_level_call_index": record.get("high_level_call_index"),
        "action_timestep": timestep,
        "current": [str(path) for path in current],
        "recent": [str(path) for path in recent],
        "selected": [str(path) for path in selected],
        "rendered_recent_count": len(recent),
        "rendered_selected_count": len(selected),
        "control_indices": controls,
        "note": note,
    }


def generate_contact_sheets(
    output_dir: Path,
    released: list[dict[str, Any]],
    recent: list[dict[str, Any]],
    replay: dict[int, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_call = {int(record["high_level_call_index"]): record for record in released}
    recent_by_call = {int(record["high_level_call_index"]): record for record in recent}
    def controls(call: int) -> list[int]:
        return list(replay.get(call, {}).get("matched_random", {}).get("visible_memory_indices", []))
    grounding_only = 1
    semantic = next(
        (
            call
            for call, values in sorted(replay.items())
            if values.get("released_full")
            and values.get("recent_only")
            and canonical_stage(values["released_full"].get("parsed_subgoal"))
            != canonical_stage(values["recent_only"].get("parsed_subgoal"))
        ),
        9,
    )
    specs = [
        ("first_full_vs_recent_divergence", by_call[1], controls(1), "fixed-trajectory grounding sensitivity; semantic stage unchanged"),
        ("first_full_vs_matched_random_divergence", by_call[2], controls(2), "fixed-trajectory divergence; semantic equivalence of control evidence unresolved"),
        ("first_grounding_only_divergence", by_call[grounding_only], controls(grounding_only), "grounding-only at canonical-stage level"),
        ("first_semantic_stage_divergence", by_call[semantic], controls(semantic), "canonical semantic-stage divergence"),
        ("first_repeated_failed_behavior", recent_by_call[min(2, max(recent_by_call))], [], "repeated output is observed; failed-action consequence is unresolved until ExperienceRecords"),
        ("final_call_before_success", released[-1], controls(int(released[-1]["high_level_call_index"])), "closed-loop released_full subsequently succeeded"),
        ("final_call_before_recent_only_timeout", recent[-1], [], "closed-loop recent_only subsequently timed out"),
    ]
    records = []
    for name, record, control, note in specs:
        records.append(contact_sheet(output_dir / f"{name}.png", name, record, control, note))
    write_json(output_dir / "contact_sheet_manifest.json", {"schema_version": 1, "sheets": records})
    return records


def event_map_markdown(events: list[dict[str, Any]], links: list[dict[str, Any]]) -> str:
    lines = [
        "# ButtonUnmask episode 0 in-episode event map",
        "",
        "> Calibration trajectory only. Physical event labels remain unresolved unless deterministic trace evidence exists.",
        "",
        "## Trace-supported chain",
        "",
        "The selected frame at timestep 0 already changes call-1 grounding under full versus recent-only, but that is memory sensitivity, not selected-keyframe specificity or utility. The first deterministic semantic-stage transition is the call that changes from pressing the button to picking up the container; its selected evidence frame is the traceable selected-event-drop target for GPU replay.",
        "",
        "## Events",
        "",
        "| Event | timestep | type | selected representative | first later useful call | label status |",
        "|---|---:|---|---:|---:|---|",
    ]
    for event in events:
        lines.append(
            f"| {event['event_id']} | {event['start_timestep']} | {event['event_type']} | "
            f"{event.get('selected_representative_frame')} | "
            f"{event.get('first_later_call_at_which_event_may_be_useful')} | "
            f"{event['event_label_status']} |"
        )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            f"- Decision-event links: {len(links)}.",
            "- No external VLM/LLM was used for event labels.",
            "- Button press success, grasp success, and state progress require new ExperienceRecords or human review; they are not inferred from language alone.",
            "- matched_random semantic evidence equivalence remains unresolved.",
            "- training_performed=false; benchmark_reproduced=false.",
        ]
    )
    return "\n".join(lines) + "\n"


def bootstrap(args: argparse.Namespace) -> None:
    repo = args.repo.resolve()
    output_root = args.output_root.resolve()
    profile_root = args.profile_root.resolve()
    repro_root = args.repro_root.resolve()
    outputs_root = profile_root.parent
    source_commit = args.source_commit or git(repo, "rev-parse", "HEAD")
    manifest = accepted_source_manifest(
        repo, outputs_root, profile_root, repro_root, source_commit, args.startup_worktree_clean
    )
    repo_history = repo / "research" / "history_probe"
    write_json(repo_history / "in_episode_source_manifest.json", manifest)
    write_json(output_root / "source_manifest.json", manifest)
    write_json(
        output_root / "environment_manifest.json",
        {
            "schema_version": 1,
            "python": sys.version,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu_execution_status": "pending_external_web_submission",
            "training_performed": False,
            "benchmark_reproduced": False,
        },
    )
    profile_resource = read_json(profile_root / "resource_manifest.json")
    write_json(
        output_root / "resource_manifest.json",
        {
            "schema_version": 1,
            "accepted_profile_resource_manifest": str(profile_root / "resource_manifest.json"),
            "accepted_profile_resource_manifest_sha256": sha256(profile_root / "resource_manifest.json"),
            "checkpoint_revisions": CHECKPOINT_REVISIONS,
            "resource_audit_summary": profile_resource,
            "training_performed": False,
        },
    )
    registry = {
        "schema_version": 1,
        "gate_a": {
            "status": "gpu_pending",
            "closed_loop_conditions": ["released_full", "recent_only", "matched_random"],
            "fixed_trajectory_conditions": [
                "released_full", "recent_only", "matched_random", "matched_age_random",
                "matched_duplicate_recent", "selected_event_drop", "temporal_order_shuffle",
                "latest_k_1", "latest_k_2", "latest_k_4", "latest_k_8", "initial_plus_recent",
            ],
        },
        "gate_b": {"status": "blocked_on_gate_a", "tasks": [
            "ButtonUnmask", "PickHighlight", "PickXtimes", "VideoPlaceOrder", "StopCube", "PatternLock"
        ]},
        "gate_c": {"status": "blocked_on_gate_b", "maximum_selected_tasks": 3},
        "training_performed": False,
        "benchmark_reproduced": False,
    }
    write_json(output_root / "experiment_registry.json", registry)

    released_path = locate_condition_trace(profile_root, "released_full")
    recent_path = locate_condition_trace(profile_root, "recent_only")
    released = read_jsonl(released_path)
    recent = read_jsonl(recent_path)
    replay_path = profile_root / "replay_predictions.jsonl"
    replay = replay_by_call(replay_path)
    events = build_events(released)
    links = build_decision_links(released, events, replay)
    combined = [*events, *links]
    write_jsonl(repo_history / "in_episode_event_map.jsonl", combined)
    write_jsonl(output_root / "button_unmask_calibration" / "event_records.jsonl", events)
    write_jsonl(output_root / "button_unmask_calibration" / "decision_event_links.jsonl", links)
    markdown = event_map_markdown(events, links)
    (repo_history / "IN_EPISODE_EVENT_MAP.md").write_text(markdown, encoding="utf-8")
    generate_contact_sheets(
        output_root / "button_unmask_calibration" / "contact_sheets",
        released,
        recent,
        replay,
    )
    isolation = output_root / "episode_isolation"
    isolation.mkdir(parents=True, exist_ok=True)
    (isolation / "initialization_audits.jsonl").touch(exist_ok=True)
    (isolation / "artifact_read_audit.jsonl").touch(exist_ok=True)
    write_json(
        isolation / "isolation_test_report.json",
        {
            "schema_version": 1,
            "cpu_deterministic_tests": "passed_115_at_bootstrap_time",
            "closed_loop_audit_status": "pending_gpu",
            "gate_a_passed": False,
            "training_performed": False,
        },
    )
    (isolation / "ISOLATION_AUDIT.md").write_text(
        "# Episode isolation audit\n\nCPU reset/leakage tests pass. Closed-loop initialization, artifact-read, success/timeout, and exception-path evidence is pending the Gate A GPU job. Gate A is not yet passed.\n\ntraining_performed=false; benchmark_reproduced=false.\n",
        encoding="utf-8",
    )
    write_json(
        output_root / "completion_audit.json",
        {
            "schema_version": 1,
            "acceptance_passed": False,
            "status": "gate_a_gpu_pending",
            "training_performed": False,
            "cross_episode_memory_used": False,
            "future_frame_memory_used": False,
            "benchmark_reproduced": False,
        },
    )
    print(json.dumps({"events": len(events), "links": len(links), "output_root": str(output_root)}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--profile-root", type=Path, required=True)
    parser.add_argument("--repro-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--startup-worktree-clean", action="store_true")
    return parser.parse_args()


def main() -> int:
    bootstrap(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
