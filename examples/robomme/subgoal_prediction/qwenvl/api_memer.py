from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Literal

import imageio
import numpy as np

_ROBOMME_ROOT = Path(__file__).resolve().parents[2]
if str(_ROBOMME_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROBOMME_ROOT))
from in_episode_protocol import (  # noqa: E402
    ArtifactReadAuditor,
    FrameRef,
    MEMER_DIAGNOSTIC_READ_MODES,
    initial_plus_recent,
    latest_k,
    matched_age_random,
    matched_duplicate_recent,
    selected_event_drop,
    temporal_order_shuffle,
)

os.environ["IMAGE_MAX_TOKEN_NUM"] = "256"
os.environ["VIDEO_MAX_TOKEN_NUM"] = "64"
os.environ["FPS_MAX_FRAMES"] = "10"

MemERImplementation = Literal["robomme_exact", "author_release"]
MEMER_IMPLEMENTATIONS = ("robomme_exact", "author_release")
MemERReadMode = Literal[
    "released_full",
    "recent_only",
    "matched_random",
    "matched_age_random",
    "matched_duplicate_recent",
    "selected_event_drop",
    "temporal_order_shuffle",
    "latest_k",
    "initial_plus_recent",
]
MEMER_READ_MODES = MEMER_DIAGNOSTIC_READ_MODES
_BOX_PATTERN = re.compile(r"<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>")
_FRAME_PATTERN = re.compile(r"step_(\d+)_image\.png$")


class MemERParseError(RuntimeError):
    """A MemER response could not be used under the selected parse policy."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _frame_index(path: str) -> int:
    match = _FRAME_PATTERN.search(path)
    if match is None:
        raise MemERParseError(f"cannot recover execution index from frame path: {path}")
    return int(match.group(1))


class Qwen3VLModelMemER:
    """RoboMME's MemER adapter with an observable exact-compatible mode.

    robomme_exact preserves the released behavior for every valid official
    request while making invalid/short-history cases explicit and non-fatal.
    author_release retains the original indexing and fallback behavior for
    regression comparison, including its exceptions.
    """

    def __init__(
        self,
        adapter_path: str,
        *,
        base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
        implementation: MemERImplementation = "robomme_exact",
        fail_on_parse_error: bool = False,
        high_level_log_path: str | None = None,
        read_mode: MemERReadMode = "released_full",
        intervention_seed: int = 0,
        artifact_read_audit_path: str | None = None,
        diagnostic_only: bool = False,
        latest_k_value: int = 4,
        matched_age_exclusion_window: int = 8,
        selected_event_drop_frame_id: str = "",
        attn_impl: str = "flash_attention_2",
        performance_trace: Any | None = None,
        gpu_device: str = "",
        engine: Any | None = None,
        infer_request_cls: Any | None = None,
        request_config_cls: Any | None = None,
    ) -> None:
        if implementation not in MEMER_IMPLEMENTATIONS:
            raise ValueError(f"implementation must be one of {MEMER_IMPLEMENTATIONS}, got {implementation!r}")
        if read_mode not in MEMER_READ_MODES:
            raise ValueError(f"read_mode must be one of {MEMER_READ_MODES}, got {read_mode!r}")

        self.model_name = "memer"
        self.subgoal_type = "grounded_subgoal"
        self.image_size = (256, 256)
        self.implementation = implementation
        self.fail_on_parse_error = fail_on_parse_error
        self.high_level_log_path = Path(high_level_log_path).expanduser().resolve() if high_level_log_path else None
        self.read_mode = read_mode
        self.intervention_seed = intervention_seed
        self.artifact_read_auditor = ArtifactReadAuditor(artifact_read_audit_path)
        self.diagnostic_only = diagnostic_only
        self.latest_k_value = latest_k_value
        self.matched_age_exclusion_window = matched_age_exclusion_window
        self.selected_event_drop_frame_id = selected_event_drop_frame_id
        self.attn_impl = attn_impl
        self.performance_trace = performance_trace
        self.gpu_device = gpu_device
        self._initialize_runtime_state()
        self.system_prompt = (
            "You are a robot program that predicts actions. The current input images "
            "from the front-view camera shows the most recent actions the robot has "
            "executed. The past keyframes are selected frames of particular importance "
            "from all the actions the robot has executed so far. Based on these, output "
            "the current subtask the robot should execute and nothing else. Some tasks "
            "may have a video input for initial setup, some may not.\n\nReturn a JSON "
            "with:\n- current_subtask: the action that should be executed at the current "
            "timestep\n- keyframe_positions: list of frame positions (1-indexed) from "
            "the current input images where actions change"
        )

        if engine is None:
            try:
                from swift.llm import InferRequest
                from swift.llm import PtEngine
                from swift.llm import RequestConfig
            except ImportError as exc:
                raise RuntimeError(
                    "ms-swift is required to load the MemER adapter; install the "
                    "official examples/robomme/requirements.txt runtime"
                ) from exc

            print(f"Loading Qwen3-VL-4B-Instruct model Adapter from {adapter_path}")
            load_span = (
                performance_trace.span(
                    "startup.qwen_model_load",
                    metadata={"model_type": "memer", "attention_implementation": attn_impl},
                )
                if performance_trace is not None
                else nullcontext()
            )
            with load_span:
                engine = PtEngine(
                    model_id_or_path=base_model_path,
                    adapters=[adapter_path],
                    attn_impl=attn_impl,
                )
            infer_request_cls = InferRequest
            request_config_cls = RequestConfig

        self.engine = engine
        self.infer_request_cls = infer_request_cls
        self.request_config_cls = request_config_cls

    @classmethod
    def for_unit_test(
        cls,
        *,
        implementation: MemERImplementation = "robomme_exact",
        fail_on_parse_error: bool = False,
        high_level_log_path: str | None = None,
        read_mode: MemERReadMode = "released_full",
        intervention_seed: int = 0,
        artifact_read_audit_path: str | None = None,
        diagnostic_only: bool = False,
        latest_k_value: int = 4,
        matched_age_exclusion_window: int = 8,
        selected_event_drop_frame_id: str = "",
        performance_trace: Any | None = None,
        gpu_device: str = "",
    ) -> Qwen3VLModelMemER:
        """Build the memory state machine without importing or loading Swift."""
        instance = cls.__new__(cls)
        instance.model_name = "memer"
        instance.subgoal_type = "grounded_subgoal"
        instance.image_size = (256, 256)
        instance.implementation = implementation
        instance.fail_on_parse_error = fail_on_parse_error
        instance.high_level_log_path = Path(high_level_log_path).expanduser().resolve() if high_level_log_path else None
        instance.read_mode = read_mode
        instance.intervention_seed = intervention_seed
        instance.artifact_read_auditor = ArtifactReadAuditor(artifact_read_audit_path)
        instance.diagnostic_only = diagnostic_only
        instance.latest_k_value = latest_k_value
        instance.matched_age_exclusion_window = matched_age_exclusion_window
        instance.selected_event_drop_frame_id = selected_event_drop_frame_id
        instance.attn_impl = "unit_test"
        instance.performance_trace = performance_trace
        instance.gpu_device = gpu_device
        instance._initialize_runtime_state()
        instance.system_prompt = (
            "You are a robot program that predicts actions. Return a JSON with current_subtask and keyframe_positions."
        )
        instance.engine = None
        instance.infer_request_cls = None
        instance.request_config_cls = None
        instance.save_dir = ""
        instance.save_json_path = ""
        instance.video_path = None
        instance.task_goal = None
        instance.subgoals = []
        instance.key_frame_paths = {}
        instance.execution_frame_paths = []
        instance.current_execution_frame_paths = []
        instance.high_level_call_index = 0
        instance.last_response = None
        instance.last_request_audit = {}
        return instance

    def _initialize_runtime_state(self) -> None:
        self.task_name: str | None = None
        self.episode_id: int | None = None
        self.current_action_step: int | None = None
        self.candidate_write_events: list[dict[str, Any]] = []
        self.last_candidate_write_events: list[dict[str, Any]] = []
        self.last_intervention_audit: dict[str, Any] = {}
        self._last_cluster_mapping: dict[int, int] = {}
        self._pending_image_write_sec = 0.0
        self._pending_image_write_count = 0
        self._last_request_construction_sec = 0.0
        self.last_inference_latency_sec: float | None = None
        self.frame_provenance: dict[str, dict[str, Any]] = {}

    @property
    def released_key_frame_paths(self) -> dict[int, str]:
        """The clustered released bank retained for compatibility."""
        return self.key_frame_paths

    def set_episode_context(self, task: str, episode_id: int) -> None:
        self.task_name = task
        self.episode_id = episode_id

    def _parse_box_patterns(
        self,
        subgoal: str,
        replacement: str = "scaled_coords",
        *,
        return_bbox: bool = False,
    ) -> str | tuple[str, list[list[int]]]:
        matches = _BOX_PATTERN.findall(subgoal)
        qwen3_vl_image_size = (1000, 1000)

        if not matches:
            return (subgoal, []) if return_bbox else subgoal

        bbox = [
            [
                int(float(match[0]) / qwen3_vl_image_size[1] * self.image_size[1]),
                int(float(match[1]) / qwen3_vl_image_size[0] * self.image_size[0]),
            ]
            for match in matches
        ]

        if replacement == "scaled_coords":
            response = _BOX_PATTERN.sub(
                lambda match: (
                    f"<{int(int(match.group(1)) * self.image_size[1] / qwen3_vl_image_size[1])}, "
                    f"{int(int(match.group(2)) * self.image_size[0] / qwen3_vl_image_size[0])}>"
                ),
                subgoal,
            )
        elif replacement == "bbox":
            response = _BOX_PATTERN.sub("<bbox>", subgoal)
        else:
            raise ValueError(f"Invalid replacement type: {replacement}")

        return (response, bbox) if return_bbox else response

    def _parse_subgoal_for_vla(self, current_subtask: str) -> str:
        return self._parse_box_patterns(
            current_subtask,
            replacement="scaled_coords",
            return_bbox=False,
        )

    def _parse_grounded_subgoal(self, subgoal: str) -> tuple[str, list[list[int]]]:
        return self._parse_box_patterns(
            subgoal,
            replacement="bbox",
            return_bbox=True,
        )

    def start_new_episode(
        self,
        save_dir: str,
        video_query: list[np.ndarray] | None,
        task_goal: str | None = None,
    ) -> None:
        self.save_dir = save_dir
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        os.makedirs(save_dir, exist_ok=True)

        ep_name = os.path.basename(save_dir)
        self.save_json_path = os.path.join(
            os.path.dirname(save_dir),
            f"{ep_name}_MemER_log.jsonl",
        )

        if video_query:
            video_path = os.path.join(self.save_dir, "step_0_video.mp4")
            imageio.mimsave(video_path, video_query, fps=30)
            self.video_path = video_path
        else:
            self.video_path = None

        self.task_goal = task_goal
        self.subgoals: list[str] = []
        self.key_frame_paths: dict[int, str] = {}
        self.candidate_write_events = []
        self.last_candidate_write_events = []
        self.execution_frame_paths: list[str] = []
        self.current_execution_frame_paths: list[str] = []
        self.high_level_call_index = 0
        self.last_response: str | None = None
        self.last_inference_latency_sec = None
        self.last_request_audit: dict[str, Any] = {}
        self.last_intervention_audit = {}
        self._last_cluster_mapping = {}
        self._pending_image_write_sec = 0.0
        self._pending_image_write_count = 0
        self._last_request_construction_sec = 0.0
        self.frame_provenance = {}

    def mutable_state_snapshot(self) -> dict[str, int]:
        """Return deterministic sizes for all MemER episode-derived state."""
        return {
            "memory_bank_size": len(getattr(self, "key_frame_paths", {})),
            "candidate_event_count": len(getattr(self, "candidate_write_events", [])),
            "recent_buffer_size": len(getattr(self, "current_execution_frame_paths", [])),
            "execution_frame_count": len(getattr(self, "execution_frame_paths", [])),
            "subgoal_history_size": len(getattr(self, "subgoals", [])),
            "frame_provenance_count": len(getattr(self, "frame_provenance", {})),
        }

    def reset_episode_state(self) -> dict[str, int]:
        """Clear every MemER state item that may derive from an episode."""
        self.task_name = None
        self.episode_id = None
        self.current_action_step = None
        self.task_goal = None
        self.video_path = None
        self.subgoals = []
        self.key_frame_paths = {}
        self.candidate_write_events = []
        self.last_candidate_write_events = []
        self.execution_frame_paths = []
        self.current_execution_frame_paths = []
        self.high_level_call_index = 0
        self.last_response = None
        self.last_inference_latency_sec = None
        self.last_request_audit = {}
        self.last_intervention_audit = {}
        self._last_cluster_mapping = {}
        self._pending_image_write_sec = 0.0
        self._pending_image_write_count = 0
        self._last_request_construction_sec = 0.0
        self.frame_provenance = {}
        return self.mutable_state_snapshot()

    def merge_key_frame_paths(self, dist: int = 8) -> list[int]:
        key_frame_ids = list(self.key_frame_paths.keys())
        nums = sorted(key_frame_ids)

        if not nums and self.implementation == "robomme_exact":
            self._last_cluster_mapping = {}
            return []

        groups: list[list[int]] = []
        cur = [nums[0]]
        for value in nums[1:]:
            if value - cur[-1] <= dist:
                cur.append(value)
            else:
                groups.append(cur)
                cur = [value]
        groups.append(cur)

        medians = [group[len(group) // 2] for group in groups]
        self._last_cluster_mapping = {
            value: median for group, median in zip(groups, medians) for value in group
        }
        self.key_frame_paths = {median: self.key_frame_paths[median] for median in medians}
        print("merged:", key_frame_ids, "->", medians)
        return medians

    def _memory_snapshot(self) -> list[dict[str, Any]]:
        return [{"index": index, "path": path} for index, path in self.key_frame_paths.items()]

    def update_history_subgoals(
        self,
        subgoal: str,
    ) -> tuple[str, dict[str, Any]]:
        response = json.loads(subgoal)
        if not isinstance(response, dict):
            raise MemERParseError("response JSON must be an object")

        current_subtask = response.get("current_subtask")
        keyframe_positions = response.get("keyframe_positions")
        if not isinstance(current_subtask, str) or not current_subtask.strip():
            raise MemERParseError("current_subtask must be a non-empty string")
        if not isinstance(keyframe_positions, list):
            raise MemERParseError("keyframe_positions must be a list")

        candidate_indices: list[int] = []
        accepted_positions: list[int] = []
        invalid_positions: list[Any] = []
        candidate_records: list[tuple[int, int, str]] = []

        if self.implementation == "author_release":
            for key_id in keyframe_positions:
                path_str = self.current_execution_frame_paths[key_id - 1]
                absolute_index = _frame_index(path_str)
                candidate_records.append((key_id, absolute_index, path_str))
                self.key_frame_paths[absolute_index] = path_str
                accepted_positions.append(key_id)
                candidate_indices.append(absolute_index)
            medians = self.merge_key_frame_paths()
        else:
            recent_count = len(self.current_execution_frame_paths)
            for key_id in keyframe_positions:
                if isinstance(key_id, bool) or not isinstance(key_id, int) or key_id < 1 or key_id > recent_count:
                    invalid_positions.append(key_id)
                    continue
                path_str = self.current_execution_frame_paths[key_id - 1]
                absolute_index = _frame_index(path_str)
                candidate_records.append((key_id, absolute_index, path_str))

            if invalid_positions and self.fail_on_parse_error:
                raise MemERParseError(
                    f"out-of-range or non-integer keyframe positions: {invalid_positions}; recent_count={recent_count}"
                )

            for key_id, absolute_index, path_str in candidate_records:
                self.key_frame_paths[absolute_index] = path_str
                accepted_positions.append(key_id)
                candidate_indices.append(absolute_index)
            medians = self.merge_key_frame_paths()

        write_events = []
        for key_id, absolute_index, path_str in candidate_records:
            event = {
                "writer_high_level_call_index": self.high_level_call_index,
                "relative_keyframe_position": key_id,
                "absolute_frame_index": absolute_index,
                "path": path_str,
                "task": self.task_name,
                "episode_id": self.episode_id,
                "action_timestep": self.current_action_step,
                "predicted_subgoal_at_write": current_subtask,
                "cluster_representative_after_update": self._last_cluster_mapping.get(absolute_index),
            }
            write_events.append(event)
            self.candidate_write_events.append(event)
        self.last_candidate_write_events = write_events

        return current_subtask, {
            "keyframe_positions": keyframe_positions,
            "accepted_keyframe_positions": accepted_positions,
            "invalid_keyframe_positions": invalid_positions,
            "candidate_indices": candidate_indices,
            "raw_candidate_writes": write_events,
            "selected_median_indices": medians,
        }

    def _wrap_images(self, image_paths: list[str]) -> str:
        if not image_paths:
            return "[]"
        return "[" + ", ".join("<image>" for _ in image_paths) + "]"

    def add_execution_frame(
        self,
        image_query: np.ndarray,
        *,
        action_step: int | None = None,
    ) -> None:
        if action_step is not None:
            self.current_action_step = action_step
        image_path = os.path.join(
            self.save_dir,
            f"step_{len(self.execution_frame_paths)}_image.png",
        )
        trace_context = (
            self.performance_trace.span(
                "episode.mem_execution_frame_write",
                action_step=self.current_action_step,
                high_level_call_index=self.high_level_call_index,
                metadata={"frame_index": len(self.execution_frame_paths)},
            )
            if self.performance_trace is not None
            else nullcontext(None)
        )
        start_perf_ns = time.perf_counter_ns()
        with trace_context as active_span:
            imageio.imwrite(image_path, image_query)
            self.execution_frame_paths.append(image_path)
            self.frame_provenance[image_path] = {
                "frame_id": str(len(self.execution_frame_paths) - 1),
                "path": image_path,
                "task": self.task_name,
                "episode_id": self.episode_id,
                "timestep": self.current_action_step,
                "event_id": None,
            }
            if active_span is not None:
                active_span.metadata["bytes"] = Path(image_path).stat().st_size
        duration_sec = (time.perf_counter_ns() - start_perf_ns) / 1_000_000_000
        self._pending_image_write_sec += duration_sec
        self._pending_image_write_count += 1

    def _get_current_execution_frame_paths(self) -> list[str]:
        if self.implementation == "author_release":
            if len(self.execution_frame_paths) == 1:
                return self.execution_frame_paths
            index = -1
            count = 8
            paths: list[str] = []
            while count > 0:
                paths.insert(0, self.execution_frame_paths[index])
                index -= 2
                count -= 1
            return paths

        indices = list(range(len(self.execution_frame_paths) - 1, -1, -2))[:8]
        return [self.execution_frame_paths[index] for index in reversed(indices)]

    def _frame_ref(self, path: str) -> FrameRef:
        provenance = self.frame_provenance.get(path)
        if provenance is None:
            return FrameRef(
                frame_id=str(_frame_index(path)),
                path=path,
                task=self.task_name or "unscoped",
                episode_id=self.episode_id if self.episode_id is not None else -1,
                timestep=_frame_index(path),
            )
        return FrameRef(
            frame_id=str(provenance["frame_id"]),
            path=str(provenance["path"]),
            task=str(provenance["task"]),
            episode_id=int(provenance["episode_id"]),
            timestep=int(provenance["timestep"]),
            event_id=provenance.get("event_id"),
        )

    def _audit_prompt_reads(self, visible_paths: list[str], recent_paths: list[str]) -> None:
        if self.artifact_read_auditor.path is None:
            return
        if self.task_name is None or self.episode_id is None or self.current_action_step is None:
            raise MemERParseError("episode provenance is incomplete for strict artifact auditing")
        for artifact_type, paths, allow_current in (
            ("selected_memory", visible_paths, False),
            ("recent_frame", recent_paths, True),
        ):
            for path in paths:
                provenance = self.frame_provenance.get(path, {})
                self.artifact_read_auditor.audit(
                    requested=path,
                    artifact_type=artifact_type,
                    source_task=provenance.get("task"),
                    source_episode=provenance.get("episode_id"),
                    source_timestep=provenance.get("timestep"),
                    requesting_task=self.task_name,
                    requesting_episode=self.episode_id,
                    requesting_timestep=self.current_action_step,
                    allow_current_observation=allow_current,
                    diagnostic_only=self.diagnostic_only,
                )

    def _select_visible_memory_paths(self) -> list[str]:
        released_paths = list(self.key_frame_paths.values())
        released_indices = [_frame_index(path) for path in released_paths]
        requested_count = 0 if self.read_mode == "recent_only" else len(released_paths)
        eligible_pool: list[tuple[int, str]] = []
        preferred_pool: list[tuple[int, str]] = []
        replacement_used = False
        detail: dict[str, Any] = {}

        if self.read_mode == "released_full":
            visible_paths = released_paths
        elif self.read_mode == "recent_only":
            visible_paths = []
        elif self.read_mode == "matched_random":
            recent_indices = {_frame_index(path) for path in self.current_execution_frame_paths}
            released_set = set(released_indices)
            eligible_pool = [
                (_frame_index(path), path)
                for path in self.execution_frame_paths
                if _frame_index(path) not in recent_indices
            ]
            preferred_pool = [item for item in eligible_pool if item[0] not in released_set]
            if requested_count and not eligible_pool:
                raise MemERParseError(
                    "matched_random requested historical images but no eligible earlier frame exists"
                )
            seed_material = (
                f"{self.intervention_seed}:{self.task_name}:{self.episode_id}:"
                f"{self.high_level_call_index}"
            ).encode("utf-8")
            derived_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
            generator = random.Random(derived_seed)
            if len(preferred_pool) >= requested_count:
                selected = generator.sample(preferred_pool, requested_count)
            elif len(eligible_pool) >= requested_count:
                remaining = [item for item in eligible_pool if item not in preferred_pool]
                selected = list(preferred_pool)
                selected.extend(generator.sample(remaining, requested_count - len(selected)))
                generator.shuffle(selected)
            else:
                replacement_used = requested_count > len(eligible_pool)
                selected = list(eligible_pool)
                while len(selected) < requested_count:
                    selected.append(generator.choice(eligible_pool))
                generator.shuffle(selected)
            visible_paths = [path for _, path in selected]
        else:
            released_refs = [self._frame_ref(path) for path in released_paths]
            recent_refs = [self._frame_ref(path) for path in self.current_execution_frame_paths]
            history_refs = [self._frame_ref(path) for path in self.execution_frame_paths]
            task = self.task_name or "unscoped"
            episode_id = self.episode_id if self.episode_id is not None else -1
            decision_timestep = (
                self.current_action_step
                if self.current_action_step is not None
                else max([frame.timestep for frame in history_refs], default=-1) + 1
            )
            if self.read_mode == "matched_age_random":
                chosen, detail = matched_age_random(
                    released_refs,
                    history_refs,
                    recent_refs,
                    task=task,
                    episode_id=episode_id,
                    decision_timestep=decision_timestep,
                    exclusion_window=self.matched_age_exclusion_window,
                    seed=self.intervention_seed,
                    call_index=self.high_level_call_index,
                )
            elif self.read_mode == "matched_duplicate_recent":
                historical_recent_refs = [
                    frame for frame in recent_refs if frame.timestep < decision_timestep
                ]
                excluded_nonhistorical = [
                    frame.frame_id
                    for frame in recent_refs
                    if frame.timestep >= decision_timestep
                ]
                chosen, detail = matched_duplicate_recent(
                    len(released_refs), historical_recent_refs
                )
                detail.update(
                    {
                        "eligible_historical_recent_frame_ids": [
                            frame.frame_id for frame in historical_recent_refs
                        ],
                        "excluded_nonhistorical_recent_frame_ids": excluded_nonhistorical,
                    }
                )
            elif self.read_mode == "selected_event_drop":
                chosen, detail = selected_event_drop(
                    released_refs,
                    dropped_frame_id=self.selected_event_drop_frame_id,
                )
            elif self.read_mode == "temporal_order_shuffle":
                chosen, detail = temporal_order_shuffle(
                    released_refs,
                    seed=self.intervention_seed,
                    task=task,
                    episode_id=episode_id,
                    call_index=self.high_level_call_index,
                )
            elif self.read_mode == "latest_k":
                chosen, detail = latest_k(released_refs, self.latest_k_value)
            elif self.read_mode == "initial_plus_recent":
                first_id = history_refs[0].frame_id if history_refs else ""
                chosen, detail = initial_plus_recent(
                    history_refs,
                    first_execution_frame_id=first_id,
                )
            else:  # pragma: no cover - guarded by constructor validation
                raise MemERParseError(f"unsupported read mode: {self.read_mode}")
            visible_paths = [frame.path for frame in chosen]
            requested_count = len(visible_paths)
            eligible_pool = [(_frame_index(frame.path), frame.path) for frame in history_refs]
            replacement_used = bool(detail.get("replacement_used", False))

        self.last_intervention_audit = {
            "intervention_mode": self.read_mode,
            "released_selected_memory_indices": released_indices,
            "visible_memory_indices": [_frame_index(path) for path in visible_paths],
            "requested_visible_memory_count": requested_count,
            "actual_visible_memory_count": len(visible_paths),
            "random_eligible_pool": [index for index, _ in eligible_pool],
            "random_preferred_pool": [index for index, _ in preferred_pool],
            "replacement_used": replacement_used,
            "intervention_seed": self.intervention_seed,
            **detail,
        }
        return visible_paths

    def build_infer_request_dict(self) -> dict[str, Any]:
        video_prefix = "The task has a video input for initial setup: <video>\n" if self.video_path else ""
        self.current_execution_frame_paths = self._get_current_execution_frame_paths()
        visible_memory_paths = self._select_visible_memory_paths()
        self._audit_prompt_reads(visible_memory_paths, self.current_execution_frame_paths)

        user_prompt = (
            f"{video_prefix}The task goal is: {self.task_goal}\n"
            "Here are the selected frames from the entirety of the full execution "
            "that are of particular importance:"
            f"{self._wrap_images(visible_memory_paths)}\n"
            "Here is current input image list from the front-view camera: "
            f"{self._wrap_images(self.current_execution_frame_paths)}\n\n"
            "What subtask should the robot execute and what is the keyframe position?"
        )
        all_image_paths = visible_memory_paths + self.current_execution_frame_paths

        request_dict: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "images": all_image_paths,
        }
        if self.video_path is not None:
            request_dict["videos"] = [self.video_path]

        self.last_request_audit = {
            "image_count": len(all_image_paths),
            "image_order": list(all_image_paths),
            "keyframe_count": len(visible_memory_paths),
            "keyframe_indices": [_frame_index(path) for path in visible_memory_paths],
            "recent_count": len(self.current_execution_frame_paths),
            "recent_indices": [_frame_index(path) for path in self.current_execution_frame_paths],
        }
        return request_dict

    def prepare_infer_request(self) -> Any:
        trace_context = (
            self.performance_trace.span(
                "episode.qwen_request_build",
                action_step=self.current_action_step,
                high_level_call_index=self.high_level_call_index,
                metadata={"model_type": "memer"},
            )
            if self.performance_trace is not None
            else nullcontext(None)
        )
        start_perf_ns = time.perf_counter_ns()
        with trace_context as active_span:
            request_dict = self.build_infer_request_dict()
            print(json.dumps(request_dict, sort_keys=True))

            with open(self.save_json_path, "a", encoding="utf-8") as handle:
                json.dump(request_dict, handle)
                handle.write("\n")

            infer_request = (
                request_dict
                if self.infer_request_cls is None
                else self.infer_request_cls(**request_dict)
            )
            if active_span is not None:
                active_span.metadata.update(
                    {
                        "memory_image_count": self.last_request_audit["keyframe_count"],
                        "recent_image_count": self.last_request_audit["recent_count"],
                        "total_image_count": self.last_request_audit["image_count"],
                    }
                )
        self._last_request_construction_sec = (
            time.perf_counter_ns() - start_perf_ns
        ) / 1_000_000_000
        return infer_request

    def _append_high_level_log(self, record: dict[str, Any]) -> None:
        if self.high_level_log_path is None:
            return
        self.high_level_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.high_level_log_path.open("a", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")

    def process_response(
        self,
        response: str,
        *,
        request_audit: dict[str, Any] | None = None,
        inference_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Parse one response, update memory, and record the full transition."""
        parse_start_perf_ns = time.perf_counter_ns()
        inference_metadata = dict(inference_metadata or {})
        memory_before = self._memory_snapshot()
        subgoal_before = self.subgoals[-1] if self.subgoals else None
        parsed_json: Any = None
        parse_error: str | None = None
        update_audit: dict[str, Any] = {
            "keyframe_positions": [],
            "accepted_keyframe_positions": [],
            "invalid_keyframe_positions": [],
            "candidate_indices": [],
            "raw_candidate_writes": [],
            "selected_median_indices": list(self.key_frame_paths),
        }
        fallback_used = False
        returned_subgoal: str | None = None

        try:
            parsed_json = json.loads(response)
            current_subtask, update_audit = self.update_history_subgoals(response)
            returned_subgoal = self._parse_subgoal_for_vla(current_subtask)
            if self.implementation == "robomme_exact" and update_audit["invalid_keyframe_positions"]:
                parse_error = f"ignored invalid keyframe positions: {update_audit['invalid_keyframe_positions']}"
            if self.implementation == "robomme_exact":
                self.subgoals.append(returned_subgoal)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
            if self.implementation == "author_release":
                returned_subgoal = self.subgoals[-1]
            elif self.fail_on_parse_error or not self.subgoals:
                inference_metadata["response_parsing_sec"] = (
                    time.perf_counter_ns() - parse_start_perf_ns
                ) / 1_000_000_000
                record = self._high_level_record(
                    response=response,
                    parsed_json=parsed_json,
                    parse_error=parse_error,
                    request_audit=request_audit,
                    update_audit=update_audit,
                    memory_before=memory_before,
                    subgoal_before=subgoal_before,
                    returned_subgoal=None,
                    fallback_used=False,
                    inference_metadata=inference_metadata,
                )
                self._append_high_level_log(record)
                self.high_level_call_index += 1
                raise MemERParseError(parse_error) from exc
            else:
                returned_subgoal = self.subgoals[-1]
                fallback_used = True

        inference_metadata["response_parsing_sec"] = (
            time.perf_counter_ns() - parse_start_perf_ns
        ) / 1_000_000_000
        record = self._high_level_record(
            response=response,
            parsed_json=parsed_json,
            parse_error=parse_error,
            request_audit=request_audit,
            update_audit=update_audit,
            memory_before=memory_before,
            subgoal_before=subgoal_before,
            returned_subgoal=returned_subgoal,
            fallback_used=fallback_used,
            inference_metadata=inference_metadata,
        )
        self._append_high_level_log(record)
        self.high_level_call_index += 1
        self.last_response = response
        return returned_subgoal

    def _high_level_record(
        self,
        *,
        response: str,
        parsed_json: Any,
        parse_error: str | None,
        request_audit: dict[str, Any] | None,
        update_audit: dict[str, Any],
        memory_before: list[dict[str, Any]],
        subgoal_before: str | None,
        returned_subgoal: str | None,
        fallback_used: bool,
        inference_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        prompt_audit = request_audit or dict(self.last_request_audit)
        intervention = dict(self.last_intervention_audit)
        if fallback_used:
            parse_status = "fallback"
        elif parse_error:
            parse_status = "error_or_ignored_invalid"
        else:
            parse_status = "success"
        return {
            "schema_version": 2,
            "timestamp_utc": _utc_now(),
            "implementation": self.implementation,
            "model_type": "memer",
            "qwen_inference_executed": inference_metadata.get("qwen_inference_executed", False),
            "reused_last_response": False,
            "call_index": self.high_level_call_index,
            "high_level_call_index": self.high_level_call_index,
            "action_timestep": self.current_action_step,
            "task": self.task_name,
            "episode_id": self.episode_id,
            "episode_dir": self.save_dir,
            "task_goal": self.task_goal,
            "gpu_device": self.gpu_device,
            "attention_implementation": self.attn_impl,
            "request_construction_sec": inference_metadata.get("request_construction_sec"),
            "image_writing_sec": inference_metadata.get("image_writing_sec"),
            "image_writing_count": inference_metadata.get("image_writing_count"),
            "engine_infer_sec": inference_metadata.get("engine_infer_sec"),
            "response_parsing_sec": inference_metadata.get("response_parsing_sec"),
            "raw_response_character_count": len(response),
            "raw_response_token_count": inference_metadata.get("raw_response_token_count"),
            "raw_response": response,
            "parsed_json": parsed_json,
            "parse_error": parse_error,
            "parse_status": parse_status,
            "fallback_used": fallback_used,
            "returned_subgoal": returned_subgoal,
            "prompt": prompt_audit,
            "memory_image_count": prompt_audit.get("keyframe_count", 0),
            "recent_image_count": prompt_audit.get("recent_count", 0),
            "total_image_count": prompt_audit.get("image_count", 0),
            "image_indices_in_prompt_order": [
                _frame_index(path) for path in prompt_audit.get("image_order", [])
            ],
            "candidate_relative_positions": update_audit["accepted_keyframe_positions"],
            "candidate_indices": update_audit["candidate_indices"],
            "raw_candidate_writes": update_audit.get("raw_candidate_writes", []),
            "invalid_keyframe_positions": update_audit["invalid_keyframe_positions"],
            "selected_median_indices": update_audit["selected_median_indices"],
            "memory_before": memory_before,
            "memory_after": self._memory_snapshot(),
            "released_clustered_keyframe_bank": self._memory_snapshot(),
            "visible_memory_indices": intervention.get("visible_memory_indices", []),
            "recent_frame_indices": prompt_audit.get("recent_indices", []),
            "intervention_mode": self.read_mode,
            "intervention": intervention,
            "subgoal_before": subgoal_before,
            "subgoal_after": returned_subgoal,
        }

    @staticmethod
    def _response_token_count(response_item: Any, raw_response: str) -> int:
        usage = getattr(response_item, "usage", None)
        if isinstance(usage, dict):
            value = usage.get("completion_tokens")
        else:
            value = getattr(usage, "completion_tokens", None)
        return int(value) if isinstance(value, int) else len(raw_response.split())

    def call(self, *, action_step: int | None = None) -> str:
        if action_step is not None:
            self.current_action_step = action_step
        if self.engine is None:
            raise RuntimeError("MemER engine is not loaded")
        infer_request = self.prepare_infer_request()
        if self.request_config_cls is None:
            raise RuntimeError("MemER request config class is unavailable")

        infer_trace = (
            self.performance_trace.span(
                "episode.qwen_infer",
                action_step=self.current_action_step,
                high_level_call_index=self.high_level_call_index,
                metadata={
                    "model_type": "memer",
                    "memory_image_count": self.last_request_audit["keyframe_count"],
                    "recent_image_count": self.last_request_audit["recent_count"],
                    "total_image_count": self.last_request_audit["image_count"],
                },
            )
            if self.performance_trace is not None
            else nullcontext(None)
        )
        infer_start_perf_ns = time.perf_counter_ns()
        with infer_trace:
            response = self.engine.infer(
                [infer_request],
                request_config=self.request_config_cls(
                    max_tokens=128,
                    temperature=0,
                ),
            )
        engine_infer_sec = (
            time.perf_counter_ns() - infer_start_perf_ns
        ) / 1_000_000_000
        self.last_inference_latency_sec = engine_infer_sec
        response_item = response[0]
        raw_response = response_item.choices[0].message.content
        print("Response: ", raw_response)

        with open(self.save_json_path, "a", encoding="utf-8") as handle:
            json.dump({"response": raw_response}, handle)
            handle.write("\n")

        inference_metadata = {
            "qwen_inference_executed": True,
            "request_construction_sec": self._last_request_construction_sec,
            "image_writing_sec": self._pending_image_write_sec,
            "image_writing_count": self._pending_image_write_count,
            "engine_infer_sec": engine_infer_sec,
            "raw_response_token_count": self._response_token_count(response_item, raw_response),
        }
        parse_trace = (
            self.performance_trace.span(
                "episode.qwen_parse_and_memory_update",
                action_step=self.current_action_step,
                high_level_call_index=self.high_level_call_index,
                metadata={"model_type": "memer"},
            )
            if self.performance_trace is not None
            else nullcontext(None)
        )
        try:
            with parse_trace:
                return self.process_response(
                    raw_response,
                    request_audit=dict(self.last_request_audit),
                    inference_metadata=inference_metadata,
                )
        finally:
            self._pending_image_write_sec = 0.0
            self._pending_image_write_count = 0
