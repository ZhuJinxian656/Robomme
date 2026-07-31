from __future__ import annotations

from datetime import UTC
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Literal

import imageio
import numpy as np

os.environ["IMAGE_MAX_TOKEN_NUM"] = "256"
os.environ["VIDEO_MAX_TOKEN_NUM"] = "64"
os.environ["FPS_MAX_FRAMES"] = "10"

MemERImplementation = Literal["robomme_exact", "author_release"]
MEMER_IMPLEMENTATIONS = ("robomme_exact", "author_release")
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
        attn_impl: str = "flash_attention_2",
        engine: Any | None = None,
        infer_request_cls: Any | None = None,
        request_config_cls: Any | None = None,
    ) -> None:
        if implementation not in MEMER_IMPLEMENTATIONS:
            raise ValueError(f"implementation must be one of {MEMER_IMPLEMENTATIONS}, got {implementation!r}")

        self.model_name = "memer"
        self.subgoal_type = "grounded_subgoal"
        self.image_size = (256, 256)
        self.implementation = implementation
        self.fail_on_parse_error = fail_on_parse_error
        self.high_level_log_path = Path(high_level_log_path).expanduser().resolve() if high_level_log_path else None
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
    ) -> Qwen3VLModelMemER:
        """Build the memory state machine without importing or loading Swift."""
        instance = cls.__new__(cls)
        instance.model_name = "memer"
        instance.subgoal_type = "grounded_subgoal"
        instance.image_size = (256, 256)
        instance.implementation = implementation
        instance.fail_on_parse_error = fail_on_parse_error
        instance.high_level_log_path = Path(high_level_log_path).expanduser().resolve() if high_level_log_path else None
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
        self.execution_frame_paths: list[str] = []
        self.current_execution_frame_paths: list[str] = []
        self.high_level_call_index = 0
        self.last_response: str | None = None
        self.last_request_audit: dict[str, Any] = {}

    def merge_key_frame_paths(self, dist: int = 8) -> list[int]:
        key_frame_ids = list(self.key_frame_paths.keys())
        nums = sorted(key_frame_ids)

        if not nums and self.implementation == "robomme_exact":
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

        if self.implementation == "author_release":
            for key_id in keyframe_positions:
                path_str = self.current_execution_frame_paths[key_id - 1]
                absolute_index = _frame_index(path_str)
                self.key_frame_paths[absolute_index] = path_str
                accepted_positions.append(key_id)
                candidate_indices.append(absolute_index)
            medians = self.merge_key_frame_paths()
        else:
            recent_count = len(self.current_execution_frame_paths)
            candidates: list[tuple[int, int, str]] = []
            for key_id in keyframe_positions:
                if isinstance(key_id, bool) or not isinstance(key_id, int) or key_id < 1 or key_id > recent_count:
                    invalid_positions.append(key_id)
                    continue
                path_str = self.current_execution_frame_paths[key_id - 1]
                absolute_index = _frame_index(path_str)
                candidates.append((key_id, absolute_index, path_str))

            if invalid_positions and self.fail_on_parse_error:
                raise MemERParseError(
                    f"out-of-range or non-integer keyframe positions: {invalid_positions}; recent_count={recent_count}"
                )

            for key_id, absolute_index, path_str in candidates:
                self.key_frame_paths[absolute_index] = path_str
                accepted_positions.append(key_id)
                candidate_indices.append(absolute_index)
            medians = self.merge_key_frame_paths()

        return current_subtask, {
            "keyframe_positions": keyframe_positions,
            "accepted_keyframe_positions": accepted_positions,
            "invalid_keyframe_positions": invalid_positions,
            "candidate_indices": candidate_indices,
            "selected_median_indices": medians,
        }

    def _wrap_images(self, image_paths: list[str]) -> str:
        if not image_paths:
            return "[]"
        return "[" + ", ".join("<image>" for _ in image_paths) + "]"

    def add_execution_frame(self, image_query: np.ndarray) -> None:
        image_path = os.path.join(
            self.save_dir,
            f"step_{len(self.execution_frame_paths)}_image.png",
        )
        imageio.imwrite(image_path, image_query)
        self.execution_frame_paths.append(image_path)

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

    def build_infer_request_dict(self) -> dict[str, Any]:
        video_prefix = "The task has a video input for initial setup: <video>\n" if self.video_path else ""
        self.current_execution_frame_paths = self._get_current_execution_frame_paths()
        key_frame_paths = list(self.key_frame_paths.values())

        user_prompt = (
            f"{video_prefix}The task goal is: {self.task_goal}\n"
            "Here are the selected frames from the entirety of the full execution "
            "that are of particular importance:"
            f"{self._wrap_images(key_frame_paths)}\n"
            "Here is current input image list from the front-view camera: "
            f"{self._wrap_images(self.current_execution_frame_paths)}\n\n"
            "What subtask should the robot execute and what is the keyframe position?"
        )
        all_image_paths = key_frame_paths + self.current_execution_frame_paths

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
            "keyframe_count": len(key_frame_paths),
            "keyframe_indices": [_frame_index(path) for path in key_frame_paths],
            "recent_count": len(self.current_execution_frame_paths),
            "recent_indices": [_frame_index(path) for path in self.current_execution_frame_paths],
        }
        return request_dict

    def prepare_infer_request(self) -> Any:
        request_dict = self.build_infer_request_dict()
        print(json.dumps(request_dict, sort_keys=True))

        with open(self.save_json_path, "a", encoding="utf-8") as handle:
            json.dump(request_dict, handle)
            handle.write("\n")

        if self.infer_request_cls is None:
            return request_dict
        return self.infer_request_cls(**request_dict)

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
    ) -> str:
        """Parse one response, update memory, and record the full transition."""
        memory_before = self._memory_snapshot()
        subgoal_before = self.subgoals[-1] if self.subgoals else None
        parsed_json: Any = None
        parse_error: str | None = None
        update_audit: dict[str, Any] = {
            "keyframe_positions": [],
            "accepted_keyframe_positions": [],
            "invalid_keyframe_positions": [],
            "candidate_indices": [],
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
                )
                self._append_high_level_log(record)
                self.high_level_call_index += 1
                raise MemERParseError(parse_error) from exc
            else:
                returned_subgoal = self.subgoals[-1]
                fallback_used = True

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
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "timestamp_utc": _utc_now(),
            "implementation": self.implementation,
            "call_index": self.high_level_call_index,
            "episode_dir": self.save_dir,
            "task_goal": self.task_goal,
            "raw_response": response,
            "parsed_json": parsed_json,
            "parse_error": parse_error,
            "fallback_used": fallback_used,
            "returned_subgoal": returned_subgoal,
            "prompt": request_audit or dict(self.last_request_audit),
            "candidate_relative_positions": update_audit["accepted_keyframe_positions"],
            "candidate_indices": update_audit["candidate_indices"],
            "invalid_keyframe_positions": update_audit["invalid_keyframe_positions"],
            "selected_median_indices": update_audit["selected_median_indices"],
            "memory_before": memory_before,
            "memory_after": self._memory_snapshot(),
            "subgoal_before": subgoal_before,
            "subgoal_after": returned_subgoal,
        }

    def call(self) -> str:
        if self.engine is None:
            raise RuntimeError("MemER engine is not loaded")
        infer_request = self.prepare_infer_request()
        if self.request_config_cls is None:
            raise RuntimeError("MemER request config class is unavailable")

        response = self.engine.infer(
            [infer_request],
            request_config=self.request_config_cls(
                max_tokens=128,
                temperature=0,
            ),
        )
        raw_response = response[0].choices[0].message.content
        print("Response: ", raw_response)

        with open(self.save_json_path, "a", encoding="utf-8") as handle:
            json.dump({"response": raw_response}, handle)
            handle.write("\n")

        return self.process_response(
            raw_response,
            request_audit=dict(self.last_request_audit),
        )
