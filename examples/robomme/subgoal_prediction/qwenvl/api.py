from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import pprint
import re
import shutil
import time
from typing import Any, List

import imageio
import numpy as np

os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
os.environ['VIDEO_MAX_TOKEN_NUM'] = '64'
os.environ['FPS_MAX_FRAMES'] = '10'
try:
    from swift.llm import InferRequest, PtEngine, RequestConfig
except ImportError:  # CPU-only audits and CLI help do not need the VLM runtime.
    InferRequest = None
    PtEngine = None
    RequestConfig = None

class Qwen3VLModel:
    
    def __init__(
        self,
        adapter_path: str,
        subgoal_type: str = "simple_subgoal",
        *,
        base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct",
        attn_impl: str = "flash_attention_2",
        high_level_log_path: str | None = None,
        performance_trace: Any | None = None,
        gpu_device: str = "",
    ):
        self.model_name = "qwenvl"
        self.subgoal_type = subgoal_type
        self.image_size = (256, 256)
        self.high_level_log_path = Path(high_level_log_path).expanduser().resolve() if high_level_log_path else None
        self.performance_trace = performance_trace
        self.gpu_device = gpu_device
        self.attn_impl = attn_impl
        self.high_level_call_index = 0
        
        assert subgoal_type in ["simple_subgoal", "grounded_subgoal"]
        
        # Load appropriate prompt dictionary
        if subgoal_type == "simple_subgoal":
            self.system_prompt = "You are a helpful assistant to help guide the robot to complete the task by predicting a sequence of language subgoals"
        elif subgoal_type == "grounded_subgoal":
            self.system_prompt = "You are a helpful assistant to help guide the robot to complete the task by predicting a sequence of grounded language subgoals"
        else:
            raise ValueError(f"Invalid subgoal type: {subgoal_type}")
        
        if PtEngine is None:
            raise RuntimeError(
                "ms-swift is required to load the QwenVL adapter; install the "
                "official examples/robomme/requirements.txt runtime"
            )
        print(f"Loading Qwen3-VL-4B-Instruct model Adapter from {adapter_path}")
        load_trace = (
            performance_trace.span(
                "startup.qwen_model_load",
                metadata={"model_type": "qwenvl", "attention_implementation": attn_impl},
            )
            if performance_trace is not None
            else nullcontext()
        )
        with load_trace:
            self.engine = PtEngine(
                model_id_or_path=base_model_path,
                adapters=[adapter_path],
                attn_impl=attn_impl,
            )
        
    def _parse_box_patterns(self, subgoal: str, replacement: str = "scaled_coords", return_bbox: bool = False):
        """
        Parse box patterns from subgoal and replace them.
        
        Args:
            subgoal: The subgoal string containing box patterns
            replacement: Either "scaled_coords" to replace with <x, y> or "bbox" to replace with <bbox>
            return_bbox: If True, also return the list of bbox coordinates
        
        Returns:
            If return_bbox is False: modified subgoal string
            If return_bbox is True: tuple of (modified subgoal string, bbox list)
        """
        matches = re.findall(r'<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>', subgoal)
        
        qwen3_vl_image_size = (1000, 1000)
        
        if len(matches) == 0:
            if return_bbox:
                return subgoal, []
            return subgoal
        
        # Extract bbox coordinates (scaled)
        bbox = [[int(float(match[0])/qwen3_vl_image_size[1]*self.image_size[1]), 
                 int(float(match[1])/qwen3_vl_image_size[0]*self.image_size[0])] for match in matches]
        
        # Replace based on replacement type
        if replacement == "scaled_coords":
            response = re.sub(
                r'<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>',
                lambda m: f'<{int(int(m.group(1)) * self.image_size[1] / qwen3_vl_image_size[1])}, {int(int(m.group(2)) * self.image_size[0] / qwen3_vl_image_size[0])}>',
                subgoal
            )
        elif replacement == "bbox":
            response = re.sub(
                r'<\|box_start\|>\((\d+),(\d+)\)<\|box_end\|>',
                '<bbox>',
                subgoal
            )
        else:
            raise ValueError(f"Invalid replacement type: {replacement}")
        
        if return_bbox:
            return response, bbox
        return response
    
    def _parse_subgoal_for_vla(self, subgoal: str) -> str:
        """Parse subgoal and replace box patterns with scaled coordinates for VLA."""
        return self._parse_box_patterns(subgoal, replacement="scaled_coords", return_bbox=False)
    
    def _parse_grounded_subgoal(self, subgoal) -> tuple:
        """Preprocess grounded subgoal by replacing box patterns with <bbox> and extracting bbox coordinates."""
        return self._parse_box_patterns(subgoal, replacement="bbox", return_bbox=True)
    
    def start_new_episode(self, save_dir: str, video_query: List[np.ndarray]| None, task_goal: str = None) -> dict:
        self.save_dir = save_dir
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        os.makedirs(save_dir, exist_ok=True)
        
        ep_name = os.path.basename(save_dir)
        self.save_json_path = os.path.join(os.path.dirname(save_dir), f"{ep_name}_QwenVL_log.jsonl")

        
        if video_query is not None and len(video_query) > 0:
            imageio.mimsave(os.path.join(self.save_dir, "step_0_video.mp4"), video_query, fps=30)
            self.video_path = os.path.join(self.save_dir, "step_0_video.mp4")
        else:
            self.video_path = None
        self.task_goal = task_goal
        self.conversation_history = []
        self.total_images = []
        self.subgoals = []
        self.history_simple_subgoals = []
        self.history_grounded_subgoals = []
        self.history_grounded_bboxes = []
        self.last_response = None
        self.last_inference_latency_sec: float | None = None

        self.high_level_call_index = 0
        self.task_name = None
        self.episode_id = None
        self.last_request_audit = {}

    def mutable_state_snapshot(self) -> dict[str, int]:
        """Return deterministic sizes for Qwen episode-derived state."""
        return {
            "memory_bank_size": 0,
            "candidate_event_count": 0,
            "recent_buffer_size": len(getattr(self, "total_images", [])),
            "subgoal_history_size": len(getattr(self, "subgoals", []))
            + len(getattr(self, "history_simple_subgoals", []))
            + len(getattr(self, "history_grounded_subgoals", [])),
        }

    def reset_episode_state(self) -> dict[str, int]:
        """Clear all episode-derived Qwen state without touching immutable weights."""
        self.save_dir = ""
        self.save_json_path = ""
        self.video_path = None
        self.task_goal = None
        self.conversation_history = []
        self.total_images = []
        self.subgoals = []
        self.history_simple_subgoals = []
        self.history_grounded_subgoals = []
        self.history_grounded_bboxes = []
        self.last_response = None
        self.last_inference_latency_sec = None
        self.high_level_call_index = 0
        self.task_name = None
        self.episode_id = None
        self.last_request_audit = {}
        return self.mutable_state_snapshot()

    def set_episode_context(self, task_name: str, episode_id: int) -> None:
        self.task_name = task_name
        self.episode_id = episode_id

    @staticmethod
    def _response_token_count(response: str) -> int:
        return len(response.split())

    def _append_high_level_log(self, record: dict[str, Any]) -> None:
        if self.high_level_log_path is None:
            return
        self.high_level_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.high_level_log_path.open("a", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")

    def _wrap_history_subgoals(self, subgoals) -> str:
        return "; ".join([f"{i+1}. {subgoal}" for i, subgoal in enumerate(subgoals)])
    
    def update_history_subgoals(self, subgoal: str):
        if self.subgoal_type == "simple_subgoal":
            if self.history_simple_subgoals:
                if self.history_simple_subgoals[-1] != subgoal:
                    self.history_simple_subgoals.append(subgoal)
            else:
                self.history_simple_subgoals.append(subgoal)
        else:
            assistant_prompt, bbox = self._parse_grounded_subgoal(subgoal)
            if self.history_grounded_subgoals:
                if self.history_grounded_subgoals[-1] != assistant_prompt:
                    self.history_grounded_subgoals.append(assistant_prompt)
                    self.history_grounded_bboxes.extend(bbox)
            else:
                self.history_grounded_subgoals.append(assistant_prompt)
                self.history_grounded_bboxes.extend(bbox)
    
    def prepare_infer_request(self, image_query: np.ndarray, step_idx: int):
        image_write_started = time.perf_counter_ns()
        image_path = os.path.join(self.save_dir, f"step_{step_idx}_image.png")
        write_trace = (
            self.performance_trace.span(
                "episode.mem_execution_frame_write",
                action_step=step_idx,
                metadata={"model_type": "qwenvl", "image_path": image_path},
            )
            if self.performance_trace is not None
            else nullcontext()
        )
        with write_trace:
            imageio.imwrite(image_path, image_query)
        image_writing_sec = (
            time.perf_counter_ns() - image_write_started
        ) / 1_000_000_000

        request_started = time.perf_counter_ns()
        request_trace = (
            self.performance_trace.span(
                "episode.qwen_request_build",
                action_step=step_idx,
                metadata={"model_type": "qwenvl", "image_count": 1},
            )
            if self.performance_trace is not None
            else nullcontext()
        )
        with request_trace:
            video_prefix = "<video>" if self.video_path else ""
            if self.subgoal_type == "simple_subgoal":
                if not self.history_simple_subgoals:
                    user_prompt = (
                        f"{video_prefix}The task goal is: {self.task_goal}\n"
                        "This is the initial turn for prediction\n<image>What's the next "
                        "language subgoal based on current observation?"
                    )
                else:
                    user_prompt = (
                        f"{video_prefix}The task goal is: {self.task_goal}\nThe history "
                        "of previous predicted language subgoals are: "
                        f"{self._wrap_history_subgoals(self.history_simple_subgoals)}\n"
                        "<image>What's the next language subgoal based on current observation?"
                    )
            elif not self.history_grounded_subgoals:
                user_prompt = (
                    f"{video_prefix}The task goal is: {self.task_goal}\n"
                    "This is the initial turn for prediction\n<image>What's the next "
                    "grounded language subgoal based on current observation?"
                )
            else:
                user_prompt = (
                    f"{video_prefix}The task goal is: {self.task_goal}\nThe history "
                    "of previous predicted grounded language subgoals are: "
                    f"{self._wrap_history_subgoals(self.history_grounded_subgoals)}\n"
                    "<image>What's the next grounded language subgoal based on current observation?"
                )

            infer_request_dict = {
                "messages": [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "images": [image_path],
            }
            if self.video_path is not None:
                infer_request_dict["videos"] = [self.video_path]
            if self.subgoal_type == "grounded_subgoal":
                infer_request_dict["objects"] = {
                    "ref": [],
                    "bbox": self.history_grounded_bboxes,
                }

            print("\n\n")
            pprint.pprint(infer_request_dict)
            with open(self.save_json_path, "a", encoding="utf-8") as handle:
                json.dump(infer_request_dict, handle)
                handle.write("\n")
            infer_request = InferRequest(**infer_request_dict)

        request_build_sec = (
            time.perf_counter_ns() - request_started
        ) / 1_000_000_000
        self.last_request_audit = {
            "image_count": 1,
            "memory_image_count": 0,
            "recent_image_count": 1,
            "image_paths": [image_path],
            "prompt_chars": len(user_prompt),
            "image_writing_sec": image_writing_sec,
            "request_build_sec": request_build_sec,
        }
        return infer_request

    def call(self, image_query: np.ndarray, step_idx: int, keep_period: int = 0) -> str:
        call_index = self.high_level_call_index
        reused = step_idx <= keep_period and self.last_response is not None
        request_audit: dict[str, Any] = {}
        qwen_infer_sec = 0.0
        if reused:
            response = self.last_response
        else:
            infer_request = self.prepare_infer_request(image_query, step_idx)
            request_audit = dict(self.last_request_audit)
            infer_started = time.perf_counter_ns()
            infer_trace = (
                self.performance_trace.span(
                    "episode.qwen_infer",
                    action_step=step_idx,
                    metadata={
                        "model_type": "qwenvl",
                        "image_count": request_audit.get("image_count", 1),
                    },
                )
                if self.performance_trace is not None
                else nullcontext()
            )
            with infer_trace:
                infer_response = self.engine.infer(
                    [infer_request],
                    request_config=RequestConfig(max_tokens=128, temperature=0),
                )
                response = infer_response[0].choices[0].message.content
            qwen_infer_sec = (
                time.perf_counter_ns() - infer_started
            ) / 1_000_000_000
        self.last_inference_latency_sec = qwen_infer_sec if not reused else None

        print("Response: ", response)
        parse_started = time.perf_counter_ns()
        parse_trace = (
            self.performance_trace.span(
                "episode.qwen_parse_and_memory_update",
                action_step=step_idx,
                metadata={"model_type": "qwenvl", "reused_response": reused},
            )
            if self.performance_trace is not None
            else nullcontext()
        )
        with parse_trace:
            self.last_response = response
            self.update_history_subgoals(response)
            parsed_response = self._parse_subgoal_for_vla(response)
        parse_sec = (time.perf_counter_ns() - parse_started) / 1_000_000_000

        self._append_high_level_log(
            {
                "schema_version": 2,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "model_type": "qwenvl",
                "task": self.task_name,
                "episode_id": self.episode_id,
                "action_step": step_idx,
                "action_timestep": step_idx,
                "call_index": call_index,
                "high_level_call_index": call_index,
                "call_label": "cold" if call_index == 0 else "warm",
                "keep_period": keep_period,
                "reused_last_response": reused,
                "qwen_inference_executed": not reused,
                "image_count": request_audit.get("image_count", 0),
                "total_image_count": request_audit.get("image_count", 0),
                "memory_image_count": request_audit.get("memory_image_count", 0),
                "recent_image_count": request_audit.get("recent_image_count", 0),
                "image_paths": request_audit.get("image_paths", []),
                "image_indices_in_prompt_order": [step_idx] if request_audit else [],
                "prompt_chars": request_audit.get("prompt_chars", 0),
                "response_chars": len(response),
                "response_token_count_approx": self._response_token_count(response),
                "raw_response_character_count": len(response),
                "raw_response_token_count": self._response_token_count(response),
                "raw_response": response,
                "image_writing_sec": request_audit.get("image_writing_sec", 0.0),
                "request_build_sec": request_audit.get("request_build_sec", 0.0),
                "request_construction_sec": request_audit.get("request_build_sec", 0.0),
                "qwen_infer_sec": qwen_infer_sec,
                "engine_infer_sec": qwen_infer_sec,
                "parse_and_memory_update_sec": parse_sec,
                "response_parsing_sec": parse_sec,
                "gpu_device": self.gpu_device,
                "attention_implementation": self.attn_impl,
                "parse_status": "ok",
                "fallback_used": False,
                "fallback_path": None,
            }
        )
        self.high_level_call_index += 1
        return parsed_response
