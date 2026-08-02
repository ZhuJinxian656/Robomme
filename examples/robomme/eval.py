import dataclasses
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from openpi_client import websocket_client_policy as _websocket_client_policy
from utils import (
    pack_buffer,
    check_args,
    TASK_NAME_LIST,
    TASK_WITH_VIDEO_DEMO,
    SUBGOAL_TYPES,
    EpisodeState,
)
from utils import RolloutRecorder
from env_runner import EnvRunner
from evaluation_controls import effective_action_limit, low_level_call_label, resolve_episode_ids
from subgoal_predictor import build_subgoal_predictor, SubgoalPredictorBase
from in_episode_protocol import (
    EpisodeProtocolError,
    ExperienceRecorder,
    append_jsonl,
    array_sha256,
    build_initialization_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from research.memer_repro.performance_trace import PerformanceTrace

# qwen3-vl environment variables
os.environ['IMAGE_MAX_TOKEN_NUM'] = '256'
os.environ['VIDEO_MAX_TOKEN_NUM'] = '64'
os.environ['FPS_MAX_FRAMES'] = '10'



@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8011

    obs_horizon: int = 16
    max_steps: int = 1300
    save_dir: str = "runs/evaluation"
    overwrite: bool = False

    step_budget_semantics: str = "released"
    use_history: bool = True
    policy_name: str = "dummy_test"
    model_seed: int = 42
    model_ckpt_id: int = 80000

    # task control
    re_eval_tasks: str = "" # tasks split by comma
    only_tasks: str = "" # tasks split by comma
    exclude_tasks: str = "" # tasks split by comma
    max_episodes_per_task: Optional[int] = None
    episode_ids: str = ""  # explicit comma-separated episode IDs

    # VLM subgoal predictor
    use_oracle: bool = False
    use_qwenvl: bool = False
    use_memer: bool = False
    use_gemini: bool = False
    subgoal_type: Optional[str] = None  # [simple_subgoal, grounded_subgoal]
    gemini_model_name: str = "gemini-2.5-pro"
    qwenvl_simpleSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/simple_subgoal/checkpoint-1400"
    qwenvl_groundSG_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200"
    memer_adapter_path: str = "runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300"
    qwen_base_model_path: str = "Qwen/Qwen3-VL-4B-Instruct"
    qwen_attn_impl: str = "flash_attention_2"
    memer_implementation: str = "robomme_exact"
    keep_memer_artifacts: bool = False
    fail_on_memer_parse_error: bool = False
    per_high_level_call_log: str = ""
    memer_read_mode: str = "released_full"
    memer_intervention_seed: int = 0
    memer_latest_k: int = 4
    memer_matched_age_exclusion_window: int = 8
    memer_selected_event_drop_frame_id: str = ""
    artifact_read_audit_log: str = ""
    initialization_audit_log: str = ""
    reset_audit_log: str = ""
    experience_record_root: str = ""
    source_commit: str = ""
    checkpoint_revisions_json: str = "{}"
    run_manifest_path: str = ""
    diagnostic_only: bool = False
    per_episode_log: str = ""
    render_backend: str = ""  # unset keeps ManiSkill's default renderer
    subgoal_keep_period: int = 1 # ever subgoal should be kept for this many steps
    # this can accelerate the evaluation process for symbolic memory
    timing_events_log: str = ""
    run_id: str = ""
    method_name: str = ""
    gpu_device: str = ""
    qwen_model_reused: bool = False
    low_level_server_already_warm: bool = False
    # In our experiments, we just set this to 1



class EpisodeEvaluator:
    def __init__(self, args: Args, save_dir: Path, performance_trace: PerformanceTrace):
        self.args = args
        self.save_dir = save_dir
        self.performance_trace = performance_trace
        self.action_limit = effective_action_limit(args.max_steps, args.step_budget_semantics)
        self.low_level_infer_call_index = 0
        self.experience_recorder: ExperienceRecorder | None = None
        self._chunk_observation_before_hash: str | None = None
        self._chunk_robot_state_before: np.ndarray | None = None

    def _condition_name(self) -> str:
        if self.args.use_memer:
            return self.args.memer_read_mode
        if self.args.use_qwenvl:
            return "qwen_groundsg"
        if self.args.use_oracle:
            return "oracle_groundsg"
        return self.args.method_name or self.args.policy_name

    def _checkpoint_revisions(self) -> dict:
        try:
            value = json.loads(self.args.checkpoint_revisions_json)
        except json.JSONDecodeError as exc:
            raise EpisodeProtocolError("checkpoint_revisions_json must be valid JSON") from exc
        if not isinstance(value, dict):
            raise EpisodeProtocolError("checkpoint_revisions_json must decode to an object")
        return value

    @staticmethod
    def _frame_ids(task: str, episode_id: int, indices) -> list[str]:
        return [f"{task}:ep{episode_id}:t{int(index)}" for index in indices]

    @staticmethod
    def _oracle_annotations(env_runner: EnvRunner) -> dict:
        info = getattr(env_runner, "info", {}) or {}
        simple = info.get("simple_subgoal_online")
        grounded = info.get("grounded_subgoal_online")
        return {
            "oracle_object_state_before": None,
            "oracle_task_progress_before": None,
            "oracle_simple_subgoal_before": simple,
            "oracle_grounded_subgoal_before": grounded,
            "annotation_status": "partial" if simple is not None or grounded is not None else "unavailable",
        }

    def _record_initialization_audit(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        epstate: EpisodeState,
    ) -> None:
        snapshot = subgoal_predictor.mutable_state_snapshot()
        empty_fields = (
            "memory_bank_size",
            "candidate_event_count",
            "recent_buffer_size",
            "subgoal_history_size",
        )
        nonempty = {name: snapshot.get(name) for name in empty_fields if snapshot.get(name, 0) != 0}
        if nonempty:
            raise EpisodeProtocolError(f"episode did not start with empty policy memory: {nonempty}")
        if not self.args.initialization_audit_log:
            return
        cache_status = "unobservable" if self.args.use_memer or self.args.use_qwenvl else "not_applicable"
        audit = build_initialization_audit(
            task=env_runner.env_id,
            episode_id=env_runner.episode_id,
            seed=self.args.model_seed,
            policy_condition=self._condition_name(),
            memory_bank_size=snapshot.get("memory_bank_size", 0),
            candidate_event_count=snapshot.get("candidate_event_count", 0),
            recent_buffer_size=snapshot.get("recent_buffer_size", 0),
            subgoal_history_size=snapshot.get("subgoal_history_size", 0),
            recurrent_state_reset_status="not_applicable",
            fast_weight_reset_status="not_applicable",
            vlm_cache_reset_status=cache_status,
            intervention_rng_initialization={
                "base_seed": self.args.memer_intervention_seed,
                "call_index": 0,
                "condition": self._condition_name(),
            },
            first_valid_frame_id=f"{env_runner.env_id}:ep{env_runner.episode_id}:t0",
            simulator_reset_identifier=f"{env_runner.env_id}:ep{env_runner.episode_id}:reset",
            policy_checkpoint_revision=self._checkpoint_revisions(),
            low_level_policy_reset_status="verified_reset",
        )
        audit["source_commit"] = self.args.source_commit
        audit["run_manifest_path"] = self.args.run_manifest_path
        audit["phase"] = "episode_initialization"
        audit["initial_observation_count"] = len(epstate.image_buffer)
        append_jsonl(self.args.initialization_audit_log, audit)

    def _start_experience_recorder(self, env_runner: EnvRunner) -> None:
        self.experience_recorder = None
        if not self.args.experience_record_root:
            return
        output_dir = (
            Path(self.args.experience_record_root)
            / env_runner.env_id
            / str(env_runner.episode_id)
            / self._condition_name()
        )
        self.experience_recorder = ExperienceRecorder(
            output_dir,
            task=env_runner.env_id,
            episode_id=env_runner.episode_id,
            seed=self.args.model_seed,
            method=self.args.method_name,
            condition=self._condition_name(),
            source_commit=self.args.source_commit,
            checkpoint_revisions=self._checkpoint_revisions(),
            run_manifest_path=self.args.run_manifest_path,
            diagnostic_only=self.args.diagnostic_only,
        )

    def _policy_visible(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        timestep: int,
        task_instruction: str,
    ) -> dict:
        api = getattr(subgoal_predictor, "api", None)
        request = dict(getattr(api, "last_request_audit", {}) or {})
        intervention = dict(getattr(api, "last_intervention_audit", {}) or {})
        available = intervention.get(
            "released_selected_memory_indices",
            sorted(getattr(api, "key_frame_paths", {}).keys()),
        )
        visible = intervention.get("visible_memory_indices", [])
        recent = request.get("recent_indices", [])
        observation_paths = []
        execution_paths = getattr(api, "execution_frame_paths", [])
        if execution_paths:
            observation_paths = [execution_paths[-1]]
        return {
            "observation_before_paths": observation_paths,
            "observation_before_ids": [f"{env_runner.env_id}:ep{env_runner.episode_id}:t{timestep}"],
            "available_current_episode_memory_ids": self._frame_ids(
                env_runner.env_id, env_runner.episode_id, available
            ),
            "visible_memory_ids": self._frame_ids(
                env_runner.env_id, env_runner.episode_id, visible
            ),
            "recent_frame_ids": self._frame_ids(
                env_runner.env_id, env_runner.episode_id, recent
            ),
            "task_instruction": task_instruction,
        }

    @staticmethod
    def _high_level_output(
        subgoal_predictor: SubgoalPredictorBase,
        subgoal: Optional[str],
        inference_executed: bool,
    ) -> dict:
        api = getattr(subgoal_predictor, "api", None)
        raw = getattr(api, "last_response", None)
        coordinates = []
        if subgoal:
            coordinates = [
                [int(left), int(right)]
                for left, right in re.findall(r"<(\d+),\s*(\d+)>", subgoal)
            ]
        return {
            "raw_vlm_output": raw,
            "parsed_semantic_subgoal": subgoal,
            "canonical_task_stage": (
                " ".join(re.sub(r"<\d+,\s*\d+>", "<point>", subgoal.lower()).split())
                if subgoal
                else None
            ),
            "grounding_object_identity": None,
            "grounding_coordinates": coordinates,
            "parser_status": "success" if subgoal is not None else "unavailable",
            "fallback_status": None,
            "inference_executed": inference_executed,
            "inference_latency_sec": (
                getattr(api, "last_inference_latency_sec", None) if inference_executed else None
            ),
        }

    def _start_experience_chunk(
        self,
        *,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        epstate: EpisodeState,
        task_instruction: str,
        subgoal: Optional[str],
        action_chunk,
        img: np.ndarray,
        robot_state: np.ndarray,
        inference_executed: bool,
    ) -> None:
        if self.experience_recorder is None:
            return
        api = getattr(subgoal_predictor, "api", None)
        high_level_call_index = max(int(getattr(api, "high_level_call_index", 1)) - 1, 0)
        observation_dir = self.experience_recorder.output_dir / "observations"
        observation_dir.mkdir(parents=True, exist_ok=True)
        observation_path = observation_dir / f"chunk_{len(self.experience_recorder.records):04d}_before.npz"
        np.savez_compressed(
            observation_path,
            images=np.asarray(epstate.image_buffer),
            wrist_images=np.asarray(epstate.wrist_image_buffer),
            robot_states=np.asarray(epstate.state_buffer),
            current_image=np.asarray(img),
            current_wrist_image=np.asarray(epstate.wrist_image_buffer[-1]),
            current_robot_state=np.asarray(robot_state),
            exec_start_idx=np.asarray(epstate.exec_start_idx, dtype=np.int64),
        )
        policy_visible = self._policy_visible(
            env_runner, subgoal_predictor, epstate.count, task_instruction
        )
        policy_visible["observation_before_paths"] = [str(observation_path)]
        self.experience_recorder.start_chunk(
            high_level_call_index=high_level_call_index,
            simulator_timestep_before=epstate.count,
            policy_visible=policy_visible,
            evaluator_only=self._oracle_annotations(env_runner),
            high_level_output=self._high_level_output(
                subgoal_predictor, subgoal, inference_executed
            ),
            predicted_action_chunk=action_chunk,
        )
        self._chunk_observation_before_hash = array_sha256(img)
        self._chunk_robot_state_before = np.asarray(robot_state).copy()

    def _finish_experience_chunk(
        self,
        *,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        obs,
        status: str,
        reason: str | None,
    ) -> None:
        if self.experience_recorder is None or self.experience_recorder.active is None:
            return
        img_after, _, robot_after = obs
        visible_delta = None
        if img_after is not None and self._chunk_observation_before_hash is not None:
            visible_delta = {
                "front_image_changed": array_sha256(img_after) != self._chunk_observation_before_hash,
                "robot_state_l2": (
                    float(np.linalg.norm(np.asarray(robot_after) - self._chunk_robot_state_before))
                    if robot_after is not None and self._chunk_robot_state_before is not None
                    else None
                ),
            }
        observation_dir = self.experience_recorder.output_dir / "observations"
        observation_dir.mkdir(parents=True, exist_ok=True)
        after_path = observation_dir / f"chunk_{len(self.experience_recorder.records):04d}_after.npz"
        np.savez_compressed(
            after_path,
            image=np.asarray(img_after) if img_after is not None else np.asarray([]),
            wrist_image=np.asarray(obs[1]) if obs[1] is not None else np.asarray([]),
            robot_state=np.asarray(robot_after) if robot_after is not None else np.asarray([]),
        )
        consequence = {
            "observation_after_paths": [str(after_path)],
            "observation_after_ids": [
                f"{env_runner.env_id}:ep{env_runner.episode_id}:t{epstate.count}"
            ],
            "oracle_object_state_after": None,
            "oracle_task_progress_after": None,
            "visible_state_delta": visible_delta,
            "task_progress_delta": None,
            "success_signal": status == "success",
            "failure_signal": status in ("fail", "error"),
            "termination_status": status,
        }
        self.experience_recorder.finish_chunk(
            simulator_timestep_after=epstate.count,
            early_chunk_termination_reason=reason,
            consequence=consequence,
        )
        self._chunk_observation_before_hash = None
        self._chunk_robot_state_before = None

    def _validate_experience_records(self) -> None:
        if self.experience_recorder is not None:
            self.experience_recorder.validate_and_write_summary()

    def reset_episode_state(
        self,
        subgoal_predictor: SubgoalPredictorBase,
        *,
        task: str,
        episode_id: int,
        exit_path: str,
    ) -> None:
        snapshot = subgoal_predictor.reset_episode_state()
        not_empty = {key: value for key, value in snapshot.items() if value != 0}
        record = {
            "schema_version": 1,
            "phase": "episode_exit_reset",
            "task": task,
            "episode_id": episode_id,
            "policy_condition": self._condition_name(),
            "source_commit": self.args.source_commit,
            "run_manifest_path": self.args.run_manifest_path,
            "exit_path": exit_path,
            "reset_status": "verified_reset" if not not_empty else "unobservable",
            "mutable_state_after_reset": snapshot,
            "empty_after_reset": not not_empty,
        }
        if self.args.reset_audit_log:
            append_jsonl(self.args.reset_audit_log, record)
        if not_empty:
            raise EpisodeProtocolError(f"policy mutable state remained after reset: {not_empty}")

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        video_save_dir: Path,
    ) -> str:
        episode_start_perf_ns = time.perf_counter_ns()
        self.low_level_infer_call_index = 0
        with self.performance_trace.span(
            "episode.initialization",
            task=env_runner.env_id,
            episode_id=env_runner.episode_id,
        ):
            client = _websocket_client_policy.MMEVLAWebsocketClientPolicy(
                self.args.host, self.args.port
            )
            resp = client.reset()
            while not resp.get("reset_finished", False):
                time.sleep(0.1)

            epstate = EpisodeState()
            task_goal, recorder = self.init_episode(env_runner, epstate, video_save_dir)
            subgoal_predictor.start_episode(epstate, env_runner)
            self._record_initialization_audit(env_runner, subgoal_predictor, epstate)
            self._start_experience_recorder(env_runner)

        img, wrist_img, robot_state = epstate.get_current_obs()
        prompt = task_goal
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                inference_executed = (
                    epstate.count % self.args.subgoal_keep_period == 0 or last_subgoal is None
                )
                if inference_executed:
                    subgoal, has_api_error = subgoal_predictor.get_subgoal(
                        epstate.count,
                        subgoal,
                        last_subgoal,
                    )
                else:
                    subgoal = last_subgoal
                    has_api_error = False

                if has_api_error:
                    break

                action_chunk = self.get_action_chunk(
                    client,
                    epstate,
                    img,
                    wrist_img,
                    robot_state,
                    prompt,
                    subgoal,
                    exec_horizon=self.args.obs_horizon,
                )

                self._start_experience_chunk(
                    env_runner=env_runner,
                    subgoal_predictor=subgoal_predictor,
                    epstate=epstate,
                    task_instruction=prompt,
                    subgoal=subgoal,
                    action_chunk=action_chunk,
                    img=img,
                    robot_state=robot_state,
                    inference_executed=inference_executed,
                )
                epstate.action_plan.extend(action_chunk)
                epstate.clear_buffers()
                last_subgoal = subgoal

            action = epstate.action_plan.popleft()
            with self.performance_trace.span(
                "episode.env_step_and_render",
                action_step=epstate.count,
                metadata={"action_plan_remaining": len(epstate.action_plan)},
            ) as env_span:
                obs, stop_flag, success_flag = env_runner.step(action)
                env_span.metadata.update(
                    {"stop_flag": bool(stop_flag), "outcome": success_flag}
                )
            epstate.count += 1
            if self.experience_recorder is not None:
                self.experience_recorder.append_executed_action(action)

            if epstate.count >= self.action_limit:
                success_flag = "timeout"
                self._finish_experience_chunk(
                    env_runner=env_runner,
                    epstate=epstate,
                    obs=obs,
                    status=success_flag,
                    reason="timeout",
                )
                break

            img, wrist_img, robot_state = obs
            with self.performance_trace.span(
                "episode.observation_copy_and_record",
                action_step=epstate.count - 1,
            ):
                epstate.add_observation(img, wrist_img, robot_state)
                recorder.record(
                    image=img.copy(),
                    wrist_image=wrist_img.copy(),
                    state=robot_state.copy(),
                    action=action.copy(),
                    subgoal=subgoal,
                )

            if stop_flag:
                self._finish_experience_chunk(
                    env_runner=env_runner,
                    epstate=epstate,
                    obs=obs,
                    status=success_flag,
                    reason=success_flag,
                )
                break
            if not epstate.action_plan:
                self._finish_experience_chunk(
                    env_runner=env_runner,
                    epstate=epstate,
                    obs=obs,
                    status="chunk_complete",
                    reason=None,
                )

        self._validate_experience_records()
        if success_flag == "unknown":
            duration_sec = (
                time.perf_counter_ns() - episode_start_perf_ns
            ) / 1_000_000_000
            self.record_episode_diagnostic(
                env_runner,
                epstate.count,
                success_flag,
                wall_clock_duration_sec=duration_sec,
            )
            return "unknown"

        video_filename = (
            f"{env_runner.env_id}_ep{env_runner.episode_id}_{success_flag}_"
            f"{task_goal}_{env_runner.difficulty}.mp4"
        )
        video_path = video_save_dir / video_filename
        with self.performance_trace.span(
            "episode.video_encode",
            action_step=epstate.count,
            metadata={"video_path": str(video_path)},
        ) as video_span:
            recorder.save_video(video_filename)
            if video_path.is_file():
                video_span.metadata["bytes"] = video_path.stat().st_size

        with self.performance_trace.span(
            "episode.cleanup",
            action_step=epstate.count,
        ):
            subgoal_predictor.end_episode(epstate, success_flag)
        duration_sec = (
            time.perf_counter_ns() - episode_start_perf_ns
        ) / 1_000_000_000
        self.record_episode_diagnostic(
            env_runner,
            epstate.count,
            success_flag,
            wall_clock_duration_sec=duration_sec,
            video_path=video_path,
        )
        return success_flag

    def record_episode_diagnostic(
        self,
        env_runner: EnvRunner,
        action_count: int,
        status: str,
        *,
        wall_clock_duration_sec: float,
        video_path: Path | None = None,
    ) -> None:
        if not self.args.per_episode_log:
            return
        path = Path(self.args.per_episode_log).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": 2,
            "timestamp_unix": time.time(),
            "training_performed": False,
            "benchmark_reproduced": False,
            "task": env_runner.env_id,
            "episode_id": env_runner.episode_id,
            "seed": self.args.model_seed,
            "method": self.args.method_name,
            "memer_read_mode": self.args.memer_read_mode if self.args.use_memer else None,
            "requested_max_steps": self.args.max_steps,
            "effective_action_limit": self.action_limit,
            "step_budget_semantics": self.args.step_budget_semantics,
            "actual_action_count": action_count,
            "action_count": action_count,
            "status": status,
            "wall_clock_duration_sec": wall_clock_duration_sec,
            "video_path": str(video_path) if video_path else None,
        }
        with path.open("a", encoding="utf-8") as handle:
            json.dump(record, handle, sort_keys=True)
            handle.write("\n")

    def init_episode(
        self,
        env_runner: EnvRunner,
        epstate: EpisodeState,
        video_save_dir: Path,
    ) -> Tuple[str, RolloutRecorder]:
        pre_traj = env_runner.get_init_obs()
        task_goal = pre_traj["task_goal"]

        recorder = RolloutRecorder(video_save_dir, task_goal, fps=30)

        print(f"task_goal: {task_goal}")

        epstate.image_buffer.extend(pre_traj["images"])
        epstate.wrist_image_buffer.extend(pre_traj["wrist_images"])
        epstate.state_buffer.extend(pre_traj["states"])

        for i in range(len(pre_traj["images"])):
            recorder.record(
                image=pre_traj["images"][i].copy(),
                wrist_image=pre_traj["wrist_images"][i].copy(),
                state=pre_traj["states"][i].copy(),
                is_video_demo=env_runner.env_id in TASK_WITH_VIDEO_DEMO and i < len(pre_traj["images"]) - 1,
                subgoal=None if self.args.subgoal_type is None else "[initializing...]",
            )

        epstate.exec_start_idx = len(epstate.image_buffer) - 1
        print(f"exec_start_idx: {epstate.exec_start_idx}")
        return task_goal, recorder

    def get_action_chunk(
        self,
        client,
        state: EpisodeState,
        img: np.ndarray,
        wrist_img: np.ndarray,
        robot_state: np.ndarray,
        prompt: str,
        subgoal: Optional[str],
        exec_horizon: int,
    ) -> list:
        history_buffer_size = len(state.image_buffer)
        if self.args.use_history:
            with self.performance_trace.span(
                "episode.low_level_add_buffer",
                action_step=state.count,
                metadata={
                    "observation_history_buffer_size": history_buffer_size,
                    "exec_start_idx": state.exec_start_idx,
                },
            ) as buffer_span:
                resp = client.add_buffer(
                    pack_buffer(
                        state.image_buffer,
                        state.state_buffer,
                        state.exec_start_idx,
                    )
                )
                poll_count = 0
                while not resp.get("add_buffer_finished", False):
                    poll_count += 1
                    time.sleep(0.1)
                buffer_span.metadata["poll_count"] = poll_count

        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": robot_state,
            "prompt": prompt,
        }

        if subgoal is not None:
            element["simple_subgoal"] = subgoal
            element["grounded_subgoal"] = subgoal

        call_label = low_level_call_label(
            self.low_level_infer_call_index,
            self.args.low_level_server_already_warm,
        )
        with self.performance_trace.span(
            "episode.low_level_infer",
            action_step=state.count,
            metadata={
                "call_label": call_label,
                "low_level_call_index": self.low_level_infer_call_index,
                "observation_history_buffer_size": history_buffer_size,
            },
        ) as infer_span:
            action_chunk = client.infer(element)["actions"]
            executed_chunk = action_chunk[:exec_horizon]
            infer_span.metadata.update(
                {
                    "action_chunk_length_returned": len(action_chunk),
                    "executed_chunk_length": len(executed_chunk),
                }
            )
        self.low_level_infer_call_index += 1
        return executed_chunk


def setup_save_directory(args: Args) -> Path:
    """Set up and validate save directories."""
    save_dir = (
        Path(args.save_dir)
        / args.policy_name
        / f"ckpt{args.model_ckpt_id}"
        / f"seed{args.model_seed}"
    )

    if args.subgoal_type in SUBGOAL_TYPES:
        if args.use_gemini:
            save_dir = save_dir / "gemini"
        elif args.use_qwenvl:
            save_dir = save_dir / "qwenvl"
        elif args.use_memer:
            save_dir = save_dir / "memer"
        else:
            save_dir = save_dir / "oracle"

    if save_dir.exists():
        if args.overwrite:
            shutil.rmtree(save_dir)
            print(f"we will overwrite the evaluation at {save_dir}")
        else:
            print("we will resume the evaluation")

    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def setup_log_dict(save_dir: Path, args: Args) -> dict:
    if os.path.exists(save_dir / "progress.json"):
        with open(save_dir / "progress.json", "r") as f:
            log_dict = json.load(f)

    elif os.path.exists(save_dir / "log.json"):
        with open(save_dir / "log.json", "r") as f:
            log_dict = json.load(f)
        log_dict.pop("success_rate", None)
        log_dict.pop("total_success_rate", None)
    else:
        log_dict = {}

    for task_name in log_dict:
        error_list = []
        for k, v in log_dict[task_name].items():
            if v == "error":
                error_list.append(k)
        for k in error_list:
            log_dict[task_name].pop(k)

    if args.re_eval_tasks:
        for task_name in args.re_eval_tasks.split(","):
            if task_name in log_dict:
                del log_dict[task_name]
                os.system(f"rm -f {save_dir / 'videos' / f'{task_name}_ep*.mp4'}")

    with open(save_dir / "progress.json", "w") as f:
        json.dump(log_dict, f, indent=2)

    return log_dict


def evaluate(args: Args):
    """Main evaluation function."""
    if not args.method_name:
        if args.use_memer:
            args.method_name = "memer"
        elif args.use_qwenvl:
            args.method_name = "qwenvl"
        elif args.use_oracle:
            args.method_name = "oracle"
        else:
            args.method_name = args.policy_name
    run_id = args.run_id or f"robomme-eval-{os.getpid()}"
    performance_trace = PerformanceTrace(
        args.timing_events_log or None,
        run_id=run_id,
        method=args.method_name,
        model_seed=args.model_seed,
    )
    args._performance_trace = performance_trace

    with performance_trace.span(
        "startup.total",
        metadata={
            "qwen_model_reused": args.qwen_model_reused,
            "low_level_server_already_warm": args.low_level_server_already_warm,
            "step_budget_semantics": args.step_budget_semantics,
        },
    ):
        check_args(args)
        save_dir = setup_save_directory(args)
        video_save_dir = save_dir / "videos"
        log_dict = setup_log_dict(save_dir, args)

        if args.only_tasks:
            task_names = args.only_tasks.split(",")
        else:
            task_names = TASK_NAME_LIST

        if args.exclude_tasks:
            task_names = [
                task_name
                for task_name in task_names
                if task_name not in args.exclude_tasks.split(",")
            ]
            for task in args.exclude_tasks.split(","):
                log_dict[task] = {str(i): False for i in range(50)}

        subgoal_predictor = build_subgoal_predictor(args, save_dir)
        evaluator = EpisodeEvaluator(args, save_dir, performance_trace)

    while not os.path.exists(save_dir / "log.json"):
        for task_name in task_names:
            if task_name not in log_dict:
                log_dict[task_name] = {}

            env_runner = EnvRunner(
                task_name,
                video_save_dir,
                max_steps=args.max_steps,
                render_backend=args.render_backend or None,
            )
            num_episodes = env_runner.num_episodes
            success_flag = "unknown"

            for episode_id in resolve_episode_ids(num_episodes, args):
                success_flag = "unknown"
                if str(episode_id) in log_dict[task_name]:
                    print(f"[robomme] episode {episode_id} already evaluated, skipping...")
                    continue

                with performance_trace.span(
                    "episode.total",
                    task=task_name,
                    episode_id=episode_id,
                    metadata={
                        "requested_max_steps": args.max_steps,
                        "effective_action_limit": effective_action_limit(
                            args.max_steps, args.step_budget_semantics
                        ),
                        "step_budget_semantics": args.step_budget_semantics,
                        "memer_read_mode": args.memer_read_mode if args.use_memer else None,
                    },
                ) as episode_span:
                    with performance_trace.span(
                        "episode.initialization",
                        task=task_name,
                        episode_id=episode_id,
                        metadata={"phase": "environment_make"},
                    ):
                        env_runner.make_env(episode_id)
                    print(
                        f"\n[robomme] env for task {task_name} episode "
                        f"{episode_id} setup finished"
                    )

                    try:
                        success_flag = evaluator.eval_each_episode(
                            env_runner, subgoal_predictor, video_save_dir
                        )
                        episode_span.metadata["status"] = success_flag
                        if success_flag == "unknown":
                            log_dict[task_name][episode_id] = "error"
                        else:
                            log_dict[task_name][episode_id] = success_flag == "success"
                    except Exception as exc:
                        print(f"Error evaluating episode {episode_id} for task {task_name}: {exc}")
                        episode_span.metadata["status"] = "error"
                        episode_span.metadata["exception"] = f"{type(exc).__name__}: {exc}"
                        log_dict[task_name][episode_id] = "error"
                    finally:
                        exit_path = (
                            "exception"
                            if log_dict[task_name].get(episode_id) == "error"
                            else success_flag
                        )
                        evaluator.reset_episode_state(
                            subgoal_predictor,
                            task=task_name,
                            episode_id=episode_id,
                            exit_path=exit_path,
                        )
                        with performance_trace.span(
                            "episode.env_cleanup",
                            task=task_name,
                            episode_id=episode_id,
                        ):
                            env_runner.close_env()

                with open(save_dir / "progress.json", "w") as f:
                    json.dump(log_dict, f, indent=2)

                if success_flag == "unknown":
                    print("API calling error, aborting...")
                    return

            del env_runner
            time.sleep(1)

        try:
            final_results = {}
            final_results["success_rate"] = {
                task_name: sum(log_dict[task_name].values()) / len(log_dict[task_name].values())
                for task_name in log_dict.keys()
            }
            final_results["total_success_rate"] = (
                sum(final_results["success_rate"].values()) / len(final_results["success_rate"].values())
            )
            with open(save_dir / "log.json", "w") as f:
                json.dump(final_results, f, indent=2)
        except Exception as exc:
            print(f"Error saving final results: {exc}")
            time.sleep(1)


if __name__ == "__main__":
    import tyro
    tyro.cli(evaluate)
