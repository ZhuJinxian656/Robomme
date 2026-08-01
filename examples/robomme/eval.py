import dataclasses
import json
import os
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

    def eval_each_episode(
        self,
        env_runner: EnvRunner,
        subgoal_predictor: SubgoalPredictorBase,
        video_save_dir: Path,
    ) -> str:
        episode_start_perf_ns = time.perf_counter_ns()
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

        img, wrist_img, robot_state = epstate.get_current_obs()
        prompt = task_goal
        success_flag = "unknown"
        subgoal = None
        last_subgoal = None

        while True:
            subgoal_predictor.step(epstate)

            if not epstate.action_plan:
                if epstate.count % self.args.subgoal_keep_period == 0 or last_subgoal is None:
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

            if epstate.count >= self.action_limit:
                success_flag = "timeout"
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
                break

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
