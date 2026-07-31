"""Run exactly one official RoboMME simulator episode.

This is an additive, bounded wrapper around the official modules in
``examples/robomme``.  It deliberately does not call ``eval.evaluate()``,
because that function iterates over every episode of every selected task.

Only Python's standard library is imported before argument parsing.  Therefore
``--help`` and argument-validation failures are safe on the CPU development
node and do not import the simulator, CUDA, JAX, or the policy client.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any


TASK_NAMES = (
    "BinFill",
    "StopCube",
    "PickXtimes",
    "SwingXtimes",
    "ButtonUnmask",
    "VideoUnmask",
    "VideoUnmaskSwap",
    "ButtonUnmaskSwap",
    "PickHighlight",
    "VideoRepick",
    "VideoPlaceButton",
    "VideoPlaceOrder",
    "MoveCube",
    "InsertPeg",
    "PatternLock",
    "RouteStick",
)
POLICY_NAME = "perceptual-framesamp-modul"
VALID_STATUSES = {"success", "fail", "timeout"}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one RoboMME task/episode through the official EnvRunner and "
            "EpisodeEvaluator APIs. This wrapper never invokes the upstream "
            "all-episode evaluate() loop."
        )
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--task", choices=TASK_NAMES, required=True)
    parser.add_argument("--episode-id", type=int, required=True)
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=1,
        help="Safety invariant; values other than 1 are rejected.",
    )
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--policy-name", default=POLICY_NAME)
    parser.add_argument("--model-ckpt-id", type=int, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume the same task/episode identity from progress.json. A "
            "completed run is validated and returned without another rollout."
        ),
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.max_episodes != 1:
        parser.error("--max-episodes must be exactly 1")
    if args.episode_id < 0:
        parser.error("--episode-id must be nonnegative")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in the range 1-65535")
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("--host must be 127.0.0.1 or localhost for the local policy server")
    if args.policy_name != POLICY_NAME:
        parser.error(f"--policy-name must be {POLICY_NAME!r}")
    if args.model_ckpt_id < 0:
        parser.error("--model-ckpt-id must be nonnegative")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if not args.save_dir.is_absolute():
        parser.error("--save-dir must be an absolute path on the persistent volume")
    if args.save_dir in {Path("/"), Path("/workspace"), Path("/workspace/zhujinxian")}:
        parser.error("--save-dir is too broad; use a unique run directory")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read valid JSON object from {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected a JSON object in {path}")
    return payload


def identity_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "task_name": args.task,
        "episode_id": args.episode_id,
        "model_seed": args.model_seed,
        "policy_name": args.policy_name,
        "model_ckpt_id": args.model_ckpt_id,
        "max_episodes": 1,
        "max_steps": args.max_steps,
    }


def validate_identity(
    recorded: object,
    expected: dict[str, Any],
    *,
    source: Path,
) -> None:
    if recorded != expected:
        raise RuntimeError(
            f"resume identity mismatch in {source}: expected {expected!r}, got {recorded!r}"
        )


def find_episode_videos(save_dir: Path) -> list[Path]:
    video_dir = save_dir / "videos"
    if not video_dir.exists():
        return []
    if not video_dir.is_dir():
        raise RuntimeError(f"video output path is not a directory: {video_dir}")
    return sorted(path for path in video_dir.glob("*.mp4") if path.is_file())


def validate_completed_artifacts(
    save_dir: Path,
    identity: dict[str, Any],
) -> dict[str, Any]:
    result_path = save_dir / "result.json"
    if not result_path.is_file() or result_path.stat().st_size == 0:
        raise RuntimeError(f"completed run is missing nonempty result.json: {result_path}")
    result = read_json_object(result_path)
    for key in ("task_name", "episode_id", "model_seed", "policy_name", "model_ckpt_id"):
        if result.get(key) != identity[key]:
            raise RuntimeError(
                f"result.json field {key!r} does not match the requested identity"
            )
    if result.get("status") not in VALID_STATUSES:
        raise RuntimeError("result.json status must be success, fail, or timeout")

    videos = find_episode_videos(save_dir)
    if len(videos) != 1:
        raise RuntimeError(f"expected exactly one episode video, found {len(videos)}")
    if videos[0].stat().st_size == 0:
        raise RuntimeError(f"episode video is empty: {videos[0]}")
    expected_relative_video = videos[0].relative_to(save_dir).as_posix()
    if result.get("video") != expected_relative_video:
        raise RuntimeError(
            "result.json video does not identify the single persisted episode video"
        )
    return result


def prepare_progress(
    args: argparse.Namespace,
    identity: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    save_dir = args.save_dir
    progress_path = save_dir / "progress.json"
    result_path = save_dir / "result.json"
    videos = find_episode_videos(save_dir)

    if args.resume:
        if not progress_path.is_file():
            raise RuntimeError(f"--resume requires progress.json: {progress_path}")
        progress = read_json_object(progress_path)
        validate_identity(progress.get("identity"), identity, source=progress_path)

        if result_path.exists():
            result = validate_completed_artifacts(save_dir, identity)
            progress.update(
                {
                    "state": "completed",
                    "status": result["status"],
                    "result_file": "result.json",
                    "video": result["video"],
                    "updated_at_utc": utc_now(),
                }
            )
            atomic_write_json(progress_path, progress)
            return progress, True

        if videos:
            raise RuntimeError(
                "resume found episode video(s) without result.json; refusing to "
                "overwrite or infer a possibly incomplete rollout"
            )
    else:
        if progress_path.exists() or result_path.exists() or videos:
            raise RuntimeError(
                "new run directory already contains progress/result/video artifacts; "
                "use --resume for the same identity or choose a new directory"
            )
        progress = {
            "schema_version": 1,
            "identity": identity,
            "created_at_utc": utc_now(),
            "attempts": 0,
        }

    progress["attempts"] = int(progress.get("attempts", 0)) + 1
    progress.update(
        {
            "state": "running",
            "status": None,
            "started_at_utc": utc_now(),
            "updated_at_utc": utc_now(),
        }
    )
    progress.pop("last_error", None)
    atomic_write_json(progress_path, progress)
    return progress, False


def load_official_eval_module() -> ModuleType:
    policy_repo = Path(__file__).resolve().parents[2]
    examples_dir = policy_repo / "examples" / "robomme"
    official_eval_path = examples_dir / "eval.py"
    if not official_eval_path.is_file():
        raise RuntimeError(f"official evaluator is missing: {official_eval_path}")

    sys.path.insert(0, str(examples_dir))
    module = importlib.import_module("eval")
    imported_path = Path(module.__file__).resolve()
    if imported_path != official_eval_path.resolve():
        raise RuntimeError(
            f"imported unexpected eval module: {imported_path}; expected {official_eval_path}"
        )
    return module


def execute_one_episode(
    official_eval: ModuleType,
    args: argparse.Namespace,
) -> tuple[str, Path]:
    official_args = official_eval.Args(
        host=args.host,
        port=args.port,
        max_steps=args.max_steps,
        save_dir=str(args.save_dir),
        overwrite=False,
        use_history=True,
        policy_name=args.policy_name,
        model_seed=args.model_seed,
        model_ckpt_id=args.model_ckpt_id,
        only_tasks=args.task,
    )
    official_eval.check_args(official_args)

    video_dir = args.save_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    videos_before = set(find_episode_videos(args.save_dir))
    if videos_before:
        raise RuntimeError("refusing to start with an existing episode video")

    env_runner = official_eval.EnvRunner(
        args.task,
        video_dir,
        max_steps=args.max_steps,
    )
    try:
        episode_count = int(env_runner.num_episodes)
        if args.episode_id >= episode_count:
            raise RuntimeError(
                f"episode ID {args.episode_id} is out of range for {args.task}; "
                f"available episodes: 0..{episode_count - 1}"
            )

        env_runner.make_env(args.episode_id)
        print(
            f"[robomme-smoke] official env ready: task={args.task} "
            f"episode={args.episode_id}/{episode_count - 1}",
            flush=True,
        )
        subgoal_predictor = official_eval.build_subgoal_predictor(
            official_args,
            args.save_dir,
        )
        evaluator = official_eval.EpisodeEvaluator(official_args, args.save_dir)
        status = evaluator.eval_each_episode(
            env_runner,
            subgoal_predictor,
            video_dir,
        )
    finally:
        env_runner.close_env()

    if status not in VALID_STATUSES:
        raise RuntimeError(
            f"official evaluator returned non-completion status {status!r}"
        )

    videos_after = set(find_episode_videos(args.save_dir))
    new_videos = videos_after.difference(videos_before)
    if len(new_videos) != 1 or len(videos_after) != 1:
        raise RuntimeError(
            f"expected exactly one newly written episode video, got "
            f"{sorted(str(path) for path in new_videos)}"
        )
    video_path = next(iter(new_videos))
    if video_path.stat().st_size == 0:
        raise RuntimeError(f"official evaluator wrote an empty video: {video_path}")
    return status, video_path


def mark_failed(
    progress_path: Path,
    identity: dict[str, Any],
    exc: Exception,
) -> None:
    if progress_path.exists():
        try:
            progress = read_json_object(progress_path)
            validate_identity(progress.get("identity"), identity, source=progress_path)
        except Exception:
            return
    else:
        progress = {
            "schema_version": 1,
            "identity": identity,
            "created_at_utc": utc_now(),
            "attempts": 1,
        }
    progress.update(
        {
            "state": "failed",
            "status": None,
            "last_error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "updated_at_utc": utc_now(),
        }
    )
    atomic_write_json(progress_path, progress)


def run(args: argparse.Namespace) -> int:
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    identity = identity_from_args(args)
    progress_path = save_dir / "progress.json"

    try:
        progress, already_complete = prepare_progress(args, identity)
        if already_complete:
            result = validate_completed_artifacts(save_dir, identity)
            print("SIMULATOR_EPISODE_ALREADY_COMPLETE=yes", flush=True)
            print(f"POLICY_TASK_STATUS={result['status']}", flush=True)
            print(f"RUN_DIR={save_dir}", flush=True)
            return 0

        print(
            "[robomme-smoke] importing official simulator evaluator after CLI validation",
            flush=True,
        )
        official_eval = load_official_eval_module()
        status, video_path = execute_one_episode(official_eval, args)

        result = {
            "schema_version": 1,
            **identity,
            "status": status,
            "video": video_path.relative_to(save_dir).as_posix(),
            "completed_at_utc": utc_now(),
        }
        atomic_write_json(save_dir / "result.json", result)

        progress.update(
            {
                "state": "completed",
                "status": status,
                "result_file": "result.json",
                "video": result["video"],
                "updated_at_utc": utc_now(),
            }
        )
        atomic_write_json(progress_path, progress)

        validate_completed_artifacts(save_dir, identity)
        print("SIMULATOR_EPISODE_COMPLETE=yes", flush=True)
        print(f"POLICY_TASK_STATUS={status}", flush=True)
        print(f"VIDEO={video_path}", flush=True)
        print(f"RUN_DIR={save_dir}", flush=True)
        return 0
    except Exception as exc:
        mark_failed(progress_path, identity, exc)
        traceback.print_exc()
        print(f"SIMULATOR_EPISODE_FAILED={type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
