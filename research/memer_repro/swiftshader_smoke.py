"""Exercise ButtonUnmask rendering through the pinned workspace SwiftShader ICD."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "third_party/robomme_benchmark/src"))
sys.path.insert(0, str(REPO_ROOT / "examples/robomme"))

from env_runner import EnvRunner  # noqa: E402


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _json_scalar(value: object) -> object:
    """Convert scalar tensor/array values returned by ManiSkill to JSON values."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def run(output: Path, steps: int, source_commit: str) -> None:
    if steps <= 0:
        raise ValueError("steps must be positive")
    runner = EnvRunner(
        "ButtonUnmask",
        str(output.parent / "videos"),
        max_steps=steps + 2,
        render_backend="pci:0",
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "failed",
        "source_commit": source_commit,
        "task": "ButtonUnmask",
        "episode_id": 0,
        "requested_steps": steps,
        "render_backend": "pci:0",
        "renderer": "SwiftShader CPU Vulkan",
        "closed_loop_policy_used": False,
        "benchmark_reproduced": False,
        "training_performed": False,
    }
    try:
        build_started = time.perf_counter()
        runner.make_env(0)
        initial = runner.get_init_obs()
        payload["build_and_reset_seconds"] = time.perf_counter() - build_started
        payload["difficulty"] = _json_scalar(runner.difficulty)
        payload["task_goal"] = initial["task_goal"]
        payload["render_device"] = str(runner.env.unwrapped.backend.render_device)
        payload["initial_observation"] = {
            "front_frames": len(initial["images"]),
            "wrist_frames": len(initial["wrist_images"]),
            "state_frames": len(initial["states"]),
            "front_shape": list(initial["images"][-1].shape),
            "wrist_shape": list(initial["wrist_images"][-1].shape),
            "state_shape": list(initial["states"][-1].shape),
        }
        action = np.zeros(
            runner.env.action_space.shape,
            dtype=runner.env.action_space.dtype,
        )
        step_started = time.perf_counter()
        completed = 0
        last_status = "unknown"
        stopped = False
        for _ in range(steps):
            observation, stopped, last_status = runner.step(action)
            if observation[0] is None or observation[1] is None:
                raise RuntimeError(f"rendered observation missing: {last_status}")
            completed += 1
            if stopped:
                break
        elapsed = time.perf_counter() - step_started
        payload["actions_executed"] = completed
        payload["step_seconds_total"] = elapsed
        payload["seconds_per_step"] = elapsed / completed
        payload["stopped"] = _json_scalar(stopped)
        payload["last_status"] = _json_scalar(last_status)
        payload["status"] = "ready"
    except Exception as exc:
        payload["error_type"] = type(exc).__name__
        payload["error"] = str(exc)
        raise
    finally:
        runner.close_env()
        _write_json(output, payload)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--source-commit", default="")
    args = parser.parse_args()
    run(args.output, args.steps, args.source_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
