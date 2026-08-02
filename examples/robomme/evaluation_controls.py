"""Pure, dependency-free controls for bounded RoboMME evaluations."""

from __future__ import annotations

from typing import Protocol


STEP_BUDGET_SEMANTICS = ("released", "strict")


class EpisodeControlArgs(Protocol):
    episode_ids: str
    max_episodes_per_task: int | None


def resolve_episode_ids(
    num_episodes: int,
    args: EpisodeControlArgs,
) -> list[int]:
    """Resolve bounded episode controls without changing the unset default."""
    if num_episodes < 0:
        raise ValueError("num_episodes must be non-negative")

    if args.episode_ids:
        try:
            episode_ids = [int(value.strip()) for value in args.episode_ids.split(",") if value.strip()]
        except ValueError as exc:
            raise ValueError("episode_ids must be comma-separated integers") from exc
        if not episode_ids:
            raise ValueError("episode_ids did not contain any integers")
        if len(episode_ids) != len(set(episode_ids)):
            raise ValueError("episode_ids must not contain duplicates")
    else:
        episode_ids = list(range(num_episodes))

    invalid = [episode_id for episode_id in episode_ids if episode_id < 0 or episode_id >= num_episodes]
    if invalid:
        raise ValueError(f"episode_ids out of range for {num_episodes} episodes: {invalid}")

    if args.max_episodes_per_task is not None:
        if args.max_episodes_per_task < 1:
            raise ValueError("max_episodes_per_task must be positive when set")
        episode_ids = episode_ids[: args.max_episodes_per_task]
    return episode_ids


def effective_action_limit(max_steps: int, semantics: str = "released") -> int:
    """Return the maximum number of actions the evaluator may execute."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if semantics not in STEP_BUDGET_SEMANTICS:
        raise ValueError(f"step budget semantics must be one of {STEP_BUDGET_SEMANTICS}")
    return max_steps + 1 if semantics == "released" else max_steps


def low_level_call_label(call_index: int, server_already_warm: bool = False) -> str:
    """Classify GroundSG calls relative to the persistent server restore."""
    if isinstance(call_index, bool) or not isinstance(call_index, int) or call_index < 0:
        raise ValueError("call_index must be a non-negative integer")
    if not isinstance(server_already_warm, bool):
        raise ValueError("server_already_warm must be boolean")
    if call_index == 0 and not server_already_warm:
        return "first_after_server_restore"
    return "warm"
