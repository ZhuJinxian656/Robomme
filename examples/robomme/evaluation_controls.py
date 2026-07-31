"""Pure, dependency-free controls for bounded RoboMME evaluations."""

from __future__ import annotations

from typing import Protocol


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
