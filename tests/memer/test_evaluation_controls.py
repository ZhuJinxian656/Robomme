from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "examples" / "robomme" / "evaluation_controls.py"
SPEC = importlib.util.spec_from_file_location(
    "robomme_evaluation_controls",
    MODULE_PATH,
)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
resolve_episode_ids = MODULE.resolve_episode_ids
effective_action_limit = MODULE.effective_action_limit
low_level_call_label = MODULE.low_level_call_label


@dataclass
class Args:
    episode_ids: str = ""
    max_episodes_per_task: int | None = None


def test_unset_controls_preserve_full_default() -> None:
    assert resolve_episode_ids(4, Args()) == [0, 1, 2, 3]


def test_explicit_ids_preserve_requested_order() -> None:
    assert resolve_episode_ids(5, Args(episode_ids="3, 0,2")) == [3, 0, 2]


def test_max_episodes_applies_after_explicit_ids() -> None:
    args = Args(episode_ids="3,0,2", max_episodes_per_task=2)
    assert resolve_episode_ids(5, args) == [3, 0]


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (Args(episode_ids="x"), "comma-separated integers"),
        (Args(episode_ids="0,0"), "duplicates"),
        (Args(episode_ids="-1"), "out of range"),
        (Args(episode_ids="4"), "out of range"),
        (Args(max_episodes_per_task=0), "positive"),
    ],
)
def test_invalid_controls_fail_explicitly(args: Args, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_episode_ids(4, args)


def test_negative_episode_count_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        resolve_episode_ids(-1, Args())


def test_released_step_budget_256_has_effective_limit_257() -> None:
    assert effective_action_limit(256, "released") == 257


def test_strict_step_budget_256_has_effective_limit_256() -> None:
    assert effective_action_limit(256, "strict") == 256


@pytest.mark.parametrize(("max_steps", "semantics"), [(0, "released"), (256, "other")])
def test_invalid_step_budget_controls_fail(max_steps: int, semantics: str) -> None:
    with pytest.raises(ValueError):
        effective_action_limit(max_steps, semantics)


def test_low_level_first_call_label_tracks_persistent_server_state() -> None:
    assert low_level_call_label(0, server_already_warm=False) == "first_after_server_restore"
    assert low_level_call_label(1, server_already_warm=False) == "warm"
    assert low_level_call_label(0, server_already_warm=True) == "warm"


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_low_level_call_label_rejects_invalid_index(value: object) -> None:
    with pytest.raises(ValueError):
        low_level_call_label(value)  # type: ignore[arg-type]
