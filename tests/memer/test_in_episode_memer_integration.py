# ruff: noqa: SLF001
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "examples" / "robomme" / "subgoal_prediction" / "qwenvl" / "api_memer.py"
SPEC = importlib.util.spec_from_file_location("in_episode_api_memer", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
Qwen3VLModelMemER = MODULE.Qwen3VLModelMemER
EpisodeLeakageError = importlib.import_module("in_episode_protocol").EpisodeLeakageError


def path(index: int, root: str = "/tmp/memer-in-episode") -> str:
    return f"{root}/step_{index}_image.png"


def configured_model(mode: str, **kwargs):
    model = Qwen3VLModelMemER.for_unit_test(
        read_mode=mode,
        intervention_seed=7,
        **kwargs,
    )
    model.task_goal = "press the revealed button"
    model.set_episode_context("ButtonUnmask", 0)
    model.current_action_step = 20
    model.execution_frame_paths = [path(index) for index in range(21)]
    model.current_execution_frame_paths = model._get_current_execution_frame_paths()
    model.key_frame_paths = {4: path(4), 10: path(10), 14: path(14)}
    model.frame_provenance = {
        path(index): {
            "frame_id": str(index),
            "path": path(index),
            "task": "ButtonUnmask",
            "episode_id": 0,
            "timestep": index,
            "event_id": "reveal" if index == 10 else None,
        }
        for index in range(21)
    }
    return model


@pytest.mark.parametrize("exit_path", ["success", "timeout", "exception"])
def test_complete_memer_reset_for_every_exit_path(tmp_path: Path, exit_path: str) -> None:
    model = Qwen3VLModelMemER.for_unit_test()
    model.start_new_episode(str(tmp_path / exit_path), None, "goal")
    model.set_episode_context("ButtonUnmask", 0)
    model.current_action_step = 5
    model.execution_frame_paths = [path(1)]
    model.current_execution_frame_paths = [path(1)]
    model.key_frame_paths = {1: path(1)}
    model.candidate_write_events = [{"absolute_frame_index": 1}]
    model.subgoals = ["press"]
    model.frame_provenance = {path(1): {"frame_id": "1"}}
    snapshot = model.reset_episode_state()
    assert exit_path in ("success", "timeout", "exception")
    assert snapshot == {
        "memory_bank_size": 0,
        "candidate_event_count": 0,
        "recent_buffer_size": 0,
        "execution_frame_count": 0,
        "subgoal_history_size": 0,
        "frame_provenance_count": 0,
    }


def test_start_new_episode_clears_previous_episode_state(tmp_path: Path) -> None:
    model = configured_model("released_full")
    model.candidate_write_events = [{"episode_id": 0}]
    model.subgoals = ["old"]
    model.start_new_episode(str(tmp_path / "ep1"), None, "new goal")
    model.set_episode_context("ButtonUnmask", 1)
    assert model.mutable_state_snapshot() == {
        "memory_bank_size": 0,
        "candidate_event_count": 0,
        "recent_buffer_size": 0,
        "execution_frame_count": 0,
        "subgoal_history_size": 0,
        "frame_provenance_count": 0,
    }


@pytest.mark.parametrize(
    ("source_episode", "source_timestep", "reason"),
    [(1, 4, "cross_episode_mutable_artifact"), (0, 21, "future_frame")],
)
def test_prompt_construction_rejects_leaked_selected_memory(
    tmp_path: Path,
    source_episode: int,
    source_timestep: int,
    reason: str,
) -> None:
    audit_path = tmp_path / "artifact_read_audit.jsonl"
    model = configured_model(
        "released_full",
        artifact_read_audit_path=str(audit_path),
    )
    bad = path(4)
    model.frame_provenance[bad]["episode_id"] = source_episode
    model.frame_provenance[bad]["timestep"] = source_timestep
    with pytest.raises(EpisodeLeakageError, match=reason):
        model.build_infer_request_dict()
    text = audit_path.read_text()
    assert '"allowed": false' in text
    assert f'"rejection_reason": "{reason}"' in text


def test_diagnostic_replay_reads_are_labeled_and_isolated(tmp_path: Path) -> None:
    audit_path = tmp_path / "artifact_read_audit.jsonl"
    model = configured_model(
        "latest_k",
        artifact_read_audit_path=str(audit_path),
        diagnostic_only=True,
        latest_k_value=2,
    )
    request = model.build_infer_request_dict()
    assert len(request["images"]) == 2 + len(model.current_execution_frame_paths)
    assert '"diagnostic_only": true' in audit_path.read_text()


def test_matched_age_control_logs_age_and_uses_same_episode() -> None:
    model = configured_model(
        "matched_age_random",
        matched_age_exclusion_window=1,
    )
    visible = model._select_visible_memory_paths()
    audit = model.last_intervention_audit
    assert len(visible) == len(model.key_frame_paths)
    assert len(audit["matches"]) == len(model.key_frame_paths)
    assert all(model.frame_provenance[item]["episode_id"] == 0 for item in visible)
    assert all(model.frame_provenance[item]["timestep"] < 20 for item in visible)


def test_duplicate_recent_matches_released_prompt_image_count() -> None:
    model = configured_model("matched_duplicate_recent")
    model.key_frame_paths = {index: path(index) for index in range(9)}
    request = model.build_infer_request_dict()
    assert model.last_intervention_audit["actual_visible_memory_count"] == 9
    assert len(request["images"]) == 9 + len(model.current_execution_frame_paths)
    assert set(model.last_intervention_audit["visible_memory_indices"]).issubset(
        set(model.last_request_audit["recent_indices"]) - {model.current_action_step}
    )
    assert model.last_intervention_audit["excluded_nonhistorical_recent_frame_ids"] == ["20"]


def test_selected_drop_removes_exactly_one_traceable_event_frame() -> None:
    model = configured_model(
        "selected_event_drop",
        selected_event_drop_frame_id="10",
    )
    visible = model._select_visible_memory_paths()
    assert [MODULE._frame_index(item) for item in visible] == [4, 14]
    assert model.last_intervention_audit["dropped_event_id"] == "reveal"


def test_temporal_shuffle_preserves_exact_frame_multiset_and_is_deterministic() -> None:
    first = configured_model("temporal_order_shuffle")
    second = configured_model("temporal_order_shuffle")
    visible_first = first._select_visible_memory_paths()
    visible_second = second._select_visible_memory_paths()
    assert visible_first == visible_second
    assert set(visible_first) == set(first.key_frame_paths.values())
    assert visible_first != list(first.key_frame_paths.values())


@pytest.mark.parametrize(("k", "expected"), [(1, [14]), (2, [10, 14]), (4, [4, 10, 14])])
def test_latest_k_retains_latest_released_keyframes(k: int, expected: list[int]) -> None:
    model = configured_model("latest_k", latest_k_value=k)
    visible = model._select_visible_memory_paths()
    assert [MODULE._frame_index(item) for item in visible] == expected


def test_initial_plus_recent_uses_only_first_execution_anchor() -> None:
    model = configured_model("initial_plus_recent")
    visible = model._select_visible_memory_paths()
    assert visible == [path(0)]
    assert model.last_intervention_audit["image_count_matched"] is False
