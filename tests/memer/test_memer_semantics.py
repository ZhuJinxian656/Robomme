# ruff: noqa: SLF001
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "examples" / "robomme" / "subgoal_prediction" / "qwenvl" / "api_memer.py"
SPEC = importlib.util.spec_from_file_location("robomme_api_memer", MODULE_PATH)
assert SPEC is not None
assert SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

MemERParseError = MODULE.MemERParseError
Qwen3VLModelMemER = MODULE.Qwen3VLModelMemER


def frame_path(index: int, root: str = "/tmp/memer") -> str:
    return f"{root}/step_{index}_image.png"


def exact_model(**kwargs):
    model = Qwen3VLModelMemER.for_unit_test(**kwargs)
    model.task_goal = "press the revealed button"
    return model


def test_empty_keyframe_positions_is_valid_and_keeps_empty_memory() -> None:
    model = exact_model()
    model.current_execution_frame_paths = [frame_path(0)]

    subgoal = model.process_response(
        json.dumps(
            {
                "current_subtask": "move toward the panel",
                "keyframe_positions": [],
            }
        )
    )

    assert subgoal == "move toward the panel"
    assert model.key_frame_paths == {}
    assert model.subgoals == ["move toward the panel"]


def test_first_valid_grounded_subgoal_and_relative_to_absolute_mapping() -> None:
    model = exact_model()
    model.current_execution_frame_paths = [frame_path(index) for index in (2, 4, 6, 8)]

    subgoal = model.process_response(
        json.dumps(
            {
                "current_subtask": ("press at <|box_start|>(500,250)<|box_end|>"),
                "keyframe_positions": [3],
            }
        )
    )

    assert subgoal == "press at <128, 64>"
    assert model.key_frame_paths == {6: frame_path(6)}
    assert model.subgoals == ["press at <128, 64>"]


def test_malformed_json_falls_back_to_last_valid_subgoal(tmp_path: Path) -> None:
    log_path = tmp_path / "per_high_level_call.jsonl"
    model = exact_model(high_level_log_path=str(log_path))
    model.current_execution_frame_paths = [frame_path(0)]
    first = model.process_response('{"current_subtask": "move right", "keyframe_positions": []}')

    fallback = model.process_response("{malformed")

    assert first == "move right"
    assert fallback == "move right"
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(records) == 2
    assert records[-1]["fallback_used"] is True
    assert records[-1]["parse_error"].startswith("JSONDecodeError:")
    assert records[-1]["subgoal_before"] == "move right"
    assert records[-1]["subgoal_after"] == "move right"


def test_malformed_first_response_fails_explicitly() -> None:
    model = exact_model()
    with pytest.raises(MemERParseError, match="JSONDecodeError"):
        model.process_response("{malformed")


def test_candidate_clustering_uses_released_upper_median() -> None:
    model = exact_model()
    model.key_frame_paths = {index: frame_path(index) for index in (0, 5, 20, 28, 29)}

    selected = model.merge_key_frame_paths(dist=8)

    assert selected == [5, 28]
    assert model.key_frame_paths == {5: frame_path(5), 28: frame_path(28)}


def test_episode_reset_clears_all_memory_and_execution_state(
    tmp_path: Path,
) -> None:
    model = exact_model()
    first_dir = tmp_path / "ButtonUnmask" / "ep0"
    model.start_new_episode(str(first_dir), None, "first goal")
    model.key_frame_paths[3] = frame_path(3, str(first_dir))
    model.execution_frame_paths.append(frame_path(4, str(first_dir)))
    model.subgoals.append("old subgoal")
    model.high_level_call_index = 9

    second_dir = tmp_path / "ButtonUnmask" / "ep1"
    model.start_new_episode(str(second_dir), None, "second goal")

    assert model.task_goal == "second goal"
    assert model.key_frame_paths == {}
    assert model.execution_frame_paths == []
    assert model.current_execution_frame_paths == []
    assert model.subgoals == []
    assert model.high_level_call_index == 0
    assert model.video_path is None


def test_grounding_coordinate_scaling_and_bbox_placeholder() -> None:
    model = exact_model()
    raw = "press <|box_start|>(500,250)<|box_end|> then <|box_start|>(999,0)<|box_end|>"

    scaled = model._parse_box_patterns(raw, "scaled_coords", return_bbox=False)
    grounded, boxes = model._parse_grounded_subgoal(raw)

    assert scaled == "press <128, 64> then <255, 0>"
    assert grounded == "press <bbox> then <bbox>"
    assert boxes == [[128, 64], [255, 0]]


@pytest.mark.parametrize(
    ("history_length", "expected_indices"),
    [
        (0, []),
        (1, [0]),
        (2, [1]),
        (5, [0, 2, 4]),
        (14, [1, 3, 5, 7, 9, 11, 13]),
        (15, [0, 2, 4, 6, 8, 10, 12, 14]),
        (16, [1, 3, 5, 7, 9, 11, 13, 15]),
        (20, [5, 7, 9, 11, 13, 15, 17, 19]),
    ],
)
def test_recent_frame_construction_short_and_normal_histories(
    history_length: int,
    expected_indices: list[int],
) -> None:
    model = exact_model()
    model.execution_frame_paths = [frame_path(index) for index in range(history_length)]

    selected = model._get_current_execution_frame_paths()

    assert [MODULE._frame_index(path) for path in selected] == expected_indices


def test_author_release_retains_short_history_negative_index_failure() -> None:
    model = exact_model(implementation="author_release")
    model.execution_frame_paths = [frame_path(index) for index in range(5)]

    with pytest.raises(IndexError):
        model._get_current_execution_frame_paths()


def test_prompt_image_count_and_keyframe_then_recent_order() -> None:
    model = exact_model()
    model.video_path = None
    model.key_frame_paths = {2: frame_path(2), 20: frame_path(20)}
    model.execution_frame_paths = [frame_path(index) for index in range(5)]

    request = model.build_infer_request_dict()

    expected = [
        frame_path(2),
        frame_path(20),
        frame_path(0),
        frame_path(2),
        frame_path(4),
    ]
    assert request["images"] == expected
    assert model.last_request_audit == {
        "image_count": 5,
        "image_order": expected,
        "keyframe_count": 2,
        "keyframe_indices": [2, 20],
        "recent_count": 3,
        "recent_indices": [0, 2, 4],
    }
    user_prompt = request["messages"][1]["content"]
    assert user_prompt.count("<image>") == len(expected)


def test_out_of_range_candidates_are_observable_and_ignored() -> None:
    model = exact_model()
    model.current_execution_frame_paths = [frame_path(index) for index in (10, 12, 14)]

    current_subtask, audit = model.update_history_subgoals(
        '{"current_subtask": "press", "keyframe_positions": [0, 2, 4, true]}'
    )

    assert current_subtask == "press"
    assert audit["accepted_keyframe_positions"] == [2]
    assert audit["invalid_keyframe_positions"] == [0, 4, True]
    assert audit["candidate_indices"] == [12]
    assert model.key_frame_paths == {12: frame_path(12)}


def test_fail_on_parse_error_rejects_invalid_candidate() -> None:
    model = exact_model(fail_on_parse_error=True)
    model.current_execution_frame_paths = [frame_path(10)]

    with pytest.raises(MemERParseError, match="out-of-range"):
        model.process_response('{"current_subtask": "press", "keyframe_positions": [2]}')


def test_strict_invalid_candidate_does_not_partially_update_memory() -> None:
    model = exact_model(fail_on_parse_error=True)
    model.current_execution_frame_paths = [frame_path(10), frame_path(12)]

    with pytest.raises(MemERParseError, match="out-of-range"):
        model.process_response('{"current_subtask": "press", "keyframe_positions": [1, 3]}')

    assert model.key_frame_paths == {}


def test_author_release_retains_empty_bank_failure() -> None:
    model = exact_model(implementation="author_release")
    model.current_execution_frame_paths = [frame_path(0)]

    with pytest.raises(IndexError):
        model.update_history_subgoals('{"current_subtask": "move", "keyframe_positions": []}')


def test_structured_log_contains_prompt_candidates_and_memory_transition(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "per_high_level_call.jsonl"
    model = exact_model(high_level_log_path=str(log_path))
    model.current_execution_frame_paths = [frame_path(index) for index in (4, 6, 8)]
    audit = {
        "image_count": 3,
        "image_order": list(model.current_execution_frame_paths),
        "keyframe_count": 0,
        "keyframe_indices": [],
        "recent_count": 3,
        "recent_indices": [4, 6, 8],
    }

    model.process_response(
        '{"current_subtask": "press", "keyframe_positions": [2]}',
        request_audit=audit,
    )

    record = json.loads(log_path.read_text())
    assert record["raw_response"].startswith('{"current_subtask"')
    assert record["parsed_json"]["current_subtask"] == "press"
    assert record["prompt"] == audit
    assert record["candidate_relative_positions"] == [2]
    assert record["candidate_indices"] == [6]
    assert record["memory_before"] == []
    assert record["memory_after"] == [{"index": 6, "path": frame_path(6)}]
    assert record["subgoal_before"] is None
    assert record["subgoal_after"] == "press"


def test_add_execution_frame_writes_numbered_png(tmp_path: Path) -> None:
    model = exact_model()
    model.start_new_episode(str(tmp_path / "ep0"), None, "goal")
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    model.add_execution_frame(image)
    model.add_execution_frame(image)

    assert [Path(path).name for path in model.execution_frame_paths] == [
        "step_0_image.png",
        "step_1_image.png",
    ]
    assert all(Path(path).is_file() for path in model.execution_frame_paths)


def test_recent_only_changes_only_visible_historical_images() -> None:
    full = exact_model(read_mode="released_full")
    recent_only = exact_model(read_mode="recent_only")
    for model in (full, recent_only):
        model.video_path = None
        model.key_frame_paths = {2: frame_path(2), 20: frame_path(20)}
        model.execution_frame_paths = [frame_path(index) for index in range(5)]

    full_request = full.build_infer_request_dict()
    recent_request = recent_only.build_infer_request_dict()

    assert full_request["messages"][0] == recent_request["messages"][0]
    assert full_request["images"][-3:] == recent_request["images"]
    assert recent_only.key_frame_paths == full.key_frame_paths
    assert recent_only.last_intervention_audit["released_selected_memory_indices"] == [2, 20]
    assert recent_only.last_intervention_audit["visible_memory_indices"] == []
    assert recent_only.last_intervention_audit["requested_visible_memory_count"] == 0


def test_recent_only_keeps_candidate_write_and_clustering_active() -> None:
    model = exact_model(read_mode="recent_only")
    model.current_execution_frame_paths = [frame_path(index) for index in (4, 6, 8)]
    model.set_episode_context("ButtonUnmask", 0)
    model.current_action_step = 16

    model.process_response(
        '{"current_subtask": "press", "keyframe_positions": [2]}',
        request_audit={
            "image_count": 3,
            "image_order": list(model.current_execution_frame_paths),
            "keyframe_count": 0,
            "keyframe_indices": [],
            "recent_count": 3,
            "recent_indices": [4, 6, 8],
        },
    )

    assert model.key_frame_paths == {6: frame_path(6)}
    assert model.candidate_write_events[0]["absolute_frame_index"] == 6
    assert model.candidate_write_events[0]["cluster_representative_after_update"] == 6
    assert model.candidate_write_events[0]["writer_high_level_call_index"] == 0
    assert model.candidate_write_events[0]["action_timestep"] == 16


def test_matched_random_is_deterministic_and_preserves_memory_count() -> None:
    requests = []
    audits = []
    for _ in range(2):
        model = exact_model(read_mode="matched_random", intervention_seed=31)
        model.video_path = None
        model.set_episode_context("ButtonUnmask", 0)
        model.key_frame_paths = {2: frame_path(2), 20: frame_path(20)}
        model.execution_frame_paths = [frame_path(index) for index in range(30)]
        requests.append(model.build_infer_request_dict())
        audits.append(model.last_intervention_audit)

    assert requests[0]["images"] == requests[1]["images"]
    assert audits[0] == audits[1]
    assert audits[0]["actual_visible_memory_count"] == 2
    assert audits[0]["requested_visible_memory_count"] == 2
    assert not set(audits[0]["visible_memory_indices"]) & set(
        audits[0]["released_selected_memory_indices"]
    )
    assert audits[0]["replacement_used"] is False


def test_matched_random_logs_replacement_when_pool_is_too_small() -> None:
    model = exact_model(read_mode="matched_random", intervention_seed=7)
    model.video_path = None
    model.set_episode_context("ButtonUnmask", 0)
    model.key_frame_paths = {
        index: frame_path(index) for index in (10, 20, 30, 40)
    }
    model.execution_frame_paths = [frame_path(index) for index in range(3)]

    request = model.build_infer_request_dict()

    assert model.last_intervention_audit["random_eligible_pool"] == [1]
    assert model.last_intervention_audit["replacement_used"] is True
    assert model.last_intervention_audit["visible_memory_indices"] == [1, 1, 1, 1]
    assert len(request["images"]) == 6


def test_matched_random_fails_if_nonzero_count_has_no_eligible_frame() -> None:
    model = exact_model(read_mode="matched_random")
    model.video_path = None
    model.key_frame_paths = {0: frame_path(0)}
    model.execution_frame_paths = [frame_path(0)]

    with pytest.raises(MemERParseError, match="no eligible earlier frame"):
        model.build_infer_request_dict()
