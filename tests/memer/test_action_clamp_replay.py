from __future__ import annotations

import numpy as np

from research.history_probe.action_clamp_replay import (
    action_metrics,
    canonical_stage,
    choose_latest_k,
    choose_strong_control,
    compose_semantic_and_grounding,
    point_distance,
    select_calls,
)


def _row(condition: str, subgoal: str, *, status: str = "success") -> dict:
    return {
        "condition": condition,
        "parse_status": status,
        "parsed_subgoal": subgoal,
        "raw_response": subgoal,
    }


def test_clamps_separate_semantics_and_grounding() -> None:
    full = "pick up the container at <62, 120> that hides the red cube"
    alternative = "press the button at <41, 99>"
    semantic_clamp = compose_semantic_and_grounding(full, alternative)
    grounding_clamp = compose_semantic_and_grounding(alternative, full)
    assert semantic_clamp == (
        "pick up the container at <41, 99> that hides the red cube"
    )
    assert canonical_stage(semantic_clamp) == canonical_stage(full)
    assert grounding_clamp == "press the button at <62, 120>"
    assert canonical_stage(grounding_clamp) == canonical_stage(alternative)
    assert canonical_stage(full) == (
        "pick up the container at <point> that hides the red cube"
    )
    assert point_distance(full, alternative) > 0


def test_clamps_preserve_multiple_grounding_slots_in_place() -> None:
    semantic = "move from <10, 20> to <30, 40> now"
    grounding = "move from <50, 60> to <70, 80> now"
    assert compose_semantic_and_grounding(semantic, grounding) == (
        "move from <50, 60> to <70, 80> now"
    )


def test_clamp_is_not_fabricated_when_grounding_missing() -> None:
    assert compose_semantic_and_grounding("pick the cube", "no point") is None


def test_action_metrics_exact_and_changed() -> None:
    reference = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    exact = action_metrics(reference.copy(), reference)
    assert exact["action_chunk_exactly_equal"] is True
    assert exact["action_chunk_l2_difference"] == 0.0
    changed = action_metrics(reference + 1.0, reference)
    assert changed["action_chunk_exactly_equal"] is False
    assert changed["action_chunk_l2_difference"] > 0


def test_latest_k_chooses_smallest_best_agreement() -> None:
    full = "pick at <10, 10>"
    by_call = {
        1: {
            "released_full": _row("released_full", full),
            "latest_k_1": _row("latest_k_1", "press at <10, 10>"),
            "latest_k_2": _row("latest_k_2", full),
            "latest_k_4": _row("latest_k_4", full),
            "latest_k_8": _row("latest_k_8", full),
        }
    }
    chosen, audit = choose_latest_k(by_call)
    assert chosen == "latest_k_2"
    assert audit["rule"] == "smallest_K_with_best_full_semantic_stage_agreement"


def test_strong_control_priority_and_call_selection() -> None:
    full = "pick at <10, 10>"
    by_call = {
        1: {
            "released_full": _row("released_full", full),
            "recent_only": _row("recent_only", "pick at <11, 10>"),
            "matched_age_random": _row("matched_age_random", full),
        },
        2: {
            "released_full": _row("released_full", full),
            "recent_only": _row("recent_only", "press at <11, 10>"),
            "matched_age_random": _row("matched_age_random", "press at <11, 10>"),
        },
    }
    assert choose_strong_control(by_call) == "matched_age_random"
    assert select_calls(by_call, ("recent_only", "matched_age_random"), 8) == [1, 2]
