from __future__ import annotations

import numpy as np
import pytest

from research.history_probe.history_transforms import MemoryLayout
from research.history_probe.history_transforms import SUPPORTED_CONDITIONS
from research.history_probe.history_transforms import build_history_condition
from research.history_probe.history_transforms import official_even_sampling_indices
from research.history_probe.history_transforms import (
    strict_past_even_sampling_indices,
)


LAYOUT = MemoryLayout(image_dim=4, position_dim=3, state_dim=2)
TOTAL_TOKENS = 32 * 16


def _feature(episode_code: int, frame_index: int) -> dict[str, np.ndarray]:
    image = np.empty((1, 16, LAYOUT.image_dim), dtype=np.float64)
    position = np.empty((1, 16, LAYOUT.position_dim), dtype=np.float64)
    for token_index in range(16):
        image[0, token_index] = (
            episode_code * 10_000 + frame_index * 100 + token_index
        )
        # Position channel zero is the synthetic absolute temporal encoding.
        position[0, token_index] = (
            frame_index,
            token_index,
            episode_code,
        )
    return {
        "image_emb_4x4": image,
        "pos_emb_4x4": position,
        "state_emb": np.asarray(
            [episode_code, frame_index], dtype=np.float64
        ),
    }


@pytest.fixture
def feature_source() -> dict[str, dict[int, dict[str, np.ndarray]]]:
    return {
        "target": {index: _feature(1, index) for index in range(96)},
        "donor": {index: _feature(2, index) for index in range(96)},
    }


def _condition_kwargs(condition: str) -> dict[str, object]:
    if condition in {"cross_episode_swapped", "distractor_augmented"}:
        return {
            "donor_episode_id": "donor",
            "donor_timestep": 53,
        }
    return {}


@pytest.mark.parametrize("condition", SUPPORTED_CONDITIONS)
def test_all_conditions_have_fixed_shape_and_dtype(
    condition: str,
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    result = build_history_condition(
        condition,
        target_episode_id="target",
        timestep=40,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=11,
        **_condition_kwargs(condition),
    )

    assert result.static_image_emb.shape == (TOTAL_TOKENS, 4)
    assert result.static_pos_emb.shape == (TOTAL_TOKENS, 3)
    assert result.static_state_emb.shape == (TOTAL_TOKENS, 2)
    assert result.static_mask.shape == (TOTAL_TOKENS,)
    assert result.static_image_emb.dtype == np.float32
    assert result.static_pos_emb.dtype == np.float32
    assert result.static_state_emb.dtype == np.float32
    assert result.static_mask.dtype == np.bool_
    assert result.frame_mask.shape == (32,)
    assert result.memory_token_count == 512

    metadata = result.as_metadata()
    assert metadata["memory_indices"] == list(result.memory_indices)
    assert metadata["memory_token_count"] == 512
    assert len(metadata["provenance"]) == 32


def test_zero_memory_is_zero_input_with_correct_mask_and_indices(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    correct = build_history_condition(
        "correct_uniform",
        target_episode_id="target",
        timestep=10,
        feature_source=feature_source,
        layout=LAYOUT,
    )
    zero = build_history_condition(
        "zero_memory",
        target_episode_id="target",
        timestep=10,
        feature_source=feature_source,
        layout=LAYOUT,
    )

    assert zero.memory_semantics == "zero_input"
    assert zero.memory_indices == correct.memory_indices
    assert zero.provenance == correct.provenance
    np.testing.assert_array_equal(zero.static_mask, correct.static_mask)
    assert not zero.static_image_emb.any()
    assert not zero.static_pos_emb.any()
    assert not zero.static_state_emb.any()
    assert zero.memory_token_count == correct.memory_token_count == 160


def test_reverse_moves_whole_frame_units_and_keeps_padding_right(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    result = build_history_condition(
        "same_episode_reversed",
        target_episode_id="target",
        timestep=6,
        feature_source=feature_source,
        layout=LAYOUT,
    )

    assert result.memory_indices == (5, 4, 3, 2, 1, 0)
    assert result.frame_mask.tolist() == [True] * 6 + [False] * 26

    for item in result.provenance:
        start = item.slot * 16
        stop = start + 16
        expected_image = feature_source["target"][item.frame_index][
            "image_emb_4x4"
        ].reshape(16, 4)
        np.testing.assert_array_equal(
            result.static_image_emb[start:stop], expected_image
        )
        # Absolute temporal PE travels with its source image frame.
        np.testing.assert_array_equal(
            result.static_pos_emb[start:stop, 0],
            np.full(16, item.frame_index, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            result.static_state_emb[start:stop],
            np.tile(
                np.asarray([1, item.frame_index], dtype=np.float32), (16, 1)
            ),
        )

    padding_start = 6 * 16
    assert not result.static_mask[padding_start:].any()
    assert not result.static_image_emb[padding_start:].any()
    assert not result.static_pos_emb[padding_start:].any()
    assert not result.static_state_emb[padding_start:].any()


def test_shuffle_is_deterministic_and_preserves_frame_feature_binding(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    first = build_history_condition(
        "same_episode_shuffled",
        target_episode_id="target",
        timestep=12,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=123,
    )
    second = build_history_condition(
        "same_episode_shuffled",
        target_episode_id="target",
        timestep=12,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=123,
    )
    different = build_history_condition(
        "same_episode_shuffled",
        target_episode_id="target",
        timestep=12,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=124,
    )

    assert first.memory_indices == second.memory_indices
    assert first.memory_indices != different.memory_indices
    np.testing.assert_array_equal(
        first.static_image_emb, second.static_image_emb
    )
    np.testing.assert_array_equal(first.static_pos_emb, second.static_pos_emb)
    np.testing.assert_array_equal(
        first.static_state_emb, second.static_state_emb
    )

    for item in first.provenance:
        start = item.slot * 16
        stop = start + 16
        assert np.all(
            first.static_pos_emb[start:stop, 0] == item.frame_index
        )
        assert np.all(
            first.static_state_emb[start:stop, 1] == item.frame_index
        )


def test_cross_episode_swap_is_count_matched_and_reports_donor(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    target_timestep = 45
    donor_timestep = 57
    result = build_history_condition(
        "cross_episode_swapped",
        target_episode_id="target",
        timestep=target_timestep,
        donor_episode_id="donor",
        donor_timestep=donor_timestep,
        feature_source=feature_source,
        layout=LAYOUT,
    )

    target_count = len(strict_past_even_sampling_indices(target_timestep))
    expected_donor = official_even_sampling_indices(
        donor_timestep - 1, max_frames=target_count
    )
    assert result.memory_indices == expected_donor
    assert len(result.donor_provenance) == target_count == 32
    assert set(result.source_episode_ids) == {"donor"}
    assert all(
        item.cutoff_exclusive == donor_timestep
        for item in result.donor_provenance
    )


def test_distractor_budget_reserves_donor_and_crops_oldest_correct(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    target_timestep = 50
    donor_timestep = 60
    result = build_history_condition(
        "distractor_augmented",
        target_episode_id="target",
        timestep=target_timestep,
        donor_episode_id="donor",
        donor_timestep=donor_timestep,
        distractor_frames=8,
        feature_source=feature_source,
        layout=LAYOUT,
    )

    correct_indices = strict_past_even_sampling_indices(target_timestep)
    expected_donor = official_even_sampling_indices(
        donor_timestep - 1, max_frames=8
    )
    target_items = [
        item for item in result.provenance if item.role == "target_history"
    ]
    donor_items = list(result.donor_provenance)

    assert result.valid_frame_count == 32
    assert len(target_items) == 24
    assert len(donor_items) == 8
    assert tuple(item.frame_index for item in target_items) == correct_indices[-24:]
    assert tuple(item.frame_index for item in donor_items) == expected_donor
    assert result.source_episode_ids == ("target",) * 24 + ("donor",) * 8
    assert "crop_oldest_correct" in result.selection_policy


def test_random_history_is_seeded_unique_and_chronological(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    first = build_history_condition(
        "random_history",
        target_episode_id="target",
        timestep=80,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=7,
    )
    second = build_history_condition(
        "random_history",
        target_episode_id="target",
        timestep=80,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=7,
    )
    different = build_history_condition(
        "random_history",
        target_episode_id="target",
        timestep=80,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=8,
    )

    assert first.memory_indices == second.memory_indices
    assert first.memory_indices != different.memory_indices
    assert len(first.memory_indices) == len(set(first.memory_indices)) == 32
    assert first.memory_indices == tuple(sorted(first.memory_indices))
    assert all(0 <= index < 80 for index in first.memory_indices)
