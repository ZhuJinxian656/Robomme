from __future__ import annotations

import numpy as np
import pytest

from research.history_probe.history_transforms import FrameProvenance
from research.history_probe.history_transforms import MemoryLayout
from research.history_probe.history_transforms import SUPPORTED_CONDITIONS
from research.history_probe.history_transforms import assert_no_future_leakage
from research.history_probe.history_transforms import build_history_condition
from research.history_probe.history_transforms import official_even_sampling_indices
from research.history_probe.history_transforms import (
    strict_past_even_sampling_indices,
)


LAYOUT = MemoryLayout(image_dim=4, position_dim=3, state_dim=2)


def _feature(episode_code: int, frame_index: int) -> dict[str, np.ndarray]:
    image = np.empty((1, 16, LAYOUT.image_dim), dtype=np.float64)
    position = np.empty((1, 16, LAYOUT.position_dim), dtype=np.float64)
    for token_index in range(16):
        image[0, token_index] = (
            episode_code * 10_000 + frame_index * 100 + token_index
        )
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


def test_strict_past_sampling_matches_official_rule_with_t_minus_one() -> None:
    assert strict_past_even_sampling_indices(0) == ()
    assert strict_past_even_sampling_indices(1) == (0,)
    assert strict_past_even_sampling_indices(32) == tuple(range(32))
    assert strict_past_even_sampling_indices(
        33
    ) == official_even_sampling_indices(32)

    expected_t_101 = (
        0,
        3,
        6,
        9,
        12,
        16,
        19,
        22,
        25,
        29,
        32,
        35,
        38,
        41,
        45,
        48,
        51,
        54,
        58,
        61,
        64,
        67,
        70,
        74,
        77,
        80,
        83,
        87,
        90,
        93,
        96,
        100,
    )
    assert strict_past_even_sampling_indices(101) == expected_t_101

    for timestep in range(128):
        indices = strict_past_even_sampling_indices(timestep)
        assert all(0 <= index < timestep for index in indices)


def test_timestep_zero_is_all_padding(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    result = build_history_condition(
        "correct_uniform",
        target_episode_id="target",
        timestep=0,
        feature_source=feature_source,
        layout=LAYOUT,
    )

    assert result.memory_indices == ()
    assert result.provenance == ()
    assert result.memory_token_count == 0
    assert not result.static_mask.any()
    assert not result.static_image_emb.any()
    assert not result.static_pos_emb.any()
    assert not result.static_state_emb.any()


@pytest.mark.parametrize("condition", SUPPORTED_CONDITIONS)
def test_every_condition_is_strictly_past_for_each_source_episode(
    condition: str,
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    kwargs = {}
    if condition in {"cross_episode_swapped", "distractor_augmented"}:
        kwargs = {
            "donor_episode_id": "donor",
            "donor_timestep": 57,
        }

    result = build_history_condition(
        condition,
        target_episode_id="target",
        timestep=65,
        feature_source=feature_source,
        layout=LAYOUT,
        seed=17,
        **kwargs,
    )

    result.assert_no_future()
    assert_no_future_leakage(result.provenance)
    for item in result.provenance:
        if item.episode_id == "target":
            assert item.frame_index < 65
            assert item.cutoff_exclusive == 65
        else:
            assert item.episode_id == "donor"
            assert item.frame_index < 57
            assert item.cutoff_exclusive == 57


def test_no_future_assertion_rejects_current_or_future_frame() -> None:
    with pytest.raises(AssertionError, match="future leakage"):
        assert_no_future_leakage(
            (
                FrameProvenance(
                    slot=0,
                    episode_id="episode",
                    frame_index=10,
                    role="target_history",
                    cutoff_exclusive=10,
                ),
            )
        )


def test_cross_episode_requires_count_matched_legal_donor_prefix(
    feature_source: dict[str, dict[int, dict[str, np.ndarray]]],
) -> None:
    with pytest.raises(ValueError, match="fewer legal past frames"):
        build_history_condition(
            "cross_episode_swapped",
            target_episode_id="target",
            timestep=40,
            donor_episode_id="donor",
            donor_timestep=12,
            feature_source=feature_source,
            layout=LAYOUT,
        )
