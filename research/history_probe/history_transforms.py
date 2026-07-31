"""Pure NumPy history transforms for the RoboMME causality probe.

The released ``perceptual-framesamp-modul`` configuration consumes exactly
32 frame blocks, with 16 tokens per frame.  This module deliberately keeps
that interface fixed while allowing the embedding dimensions to be reduced
in synthetic tests.

Unlike the official online/offline loader, ``correct_uniform`` here is
*strict-past*: for a current timestep ``t`` it applies the official even
sampling rule to the inclusive interval ``[0, t - 1]``.  Consequently
``t == 0`` produces an entirely padded memory.

All temporal perturbations move an entire frame block.  Image, absolute 3D
position, and state features therefore remain bound to their source frame;
only their memory-slot order changes.  Padding always remains on the right.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np


FRAME_BUDGET = 32
TOKENS_PER_FRAME = 16
TOTAL_TOKENS = FRAME_BUDGET * TOKENS_PER_FRAME

HistoryCondition: TypeAlias = Literal[
    "correct_uniform",
    "zero_memory",
    "same_episode_shuffled",
    "same_episode_reversed",
    "cross_episode_swapped",
    "distractor_augmented",
    "random_history",
]

SUPPORTED_CONDITIONS: tuple[HistoryCondition, ...] = (
    "correct_uniform",
    "zero_memory",
    "same_episode_shuffled",
    "same_episode_reversed",
    "cross_episode_swapped",
    "distractor_augmented",
    "random_history",
)

FrameFeature: TypeAlias = Mapping[str, np.ndarray]
NestedFeatureSource: TypeAlias = Mapping[Hashable, Mapping[int, FrameFeature]]
FeatureLoader: TypeAlias = Callable[[Hashable, int], FrameFeature]
FeatureSource: TypeAlias = NestedFeatureSource | FeatureLoader
FrameRole: TypeAlias = Literal["target_history", "donor_history"]


@dataclass(frozen=True)
class MemoryLayout:
    """Tensor dimensions for the fixed 32-by-16 memory interface."""

    image_dim: int = 2048
    position_dim: int = 768
    state_dim: int = 8
    frame_budget: int = FRAME_BUDGET
    tokens_per_frame: int = TOKENS_PER_FRAME

    def __post_init__(self) -> None:
        if self.frame_budget != FRAME_BUDGET:
            raise ValueError(
                f"frame_budget is fixed at {FRAME_BUDGET}, got {self.frame_budget}"
            )
        if self.tokens_per_frame != TOKENS_PER_FRAME:
            raise ValueError(
                "tokens_per_frame is fixed at "
                f"{TOKENS_PER_FRAME}, got {self.tokens_per_frame}"
            )
        for name in ("image_dim", "position_dim", "state_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def total_tokens(self) -> int:
        return self.frame_budget * self.tokens_per_frame


@dataclass(frozen=True)
class FrameProvenance:
    """Source and legal temporal cutoff for one valid memory frame block."""

    slot: int
    episode_id: Hashable
    frame_index: int
    role: FrameRole
    cutoff_exclusive: int

    @property
    def is_donor(self) -> bool:
        return self.role == "donor_history"

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "episode_id": self.episode_id,
            "frame_index": self.frame_index,
            "role": self.role,
            "cutoff_exclusive": self.cutoff_exclusive,
        }


@dataclass(frozen=True)
class HistoryTransformResult:
    """Packed memory tensors plus auditable frame-level provenance."""

    condition: HistoryCondition
    memory_semantics: str
    selection_policy: str
    target_episode_id: Hashable
    target_timestep: int
    static_image_emb: np.ndarray
    static_pos_emb: np.ndarray
    static_state_emb: np.ndarray
    static_mask: np.ndarray
    provenance: tuple[FrameProvenance, ...]
    layout: MemoryLayout

    def __post_init__(self) -> None:
        expected_shapes = {
            "static_image_emb": (self.layout.total_tokens, self.layout.image_dim),
            "static_pos_emb": (
                self.layout.total_tokens,
                self.layout.position_dim,
            ),
            "static_state_emb": (self.layout.total_tokens, self.layout.state_dim),
            "static_mask": (self.layout.total_tokens,),
        }
        for name, shape in expected_shapes.items():
            value = getattr(self, name)
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")

        for name in (
            "static_image_emb",
            "static_pos_emb",
            "static_state_emb",
        ):
            if getattr(self, name).dtype != np.float32:
                raise TypeError(f"{name} must be float32")
        if self.static_mask.dtype != np.bool_:
            raise TypeError("static_mask must be bool")

        block_mask = self.static_mask.reshape(
            self.layout.frame_budget, self.layout.tokens_per_frame
        )
        if np.any(block_mask.any(axis=1) != block_mask.all(axis=1)):
            raise ValueError("each frame block must be entirely valid or entirely padded")
        frame_mask = block_mask.all(axis=1)
        valid_frames = int(frame_mask.sum())
        if valid_frames != len(self.provenance):
            raise ValueError(
                "provenance length does not match valid frame count: "
                f"{len(self.provenance)} != {valid_frames}"
            )
        if not np.all(frame_mask[:valid_frames]):
            raise ValueError("valid frame blocks must be left aligned")
        if np.any(frame_mask[valid_frames:]):
            raise ValueError("padding must remain on the right")
        if tuple(item.slot for item in self.provenance) != tuple(range(valid_frames)):
            raise ValueError("provenance slots must be contiguous from zero")

        padding = ~self.static_mask
        for name in (
            "static_image_emb",
            "static_pos_emb",
            "static_state_emb",
        ):
            if np.any(getattr(self, name)[padding] != 0):
                raise ValueError(f"{name} has non-zero values in padded tokens")

        assert_no_future_leakage(self.provenance)

    @property
    def frame_mask(self) -> np.ndarray:
        return self.static_mask.reshape(
            self.layout.frame_budget, self.layout.tokens_per_frame
        ).all(axis=1)

    @property
    def memory_indices(self) -> tuple[int, ...]:
        """Ordered source indices for valid blocks.

        For mixed-episode conditions, consult ``provenance`` to disambiguate
        identical integer indices from different episodes.
        """

        return tuple(item.frame_index for item in self.provenance)

    @property
    def source_episode_ids(self) -> tuple[Hashable, ...]:
        return tuple(item.episode_id for item in self.provenance)

    @property
    def donor_provenance(self) -> tuple[FrameProvenance, ...]:
        return tuple(item for item in self.provenance if item.is_donor)

    @property
    def memory_token_count(self) -> int:
        return int(self.static_mask.sum())

    @property
    def valid_frame_count(self) -> int:
        return len(self.provenance)

    def assert_no_future(self) -> None:
        assert_no_future_leakage(self.provenance)

    def as_metadata(self) -> dict[str, Any]:
        """Return the JSON-friendly metadata needed by the probe output."""

        return {
            "condition": self.condition,
            "memory_semantics": self.memory_semantics,
            "selection_policy": self.selection_policy,
            "target_episode_id": self.target_episode_id,
            "target_timestep": self.target_timestep,
            "memory_indices": list(self.memory_indices),
            "source_episode_ids": list(self.source_episode_ids),
            "memory_token_count": self.memory_token_count,
            "donor_provenance": [
                item.as_dict() for item in self.donor_provenance
            ],
            "provenance": [item.as_dict() for item in self.provenance],
        }


@dataclass(frozen=True)
class _SelectedFrame:
    episode_id: Hashable
    frame_index: int
    role: FrameRole
    cutoff_exclusive: int


def official_even_sampling_indices(
    step_idx: int, max_frames: int = FRAME_BUDGET
) -> tuple[int, ...]:
    """Mirror RoboMME's inclusive official ``even_sampling_indices`` rule."""

    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if step_idx < 0:
        return ()
    if step_idx < max_frames:
        return tuple(range(step_idx + 1))
    return tuple(
        int(index)
        for index in np.linspace(0, step_idx, max_frames, dtype=np.int32)
    )


def strict_past_even_sampling_indices(
    timestep: int, max_frames: int = FRAME_BUDGET
) -> tuple[int, ...]:
    """Evenly sample only legal frames ``0 <= index < timestep``."""

    if timestep < 0:
        raise ValueError("timestep must be non-negative")
    return official_even_sampling_indices(timestep - 1, max_frames=max_frames)


def assert_no_future_leakage(
    provenance: Sequence[FrameProvenance | _SelectedFrame],
) -> None:
    """Assert every source frame precedes its episode-specific cutoff."""

    for item in provenance:
        if item.frame_index < 0:
            raise AssertionError(
                f"negative history frame index {item.frame_index} in episode "
                f"{item.episode_id!r}"
            )
        if item.cutoff_exclusive < 0:
            raise AssertionError(
                f"negative cutoff {item.cutoff_exclusive} for episode "
                f"{item.episode_id!r}"
            )
        if item.frame_index >= item.cutoff_exclusive:
            raise AssertionError(
                "future leakage: frame "
                f"{item.frame_index} is not before cutoff "
                f"{item.cutoff_exclusive} in episode {item.episode_id!r}"
            )


def _make_refs(
    episode_id: Hashable,
    indices: Sequence[int],
    *,
    role: FrameRole,
    cutoff_exclusive: int,
) -> list[_SelectedFrame]:
    refs = [
        _SelectedFrame(
            episode_id=episode_id,
            frame_index=int(index),
            role=role,
            cutoff_exclusive=cutoff_exclusive,
        )
        for index in indices
    ]
    assert_no_future_leakage(refs)
    return refs


def _load_feature(
    feature_source: FeatureSource, episode_id: Hashable, frame_index: int
) -> FrameFeature:
    if callable(feature_source):
        feature = feature_source(episode_id, frame_index)
    else:
        try:
            feature = feature_source[episode_id][frame_index]
        except KeyError as error:
            raise KeyError(
                f"missing feature for episode={episode_id!r}, frame={frame_index}"
            ) from error
    if not isinstance(feature, Mapping):
        raise TypeError("a frame feature must be a mapping")
    return feature


def _token_matrix(
    feature: FrameFeature,
    key: str,
    *,
    tokens_per_frame: int,
    feature_dim: int,
) -> np.ndarray:
    if key not in feature:
        raise KeyError(f"frame feature is missing {key!r}")
    value = np.asarray(feature[key])
    expected_size = tokens_per_frame * feature_dim
    if value.size != expected_size or value.shape[-1] != feature_dim:
        raise ValueError(
            f"{key} has shape {value.shape}; expected 16 tokens with "
            f"last dimension {feature_dim}"
        )
    return value.reshape(tokens_per_frame, feature_dim).astype(np.float32, copy=False)


def _state_vector(feature: FrameFeature, state_dim: int) -> np.ndarray:
    if "state_emb" not in feature:
        raise KeyError("frame feature is missing 'state_emb'")
    state = np.asarray(feature["state_emb"])
    if state.size != state_dim:
        raise ValueError(
            f"state_emb has shape {state.shape}; expected {state_dim} values"
        )
    return state.reshape(state_dim).astype(np.float32, copy=False)


def _pack_frames(
    condition: HistoryCondition,
    selected: Sequence[_SelectedFrame],
    *,
    feature_source: FeatureSource,
    target_episode_id: Hashable,
    target_timestep: int,
    layout: MemoryLayout,
    memory_semantics: str,
    selection_policy: str,
) -> HistoryTransformResult:
    if len(selected) > layout.frame_budget:
        raise ValueError(
            f"selected {len(selected)} frames for a {layout.frame_budget}-frame budget"
        )
    assert_no_future_leakage(selected)

    image = np.zeros(
        (layout.total_tokens, layout.image_dim), dtype=np.float32
    )
    position = np.zeros(
        (layout.total_tokens, layout.position_dim), dtype=np.float32
    )
    state = np.zeros(
        (layout.total_tokens, layout.state_dim), dtype=np.float32
    )
    mask = np.zeros((layout.total_tokens,), dtype=np.bool_)
    provenance: list[FrameProvenance] = []

    for slot, ref in enumerate(selected):
        feature = _load_feature(
            feature_source, ref.episode_id, ref.frame_index
        )
        start = slot * layout.tokens_per_frame
        stop = start + layout.tokens_per_frame
        image[start:stop] = _token_matrix(
            feature,
            "image_emb_4x4",
            tokens_per_frame=layout.tokens_per_frame,
            feature_dim=layout.image_dim,
        )
        position[start:stop] = _token_matrix(
            feature,
            "pos_emb_4x4",
            tokens_per_frame=layout.tokens_per_frame,
            feature_dim=layout.position_dim,
        )
        state[start:stop] = _state_vector(feature, layout.state_dim)
        mask[start:stop] = True
        provenance.append(
            FrameProvenance(
                slot=slot,
                episode_id=ref.episode_id,
                frame_index=ref.frame_index,
                role=ref.role,
                cutoff_exclusive=ref.cutoff_exclusive,
            )
        )

    return HistoryTransformResult(
        condition=condition,
        memory_semantics=memory_semantics,
        selection_policy=selection_policy,
        target_episode_id=target_episode_id,
        target_timestep=target_timestep,
        static_image_emb=image,
        static_pos_emb=position,
        static_state_emb=state,
        static_mask=mask,
        provenance=tuple(provenance),
        layout=layout,
    )


def _require_donor(
    target_episode_id: Hashable,
    donor_episode_id: Hashable | None,
    donor_timestep: int | None,
) -> tuple[Hashable, int]:
    if donor_episode_id is None:
        raise ValueError("donor_episode_id is required for this condition")
    if donor_episode_id == target_episode_id:
        raise ValueError("donor episode must differ from the target episode")
    if donor_timestep is None:
        raise ValueError("donor_timestep is required for this condition")
    if donor_timestep < 0:
        raise ValueError("donor_timestep must be non-negative")
    return donor_episode_id, donor_timestep


def _rng(seed: int | np.integer | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def build_history_condition(
    condition: HistoryCondition,
    *,
    target_episode_id: Hashable,
    timestep: int,
    feature_source: FeatureSource,
    layout: MemoryLayout = MemoryLayout(),
    seed: int | np.integer | np.random.Generator | None = 0,
    donor_episode_id: Hashable | None = None,
    donor_timestep: int | None = None,
    distractor_frames: int = 8,
) -> HistoryTransformResult:
    """Construct one fixed-shape, strict-past history condition.

    ``donor_timestep`` is an exclusive cutoff in the donor episode.  A
    cross-episode swap requires at least as many legal donor frames as the
    correct target memory so its effective token count stays matched.

    ``distractor_augmented`` reserves ``distractor_frames`` slots for evenly
    sampled donor frames.  It keeps the most recent correct frames in the
    remaining slots and appends donor blocks.  Thus the explicit crop policy
    is: reserve donor capacity, then crop the oldest correct blocks if the
    32-frame budget would be exceeded.
    """

    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(
            f"unsupported condition {condition!r}; expected one of "
            f"{SUPPORTED_CONDITIONS}"
        )
    if timestep < 0:
        raise ValueError("timestep must be non-negative")

    correct_indices = strict_past_even_sampling_indices(
        timestep, max_frames=layout.frame_budget
    )
    correct_refs = _make_refs(
        target_episode_id,
        correct_indices,
        role="target_history",
        cutoff_exclusive=timestep,
    )
    selected: list[_SelectedFrame]
    memory_semantics = "history"
    policy: str

    if condition == "correct_uniform":
        selected = correct_refs
        policy = "strict_past_official_even_sampling"

    elif condition == "zero_memory":
        selected = correct_refs
        memory_semantics = "zero_input"
        policy = "zero_all_input_features_preserve_correct_mask_and_provenance"

    elif condition == "same_episode_shuffled":
        generator = _rng(seed)
        order = generator.permutation(len(correct_refs))
        selected = [correct_refs[int(index)] for index in order]
        policy = (
            "permute_valid_frame_blocks_as_img_pos_state_units_keep_right_padding"
        )

    elif condition == "same_episode_reversed":
        selected = list(reversed(correct_refs))
        policy = (
            "reverse_valid_frame_blocks_as_img_pos_state_units_keep_right_padding"
        )

    elif condition == "random_history":
        generator = _rng(seed)
        count = len(correct_refs)
        if count == 0:
            random_indices: tuple[int, ...] = ()
        else:
            random_indices = tuple(
                sorted(
                    int(index)
                    for index in generator.choice(
                        timestep, size=count, replace=False
                    )
                )
            )
        selected = _make_refs(
            target_episode_id,
            random_indices,
            role="target_history",
            cutoff_exclusive=timestep,
        )
        policy = (
            "uniform_without_replacement_from_legal_past_then_chronological_order"
        )

    elif condition == "cross_episode_swapped":
        donor_id, donor_cutoff = _require_donor(
            target_episode_id, donor_episode_id, donor_timestep
        )
        target_count = len(correct_refs)
        if donor_cutoff < target_count:
            raise ValueError(
                "donor has fewer legal past frames than the correct memory; "
                "choose a progress-matched donor with at least "
                f"{target_count} frames before its cutoff"
            )
        donor_indices = (
            ()
            if target_count == 0
            else official_even_sampling_indices(
                donor_cutoff - 1, max_frames=target_count
            )
        )
        selected = _make_refs(
            donor_id,
            donor_indices,
            role="donor_history",
            cutoff_exclusive=donor_cutoff,
        )
        policy = (
            "replace_all_correct_blocks_with_count_matched_even_sampled_donor"
        )

    else:
        donor_id, donor_cutoff = _require_donor(
            target_episode_id, donor_episode_id, donor_timestep
        )
        if not 1 <= distractor_frames <= layout.frame_budget:
            raise ValueError(
                "distractor_frames must be between 1 and "
                f"{layout.frame_budget}"
            )
        donor_count = min(
            distractor_frames, donor_cutoff, layout.frame_budget
        )
        donor_indices = (
            ()
            if donor_count == 0
            else official_even_sampling_indices(
                donor_cutoff - 1, max_frames=donor_count
            )
        )
        donor_refs = _make_refs(
            donor_id,
            donor_indices,
            role="donor_history",
            cutoff_exclusive=donor_cutoff,
        )
        correct_capacity = layout.frame_budget - len(donor_refs)
        kept_correct = (
            correct_refs[-correct_capacity:] if correct_capacity else []
        )
        selected = [*kept_correct, *donor_refs]
        policy = (
            "reserve_even_sampled_donor_slots_keep_most_recent_correct_"
            "crop_oldest_correct_append_donor"
        )

    result = _pack_frames(
        condition,
        selected,
        feature_source=feature_source,
        target_episode_id=target_episode_id,
        target_timestep=timestep,
        layout=layout,
        memory_semantics=memory_semantics,
        selection_policy=policy,
    )
    if condition != "zero_memory":
        return result

    return HistoryTransformResult(
        condition=result.condition,
        memory_semantics=result.memory_semantics,
        selection_policy=result.selection_policy,
        target_episode_id=result.target_episode_id,
        target_timestep=result.target_timestep,
        static_image_emb=np.zeros_like(result.static_image_emb),
        static_pos_emb=np.zeros_like(result.static_pos_emb),
        static_state_emb=np.zeros_like(result.static_state_emb),
        static_mask=result.static_mask.copy(),
        provenance=result.provenance,
        layout=result.layout,
    )
