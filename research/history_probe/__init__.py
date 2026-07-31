"""Pure NumPy utilities for the RoboMME history-causality probe."""

from .history_transforms import FRAME_BUDGET
from .history_transforms import SUPPORTED_CONDITIONS
from .history_transforms import TOKENS_PER_FRAME
from .history_transforms import FrameProvenance
from .history_transforms import HistoryTransformResult
from .history_transforms import MemoryLayout
from .history_transforms import assert_no_future_leakage
from .history_transforms import build_history_condition
from .history_transforms import official_even_sampling_indices
from .history_transforms import strict_past_even_sampling_indices

__all__ = [
    "FRAME_BUDGET",
    "SUPPORTED_CONDITIONS",
    "TOKENS_PER_FRAME",
    "FrameProvenance",
    "HistoryTransformResult",
    "MemoryLayout",
    "assert_no_future_leakage",
    "build_history_condition",
    "official_even_sampling_indices",
    "strict_past_even_sampling_indices",
]
