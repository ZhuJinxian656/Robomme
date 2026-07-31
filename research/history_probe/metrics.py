"""Pure-Python aggregation helpers for the RoboMME history probe.

This module intentionally does not import JAX, Flax, or the RoboMME model.
It can therefore be tested on a CPU login node without initializing an
accelerator runtime.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
import statistics
from typing import Any


NUMERIC_METRICS: tuple[str, ...] = (
    "flow_loss",
    "flow_loss_delta_vs_correct",
    "prediction_l2_delta_vs_correct",
    "prediction_rmse_delta_vs_correct",
    "prediction_cosine_distance_vs_correct",
)

CONTRAST_CONDITIONS: tuple[tuple[str, str], ...] = (
    ("correct_vs_zero", "zero_memory"),
    ("correct_vs_swapped", "cross_episode_swapped"),
    ("correct_vs_shuffled", "same_episode_shuffled"),
    ("correct_vs_reversed", "same_episode_reversed"),
    ("correct_vs_distractor", "distractor_augmented"),
)

CONTRAST_METRICS: tuple[str, ...] = (
    "correct_flow_loss",
    "comparison_flow_loss",
    "flow_loss_gap_comparison_minus_correct",
    "prediction_l2_delta_vs_correct",
    "prediction_rmse_delta_vs_correct",
    "prediction_cosine_distance_vs_correct",
)


def progress_bin(progress: Any) -> str:
    """Return a stable quartile label, or ``unavailable``."""

    try:
        value = float(progress)
    except (TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(value):
        return "unavailable"
    value = min(max(value, 0.0), 1.0)
    if value < 0.25:
        return "q1_[0,.25)"
    if value < 0.50:
        return "q2_[.25,.50)"
    if value < 0.75:
        return "q3_[.50,.75)"
    return "q4_[.75,1]"


def annotation_label(value: Any) -> str:
    """Normalize optional categorical annotations without inventing values."""

    if value is None:
        return "unavailable"
    if isinstance(value, float) and not math.isfinite(value):
        return "unavailable"
    text = str(value).strip()
    return text if text and text.lower() not in {"none", "nan"} else "unavailable"


def _finite_values(rows: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def _describe(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sample_keys = {
        (row.get("sample_index"), row.get("seed"))
        for row in rows
    }
    result: dict[str, Any] = {
        "rows": len(rows),
        "distinct_sample_seed_pairs": len(sample_keys),
    }
    for metric in NUMERIC_METRICS:
        result[metric] = _describe(_finite_values(rows, metric))
    return result


def _group(
    rows: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        labels: list[str] = []
        for key in keys:
            if key == "progress_bin":
                labels.append(progress_bin(row.get("progress")))
            else:
                labels.append(annotation_label(row.get(key)))
        buckets[tuple(labels)].append(row)

    grouped: list[dict[str, Any]] = []
    for labels, bucket in sorted(buckets.items()):
        item = {key: label for key, label in zip(keys, labels, strict=True)}
        item.update(_aggregate_rows(bucket))
        grouped.append(item)
    return grouped


def _availability(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    available = sum(annotation_label(row.get(key)) != "unavailable" for row in rows)
    total = len(rows)
    return {
        "status": (
            "available"
            if total and available == total
            else "partially_available"
            if available
            else "unavailable"
        ),
        "available_rows": available,
        "total_rows": total,
    }


def _contrast_aggregate(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "rows": len(rows),
        "distinct_sample_seed_pairs": len(
            {
                (row.get("sample_index"), row.get("seed"))
                for row in rows
            }
        ),
    }
    for metric in CONTRAST_METRICS:
        result[metric] = _describe(_finite_values(rows, metric))
    return result


def _contrast_group(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        label = (
            progress_bin(row.get("progress"))
            if key == "progress_bin"
            else annotation_label(row.get(key))
        )
        buckets[label].append(row)
    return [
        {key: label, **_contrast_aggregate(bucket)}
        for label, bucket in sorted(buckets.items())
    ]


def _contrast_summary(
    rows: Sequence[Mapping[str, Any]],
    comparison_condition: str,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for row in rows:
        if row.get("condition") != comparison_condition:
            continue
        record = dict(row)
        try:
            comparison_loss = float(row["flow_loss"])
            correct_loss = float(row["correct_flow_loss"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if math.isfinite(comparison_loss) and math.isfinite(correct_loss):
                record["comparison_flow_loss"] = comparison_loss
                record["correct_flow_loss"] = correct_loss
                record["flow_loss_gap_comparison_minus_correct"] = (
                    comparison_loss - correct_loss
                )
        records.append(record)
    return {
        "baseline_condition": "correct_uniform",
        "comparison_condition": comparison_condition,
        "delta_orientation": "comparison_minus_correct",
        "overall": _contrast_aggregate(records),
        "groups": {
            "task": _contrast_group(records, "task"),
            "progress": _contrast_group(records, "progress_bin"),
            "near_keyframe": _contrast_group(records, "near_keyframe"),
        },
    }


def summarize_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    run_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the required condition/task/progress/keyframe summaries.

    Missing progress or keyframe annotations are retained under an explicit
    ``unavailable`` bucket.  The function never infers either annotation.
    """

    materialized = [dict(row) for row in rows]
    distinct_samples = {
        row.get("sample_index")
        for row in materialized
        if row.get("sample_index") is not None
    }
    summary: dict[str, Any] = {
        "schema_version": 1,
        "training_performed": False,
        "row_count": len(materialized),
        "distinct_sample_count": len(distinct_samples),
        "annotation_availability": {
            "task": _availability(materialized, "task"),
            "difficulty": _availability(materialized, "difficulty"),
            "progress": _availability(materialized, "progress"),
            "near_keyframe": _availability(materialized, "near_keyframe"),
        },
        "overall": _aggregate_rows(materialized),
        "groups": {
            "condition": _group(materialized, ("condition",)),
            "condition_task": _group(materialized, ("condition", "task")),
            "condition_progress": _group(
                materialized, ("condition", "progress_bin")
            ),
            "condition_near_keyframe": _group(
                materialized, ("condition", "near_keyframe")
            ),
        },
        "contrasts": {
            name: _contrast_summary(materialized, condition)
            for name, condition in CONTRAST_CONDITIONS
        },
    }
    if run_metadata:
        summary["run"] = dict(run_metadata)
    return summary
