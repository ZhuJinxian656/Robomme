from __future__ import annotations

import json
from pathlib import Path

from research.memer_repro.performance_trace import PerformanceTrace


def test_nested_spans_record_required_monotonic_fields(tmp_path: Path) -> None:
    output = tmp_path / "timing_events.jsonl"
    trace = PerformanceTrace(
        output,
        run_id="unit-test",
        method="memer",
        task="ButtonUnmask",
        episode_id=0,
        model_seed=7,
    )
    with trace.span("episode.total") as parent:
        with trace.span(
            "episode.qwen_infer",
            action_step=16,
            high_level_call_index=1,
            metadata={"image_count": 9},
        ):
            pass

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["component"] for record in records] == [
        "episode.qwen_infer",
        "episode.total",
    ]
    child, total = records
    assert child["parent_span_id"] == parent.span_id
    assert total["parent_span_id"] is None
    assert child["start_perf_ns"] <= child["end_perf_ns"]
    assert child["duration_sec"] >= 0
    assert child["metadata"] == {"image_count": 9}
    required = {
        "schema_version",
        "run_id",
        "span_id",
        "parent_span_id",
        "component",
        "method",
        "task",
        "episode_id",
        "model_seed",
        "action_step",
        "high_level_call_index",
        "start_perf_ns",
        "end_perf_ns",
        "duration_sec",
        "metadata",
    }
    assert set(child) == required


def test_disabled_trace_preserves_context_manager_behavior() -> None:
    trace = PerformanceTrace(None, run_id="disabled")
    with trace.span("episode.total") as span:
        span.metadata["completed"] = True
    assert span.metadata["completed"] is True
