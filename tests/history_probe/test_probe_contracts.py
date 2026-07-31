from __future__ import annotations

from types import SimpleNamespace
import inspect

import pytest

from research.history_probe.metrics import summarize_rows
from research.history_probe.run_offline_probe import ALL_CONDITIONS
from research.history_probe.run_offline_probe import CSV_FIELDS
from research.history_probe.run_offline_probe import REQUIRED_CSV_FIELDS
from research.history_probe.run_offline_probe import ProbeError
from research.history_probe.run_offline_probe import SampleRef
from research.history_probe.run_offline_probe import Tee
from research.history_probe.run_offline_probe import _assert_fixed_history_interface
from research.history_probe.run_offline_probe import _donor_for
from research.history_probe.run_offline_probe import _execute_correct_only_phase
from research.history_probe.run_offline_probe import _new_probe_phase_manifest
from research.history_probe.run_offline_probe import _run_probe
from research.history_probe.run_offline_probe import _smoke_target_plan
from research.history_probe.run_offline_probe import _summary_run_metadata
from research.history_probe.run_offline_probe import _validate_config


def test_tee_proxies_file_interface_without_closing_borrowed_streams() -> None:
    class FakeStream:
        encoding = "utf-8"

        def __init__(self, *, tty: bool, descriptor: int):
            self.tty = tty
            self.descriptor = descriptor
            self.text = ""
            self.flush_count = 0
            self.closed = False

        def write(self, text: str) -> int:
            self.text += text
            return len(text)

        def flush(self) -> None:
            self.flush_count += 1

        def isatty(self) -> bool:
            return self.tty

        def fileno(self) -> int:
            return self.descriptor

    primary = FakeStream(tty=True, descriptor=17)
    log = FakeStream(tty=False, descriptor=18)
    tee = Tee(primary, log)

    assert tee.isatty() is True
    assert tee.fileno() == 17
    assert tee.encoding == "utf-8"
    assert tee.write("probe") == 5
    tee.flush()
    tee.close()

    assert primary.text == log.text == "probe"
    assert primary.closed is False
    assert log.closed is False


def test_module_jit_treats_train_as_static_for_python_control_flow() -> None:
    from flax import nnx
    import jax.numpy as jnp

    from openpi.shared import nnx_utils

    class BranchingModule(nnx.Module):
        def choose(self, value, *, train: bool = False):
            if train:
                return value + 1
            return value - 1

    module = BranchingModule()
    compiled = nnx_utils.module_jit(
        module.choose, static_argnames=("train",)
    )

    assert int(compiled(jnp.asarray(3), train=False)) == 2
    assert int(compiled(jnp.asarray(3), train=True)) == 4


def _ref(
    sample_index: int,
    epis_idx: int,
    *,
    task: str = "PickXtimes",
    difficulty: str | None = "medium",
    step_idx: int = 40,
    num_timesteps: int = 100,
) -> SampleRef:
    return SampleRef(
        sample_index=sample_index,
        epis_idx=epis_idx,
        step_idx=step_idx,
        task_name=task,
        difficulty=difficulty,
        split="train",
        num_timesteps=num_timesteps,
        keyframe_indices=(),
    )


def test_donor_prefers_same_difficulty_before_nearest_progress() -> None:
    target = _ref(1, 10, step_idx=50)
    nearest_wrong_difficulty = _ref(
        2, 20, difficulty="hard", step_idx=50
    )
    farther_same_difficulty = _ref(
        3, 30, difficulty="medium", step_idx=60
    )

    assert _donor_for(
        target, [target, nearest_wrong_difficulty, farther_same_difficulty]
    ) == farther_same_difficulty


def test_donor_safely_falls_back_within_same_task() -> None:
    target = _ref(1, 10, difficulty="medium", step_idx=50)
    fallback = _ref(2, 20, difficulty="hard", step_idx=52)
    wrong_task = _ref(3, 30, task="VideoPlaceOrder", step_idx=50)

    assert _donor_for(target, [target, fallback, wrong_task]) == fallback


def test_donor_rejects_cross_task_or_too_short_fallback() -> None:
    target = _ref(1, 10, step_idx=50)
    wrong_task = _ref(2, 20, task="VideoPlaceOrder", step_idx=50)
    too_short = _ref(3, 30, step_idx=31)

    with pytest.raises(ProbeError, match="same canonical task"):
        _donor_for(target, [target, wrong_task, too_short])


def test_min_timestep_contract_is_32() -> None:
    config = {
        "require_jax_gpu": True,
        "no_train": True,
        "batch_size": 1,
        "num_workers": 0,
        "max_samples": 1,
        "smoke_correct_samples": 1,
        "seeds": [0],
        "scan_limit": 50_000,
        "min_timestep": 31,
        "distractor_frames": 8,
        "conditions": list(ALL_CONDITIONS),
        "tasks": ["PickXtimes"],
        "run_name": "contract-test",
    }

    with pytest.raises(ProbeError, match="at least 32"):
        _validate_config(config)


def test_correct_only_phase_precedes_probe_and_returns_reusable_cache() -> None:
    targets = [_ref(index, index + 100) for index in range(1, 4)]
    smoke_targets = _smoke_target_plan(targets, 2)
    events: list[tuple[str, int]] = []

    def run_smoke(target: SampleRef) -> object:
        events.append(("smoke", target.sample_index))
        return {"sample_index": target.sample_index}

    cache = _execute_correct_only_phase(smoke_targets, run_smoke)
    events.append(("smoke_completed", len(cache)))
    reused: list[object | None] = []
    for target in targets:
        events.append(("probe", target.sample_index))
        reused.append(cache.get(target.sample_index))

    assert events == [
        ("smoke", 1),
        ("smoke", 2),
        ("smoke_completed", 2),
        ("probe", 1),
        ("probe", 2),
        ("probe", 3),
    ]
    assert reused[0] is cache[1]
    assert reused[1] is cache[2]
    assert reused[2] is None


def test_correct_only_phase_failure_stops_before_probe() -> None:
    targets = [_ref(index, index + 100) for index in range(1, 4)]
    smoke_targets = _smoke_target_plan(targets, 2)
    events: list[tuple[str, int]] = []

    def run_smoke(target: SampleRef) -> object:
        events.append(("smoke", target.sample_index))
        if target.sample_index == 2:
            raise ProbeError("synthetic smoke failure")
        return object()

    with pytest.raises(ProbeError, match="synthetic smoke failure"):
        _execute_correct_only_phase(smoke_targets, run_smoke)

    assert events == [("smoke", 1), ("smoke", 2)]


def test_phase_manifest_contract_and_csv_creation_order() -> None:
    targets = [_ref(index, index + 100) for index in range(1, 3)]
    phases = _new_probe_phase_manifest(targets, 7, ALL_CONDITIONS)

    smoke = phases["correct_only_smoke"]
    probe = phases["all_conditions_probe"]
    assert smoke["status"] == "running"
    assert smoke["completed"] is False
    assert smoke["required_before_probe"] is True
    assert smoke["selected_sample_indices"] == [1, 2]
    assert smoke["seed"] == 7
    assert smoke["condition"] == "correct_uniform"
    assert smoke["records"] == []
    assert probe["status"] == "not_started"
    assert probe["started_after_correct_only_smoke"] is False
    assert probe["conditions"] == list(ALL_CONDITIONS)

    source = inspect.getsource(_run_probe)
    assert source.index("_execute_correct_only_phase") < source.index(
        'csv_path.open("x"'
    )

    manifest = {"phases": phases}
    config = {
        "run_name": "phase-contract",
        "seeds": [7],
        "conditions": list(ALL_CONDITIONS),
    }
    with pytest.raises(ProbeError, match="smoke completes"):
        _summary_run_metadata(config, manifest)
    smoke["status"] = "completed"
    smoke["completed"] = True
    smoke["records"] = [
        {
            "sample_index": 1,
            "seed": 7,
            "flow_matching_loss": 1.25,
            "official_parity_max_abs_error": 0.0,
        }
    ]
    probe["status"] = "completed"
    metadata = _summary_run_metadata(config, manifest)
    assert metadata["correct_only_smoke"]["records"] == smoke["records"]
    assert metadata["all_conditions_probe"]["status"] == "completed"


def test_smoke_target_plan_requires_distinct_targets() -> None:
    duplicate = [_ref(1, 100), _ref(1, 101)]
    with pytest.raises(ProbeError, match="distinct samples"):
        _smoke_target_plan(duplicate, 2)


def test_required_csv_contract_is_present() -> None:
    assert REQUIRED_CSV_FIELDS <= set(CSV_FIELDS)
    assert {"donor_difficulty", "donor_difficulty_match"} <= set(CSV_FIELDS)


def test_fixed_history_interface_rejects_non_512_rows() -> None:
    layout = SimpleNamespace(
        total_tokens=512,
        image_dim=4,
        position_dim=3,
        state_dim=2,
    )
    correct = SimpleNamespace(
        condition="correct_uniform",
        memory_token_count=512,
        valid_frame_count=32,
        static_image_emb=SimpleNamespace(shape=(512, 4)),
        static_pos_emb=SimpleNamespace(shape=(512, 3)),
        static_state_emb=SimpleNamespace(shape=(512, 2)),
        static_mask=SimpleNamespace(shape=(512,)),
    )
    invalid = SimpleNamespace(
        condition="zero_memory",
        memory_token_count=496,
        valid_frame_count=31,
        static_image_emb=SimpleNamespace(shape=(512, 4)),
        static_pos_emb=SimpleNamespace(shape=(512, 3)),
        static_state_emb=SimpleNamespace(shape=(512, 2)),
        static_mask=SimpleNamespace(shape=(512,)),
    )

    with pytest.raises(ProbeError, match="exactly 512"):
        _assert_fixed_history_interface(invalid, correct, layout)


def _metric_row(
    condition: str,
    *,
    sample_index: int,
    task: str,
    progress: float,
    near_keyframe: bool,
    comparison_loss: float,
    correct_loss: float,
) -> dict[str, object]:
    return {
        "sample_index": sample_index,
        "seed": 0,
        "condition": condition,
        "task": task,
        "difficulty": "medium",
        "progress": progress,
        "near_keyframe": near_keyframe,
        "flow_loss": comparison_loss,
        "correct_flow_loss": correct_loss,
        "flow_loss_delta_vs_correct": comparison_loss - correct_loss,
        "prediction_l2_delta_vs_correct": 2.0,
        "prediction_rmse_delta_vs_correct": 0.5,
        "prediction_cosine_distance_vs_correct": 0.25,
    }


def test_synthetic_metrics_emit_five_explicit_contrasts_and_subgroups() -> None:
    conditions_and_gaps = {
        "zero_memory": 1.0,
        "cross_episode_swapped": 2.0,
        "same_episode_shuffled": 3.0,
        "same_episode_reversed": 4.0,
        "distractor_augmented": 5.0,
    }
    expected_contrasts = {
        "correct_vs_zero": 1.0,
        "correct_vs_swapped": 2.0,
        "correct_vs_shuffled": 3.0,
        "correct_vs_reversed": 4.0,
        "correct_vs_distractor": 5.0,
    }
    rows: list[dict[str, object]] = []
    for sample_index, (task, progress, near) in enumerate(
        (
            ("PickXtimes", 0.20, False),
            ("VideoPlaceOrder", 0.80, True),
        ),
        start=1,
    ):
        rows.append(
            _metric_row(
                "correct_uniform",
                sample_index=sample_index,
                task=task,
                progress=progress,
                near_keyframe=near,
                comparison_loss=10.0,
                correct_loss=10.0,
            )
        )
        for condition, gap in conditions_and_gaps.items():
            rows.append(
                _metric_row(
                    condition,
                    sample_index=sample_index,
                    task=task,
                    progress=progress,
                    near_keyframe=near,
                    comparison_loss=10.0 + gap,
                    correct_loss=10.0,
                )
            )

    summary = summarize_rows(rows)

    assert set(summary["contrasts"]) == set(expected_contrasts)
    for name, expected_gap in expected_contrasts.items():
        contrast = summary["contrasts"][name]
        assert contrast["delta_orientation"] == "comparison_minus_correct"
        assert contrast["overall"]["rows"] == 2
        assert (
            contrast["overall"]["flow_loss_gap_comparison_minus_correct"]["mean"]
            == pytest.approx(expected_gap)
        )
        assert len(contrast["groups"]["task"]) == 2
        assert len(contrast["groups"]["progress"]) == 2
        assert len(contrast["groups"]["near_keyframe"]) == 2
