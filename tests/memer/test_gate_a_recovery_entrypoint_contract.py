from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "robomme_in_episode_gate_a_recover_1xh800.sh"
CLAMP_SCRIPT = REPO / "scripts" / "robomme_in_episode_gate_a_clamp_recover_1xh800.sh"


def test_recovery_reuses_successful_closed_loop_and_requires_one_h800() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert '[[ "${#GPU_NAMES[@]}" -eq 1 ]]' in text
    assert "expected one H800 GPU" in text
    assert "--required-gpus 1" in text
    assert 'json_status "${CLOSED_LOOP_RUN}/run_manifest.json"' in text
    assert "robomme_memer_profile_causal_2xh800.sh" not in text


def test_recovery_archives_failed_replay_and_preserves_closed_loop_audit() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "failed_run_manifest.json" in text
    assert "artifact_read_audit.jsonl" in text
    assert 'row.get("diagnostic_only") is not True' in text
    assert "failed_replay_rows_archived" in text


def test_recovery_runs_only_replay_clamp_and_gate_a_audit_on_gpu_zero() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "memer_causal_replay.py" in text
    assert "action_clamp_replay.py" in text
    assert "gate_a_audit.py" in text
    assert "CUDA_VISIBLE_DEVICES=1" not in text
    assert text.count("CUDA_VISIBLE_DEVICES=0") == 3
    assert '"training_performed":false' in text


def test_clamp_correction_reuses_replay_and_requires_one_h800() -> None:
    text = CLAMP_SCRIPT.read_text(encoding="utf-8")
    assert '[[ "${#GPU_NAMES[@]}" -eq 1 ]]' in text
    assert "expected one H800 GPU" in text
    assert "--required-gpus 1" in text
    assert "memer_causal_replay.py" not in text
    assert "reused_replay_predictions" in text
    assert "action_clamp_replay.py" in text
    assert "gate_a_audit.py" in text
    assert text.count("CUDA_VISIBLE_DEVICES=0") == 2


def test_clamp_correction_archives_only_superseded_clamp_outputs() -> None:
    text = CLAMP_SCRIPT.read_text(encoding="utf-8")
    assert "superseded_attempts" in text
    assert "previous_run_manifest.json" in text
