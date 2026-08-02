from __future__ import annotations

from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "robomme_in_episode_gate_a_2xh800.sh"


def test_gate_a_entrypoint_is_strict_and_requires_clean_target_branch() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\nset -Eeuo pipefail")
    assert "codex/robomme-in-episode-causal-map-v2" in text
    assert 'status --porcelain' in text
    assert 'step_budget_semantics":"strict"' in text
    assert "MAX_STEPS=512" in text
    assert "SEED=7" in text


def test_gate_a_entrypoint_runs_only_required_closed_loop_controls() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "METHODS=memer" in text
    assert "TASKS=ButtonUnmask" in text
    assert "EPISODE_IDS=0" in text
    assert "MEMER_READ_MODE=released_full,recent_only,matched_random" in text
    assert "DIAGNOSTIC_ROOT=" in text


def test_gate_a_entrypoint_passes_readonly_names_through_env() -> None:
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    branch_assignment = next(index for index, line in enumerate(lines) if line.startswith("EXPECTED_BRANCH="))
    assert lines[branch_assignment - 1].strip().startswith("env")


def test_gate_a_entrypoint_runs_replay_clamps_and_acceptance_audit() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert "memer_causal_replay.py" in text
    assert "action_clamp_replay.py" in text
    assert "gate_a_audit.py" in text
    assert "--selected-event-drop-frame-id 120" in text
    assert "--matched-age-exclusion-window 8" in text
    assert "GATE_A_PASS=yes" in text
    assert "training_performed\":false" in text
    assert "benchmark_reproduced\":false" in text
