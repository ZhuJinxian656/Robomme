from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOSED_LOOP = REPO_ROOT / "scripts/robomme_memer_closed_loop_2xh800.sh"
OFFLINE = REPO_ROOT / "scripts/robomme_memer_offline_smoke_1xh800.sh"


def test_closed_loop_entrypoint_pins_runtime_cwd_and_history_sidecar() -> None:
    script = CLOSED_LOOP.read_text()

    assert 'cd "$REPO"' in script
    assert "symbolic-grounded-subgoal.yaml" in script
    assert 'models/config/robomme/$(<"$HISTORY_SIDECAR")' in script
    assert "closed_loop/button_unmask_ep0" in script
    assert "per_high_level_call.jsonl" in script


def test_gpu_allocation_and_method_order_are_explicit() -> None:
    offline = OFFLINE.read_text()
    closed = CLOSED_LOOP.read_text()

    assert '"${#GPU_NAMES[@]}" -eq 1' in offline
    assert '"${#GPU_NAMES[@]}" -eq 2' in closed
    oracle = closed.index("run_eval oracle")
    qwenvl = closed.index("run_eval qwenvl")
    memer = closed.index("run_eval memer")
    assert oracle < qwenvl < memer


def test_closed_loop_proves_workspace_vulkan_before_policy_restore() -> None:
    script = CLOSED_LOOP.read_text()

    assert "SAPIEN_RENDER_DEVICE=cuda" in script
    assert "SAPIEN_VULKAN_LIBRARY_PATH" in script
    assert "/workspace/zhujinxian" in script
    assert "NVIDIA_DRIVER_CAPABILITIES must include graphics" in script
    assert "vulkan_preflight.py" in script
    assert "driver_version" in script
    assert 'export LD_LIBRARY_PATH="${VULKAN_ENV[1]}' in script
    policy_launch = "CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.90"
    assert script.index('"$VULKAN_TOOL" probe') < script.index(policy_launch)
