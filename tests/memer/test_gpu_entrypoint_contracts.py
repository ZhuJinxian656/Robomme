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


def test_closed_loop_tries_proven_native_sapien_then_cpu_fallback() -> None:
    script = CLOSED_LOOP.read_text()

    assert "robomme-sapien-3.0.0b1-overlay" in script
    assert "verify-sapien-overlay" in script
    assert "SAPIEN_RENDER_DEVICE=cuda" in script
    assert "SAPIEN_VULKAN_LIBRARY_PATH" in script
    assert "/workspace/zhujinxian" in script
    assert "swiftshader-chrome-151.0.7922.71" in script
    assert "falling back to workspace SwiftShader CPU Vulkan" in script
    assert '--args.render-backend="$RENDER_BACKEND"' in script
    assert "vulkan_preflight.py" in script
    assert "driver_version" in script
    policy_launch = "CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.90"
    assert script.index("--device cuda") < script.index(policy_launch)
    assert script.index("--device pci:0") < script.index(policy_launch)


def test_optional_render_backend_preserves_unset_default_and_pci_selector() -> None:
    eval_source = (REPO_ROOT / "examples/robomme/eval.py").read_text()
    runner_source = (REPO_ROOT / "examples/robomme/env_runner.py").read_text()
    resolver_source = (
        REPO_ROOT
        / "third_party/robomme_benchmark/src/robomme/env_record_wrapper/episode_config_resolver.py"
    ).read_text()

    assert 'render_backend: str = ""' in eval_source
    assert "render_backend=args.render_backend or None" in eval_source
    assert 'if backend.startswith("pci:")' in runner_source
    assert "preserve_pci_render_backend()" in runner_source
    assert 'env_kwargs["render_backend"] = render_backend' in resolver_source
