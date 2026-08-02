from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLOSED_LOOP = REPO_ROOT / "scripts/robomme_memer_closed_loop_2xh800.sh"
OFFLINE = REPO_ROOT / "scripts/robomme_memer_offline_smoke_1xh800.sh"
PROFILE = REPO_ROOT / "scripts/robomme_memer_profile_causal_2xh800.sh"
FULL_PROFILE = REPO_ROOT / "scripts/robomme_memer_profile_causal_full_2xh800.sh"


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
        REPO_ROOT / "third_party/robomme_benchmark/src/robomme/env_record_wrapper/episode_config_resolver.py"
    ).read_text()

    assert 'render_backend: str = ""' in eval_source
    assert "render_backend=args.render_backend or None" in eval_source
    assert 'if backend.startswith("pci:")' in runner_source
    assert "preserve_pci_render_backend()" in runner_source
    assert 'env_kwargs["render_backend"] = render_backend' in resolver_source


def test_profile_runner_enforces_allocation_isolation_and_gpu_roles() -> None:
    script = PROFILE.read_text()

    assert 'readonly REQUIRED_GPUS="${REQUIRED_GPUS:-2}"' in script
    assert 'readonly POLICY_GPU_INDEX="${POLICY_GPU_INDEX:-0}"' in script
    assert 'readonly EVALUATOR_GPU_INDEX="${EVALUATOR_GPU_INDEX:-1}"' in script
    assert '"${#GPU_NAMES[@]}" -eq "$REQUIRED_GPUS"' in script
    assert '[[ "$gpu" == *H800* ]]' in script
    assert 'XLA_PYTHON_CLIENT_MEM_FRACTION="$POLICY_MEM_FRACTION"' in script
    assert 'CUDA_VISIBLE_DEVICES="$EVALUATOR_GPU_INDEX" "$SIM_PYTHON"' in script
    assert "${RUN_DIR}/runs/${condition_name}/${task}/ep${episode}" in script
    assert script.index("wait_for_server") < script.index('for method in "${method_list[@]}"')
    for name in (
        "METHODS",
        "TASKS",
        "EPISODE_IDS",
        "SEED",
        "MAX_STEPS",
        "STEP_BUDGET_SEMANTICS",
        "MEMER_READ_MODE",
        "MEMER_INTERVENTION_SEED",
        "RUN_NAME",
        "OUTPUT_ROOT",
    ):
        assert f"${{{name}:-" in script


def test_profile_runner_tracks_groundsg_warm_state_across_conditions() -> None:
    script = PROFILE.read_text()

    assert "LOW_LEVEL_SERVER_WARM=false" in script
    assert "--args.low-level-server-already-warm" in script
    assert "LOW_LEVEL_SERVER_WARM=true" in script
    assert '"groundsg_server_already_warm": sys.argv[15] == "true"' in script


def test_full_profile_entrypoint_keeps_goal_to_button_unmask_episode_zero() -> None:
    script = FULL_PROFILE.read_text()

    assert "METHODS=oracle,qwenvl,memer" in script
    assert "/usr/bin/env METHODS=oracle,qwenvl,memer" in script
    assert "TASKS=ButtonUnmask EPISODE_IDS=0" in script
    assert "MAX_STEPS=256" in script
    assert "STEP_BUDGET_SEMANTICS=released MEMER_READ_MODE=released_full" in script
    assert "METHODS=memer TASKS=ButtonUnmask EPISODE_IDS=0" in script
    assert "/usr/bin/env METHODS=memer TASKS=ButtonUnmask EPISODE_IDS=0" in script
    assert "MAX_STEPS=512" in script
    assert "STEP_BUDGET_SEMANTICS=strict" in script
    assert "MEMER_READ_MODE=released_full,recent_only,matched_random" in script
    assert "memer_causal_replay.py" in script
    assert "generate_assessments.py" in script
