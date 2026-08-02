#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly POLICY_PYTHON="${POLICY_PYTHON:-${WORK_ROOT}/envs/robomme-policy/bin/python}"
readonly SIM_PYTHON="${SIM_PYTHON:-${WORK_ROOT}/envs/robomme-sim/bin/python}"
readonly POLICY_CKPT="${POLICY_CKPT:-${REPO}/runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999}"
readonly QWEN_BASE="${QWEN_BASE:-${WORK_ROOT}/checkpoints/Qwen/Qwen3-VL-4B-Instruct}"
readonly QWEN_ADAPTER="${QWEN_ADAPTER:-${REPO}/runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200}"
readonly MEMER_ADAPTER="${MEMER_ADAPTER:-${REPO}/runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_memer_profile_causal}"
readonly RUN_NAME="${RUN_NAME:-profile-$(date -u +%Y%m%dT%H%M%SZ)}"
readonly RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
readonly METHODS="${METHODS:-oracle,qwenvl,memer}"
readonly TASKS="${TASKS:-ButtonUnmask}"
readonly EPISODE_IDS="${EPISODE_IDS:-0}"
readonly SEED="${SEED:-7}"
readonly MAX_STEPS="${MAX_STEPS:-256}"
readonly STEP_BUDGET_SEMANTICS="${STEP_BUDGET_SEMANTICS:-released}"
readonly MEMER_READ_MODE="${MEMER_READ_MODE:-released_full}"
readonly MEMER_INTERVENTION_SEED="${MEMER_INTERVENTION_SEED:-7}"
readonly MEMER_LATEST_K="${MEMER_LATEST_K:-4}"
readonly MEMER_MATCHED_AGE_EXCLUSION_WINDOW="${MEMER_MATCHED_AGE_EXCLUSION_WINDOW:-8}"
readonly MEMER_SELECTED_EVENT_DROP_FRAME_ID="${MEMER_SELECTED_EVENT_DROP_FRAME_ID:-}"
readonly DIAGNOSTIC_ROOT="${DIAGNOSTIC_ROOT:-}"
readonly PORT="${PORT:-18141}"
readonly REQUIRED_GPUS="${REQUIRED_GPUS:-2}"
readonly POLICY_GPU_INDEX="${POLICY_GPU_INDEX:-0}"
readonly EVALUATOR_GPU_INDEX="${EVALUATOR_GPU_INDEX:-1}"
readonly POLICY_MEM_FRACTION="${POLICY_MEM_FRACTION:-0.90}"
readonly PROFILE_ENTRYPOINT="${PROFILE_ENTRYPOINT:-${REPO}/scripts/robomme_memer_profile_causal_2xh800.sh}"
readonly PINNED_UPSTREAM="ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
readonly REQUIRED_BASE="bac936bcfbedbc0f1f179e3f2d976e1d68ee9250"
readonly EXPECTED_BRANCH="${EXPECTED_BRANCH:-codex/robomme-memer-profile-causal-v1}"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
readonly TRACE_TOOL="${REPO}/research/memer_repro/performance_trace.py"
readonly RESOURCE_TOOL="${REPO}/research/memer_repro/resource_sampler.py"
readonly VALIDATE_TOOL="${REPO}/research/memer_repro/validate_profile_condition.py"
readonly SUMMARY_TOOL="${REPO}/research/memer_repro/summarize_performance.py"
readonly VULKAN_TOOL="${REPO}/research/memer_repro/vulkan_preflight.py"
readonly SAPIEN_OVERLAY="${WORK_ROOT}/envs/robomme-sapien-3.0.0b1-overlay"
readonly SAPIEN_SITE="${SAPIEN_OVERLAY}/lib/python3.11/site-packages"
readonly SAPIEN_VULKAN_DIR="${SAPIEN_SITE}/sapien/vulkan_library"
readonly SAPIEN_OVERLAY_MANIFEST_SHA256="3f4821366c9363c4e4a5590728d9bf94853ed1fd28fb7084c288f06485e9f0a9"
readonly SWIFTSHADER_DIR="${WORK_ROOT}/envs/swiftshader-chrome-151.0.7922.71"
readonly SWIFTSHADER_LIB_SHA256="bb4ad8daddfcaac69154f498c16242cc581f8289350cb0ab0e4822a4dd23724c"
readonly SWIFTSHADER_ICD_SHA256="c9eef28b6b984fec220ef0abfecc40b502d46946706e47bfe97707027cb818bd"

SERVER_PID=""
ROOT_SAMPLER_PID=""
CONDITION_SAMPLER_PID=""
EVALUATOR_PID=""
JOB_STATUS="failed"
RENDER_BACKEND=""
RENDERER=""
SOURCE_COMMIT=""
LOW_LEVEL_SERVER_WARM=false

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

stop_pid() {
    local pid="$1"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}

cleanup() {
    stop_pid "$EVALUATOR_PID"
    stop_pid "$CONDITION_SAMPLER_PID"
    stop_pid "$ROOT_SAMPLER_PID"
    stop_pid "$SERVER_PID"
}

finalize() {
    local exit_code="$?"
    set +e
    cleanup
    if [[ -f "${RUN_DIR}/run_manifest.json" ]]; then
        "$SIM_PYTHON" "$MANIFEST_TOOL" finish \
            --run-dir "$RUN_DIR" --status "$JOB_STATUS" --exit-code "$exit_code"
    fi
}

trace_begin() {
    local events="$1" token="$2" component="$3" run_id="$4" parent="${5:-}"
    local command=("$SIM_PYTHON" "$TRACE_TOOL" begin --events "$events"
                   --token "$token" --run-id "$run_id" --component "$component")
    if [[ -n "$parent" ]]; then
        command+=(--parent-token "$parent")
    fi
    "${command[@]}" >/dev/null
}

trace_finish() {
    "$SIM_PYTHON" "$TRACE_TOOL" finish --token "$1" >/dev/null
}

wait_for_server() {
    local attempt
    for attempt in $(seq 1 300); do
        kill -0 "$SERVER_PID" 2>/dev/null || die "policy server exited; inspect policy_server.log"
        if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return
        fi
        sleep 1
    done
    die "policy server did not listen within 300 seconds"
}

validate_csv() {
    local kind="$1" value="$2" pattern="$3"
    [[ "$value" =~ $pattern ]] || die "$kind contains unsupported characters: $value"
}

condition_metadata() {
    "$SIM_PYTHON" - "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" \
        "$POLICY_CKPT" "$QWEN_BASE" "$QWEN_ADAPTER" "$MEMER_ADAPTER" "$RENDERER" "$LOW_LEVEL_SERVER_WARM" \
        "$POLICY_GPU_INDEX" "$EVALUATOR_GPU_INDEX" "$REQUIRED_GPUS" <<'PY'
import json
import sys
method, mode, task = sys.argv[1:4]
payload = {
    "task": task,
    "episode": int(sys.argv[4]),
    "seed": int(sys.argv[5]),
    "method": method,
    "memer_read_mode": mode if method == "memer" else None,
    "memer_intervention_seed": int(sys.argv[9]) if method == "memer" else None,
    "requested_max_steps": int(sys.argv[6]),
    "effective_action_limit": int(sys.argv[7]),
    "step_budget_semantics": sys.argv[8],
    "qwen_model_reused": False,
    "groundsg_server_already_warm": sys.argv[15] == "true",
    "qwen_load_state": "cold_loaded_in_isolated_evaluator" if method in {"qwenvl", "memer"} else "not_applicable",
    "gpu_assignment": {
        "groundsg": int(sys.argv[16]),
        "simulator_and_qwen": int(sys.argv[17]),
        "visible_gpu_count": int(sys.argv[18]),
    },
    "checkpoint_paths": {
        "groundsg": sys.argv[10], "qwen_base": sys.argv[11],
        "qwenvl_adapter": sys.argv[12], "memer_adapter": sys.argv[13],
    },
    "checkpoint_revisions": {
        "groundsg": "5db4d53ddb98c7f80cab08792dd53d985d712ab1",
        "qwen_base": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "qwenvl_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
        "memer_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
    },
    "renderer": sys.argv[14],
    "attention_implementation": "sdpa",
    "actual_action_count": None,
    "wall_clock_duration_sec": None,
}
print(json.dumps(payload, sort_keys=True))
PY
}

run_condition() {
    local method="$1" mode="$2" task="$3" episode="$4"
    local condition_name="$method"
    if [[ "$method" == "memer" ]]; then
        condition_name="memer_${mode}"
    fi
    local condition_dir="${RUN_DIR}/runs/${condition_name}/${task}/ep${episode}"
    local run_id="${RUN_NAME}-${condition_name}-${task}-ep${episode}"
    local events="${condition_dir}/timing_events.jsonl"
    local high_log="${condition_dir}/per_high_level_call.jsonl"
    local evaluator_pid_file="${condition_dir}/evaluator.pid"
    local effective_limit="$MAX_STEPS"
    if [[ "$STEP_BUDGET_SEMANTICS" == "released" ]]; then
        effective_limit="$((MAX_STEPS + 1))"
    fi
    [[ ! -e "$condition_dir" ]] || die "condition directory already exists: $condition_dir"
    mkdir -p "$condition_dir"
    local metadata
    metadata="$(condition_metadata "$method" "$mode" "$task" "$episode" "$SEED" \
        "$MAX_STEPS" "$effective_limit" "$STEP_BUDGET_SEMANTICS" "$MEMER_INTERVENTION_SEED")"
    "$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$condition_dir" \
        --stage profiled_closed_loop_condition --source-commit "$SOURCE_COMMIT" \
        --required-gpus "$REQUIRED_GPUS" --entrypoint "$PROFILE_ENTRYPOINT" \
        --metadata-json "$metadata"

    "$SIM_PYTHON" "$RESOURCE_TOOL" --output "${condition_dir}/resource_samples.jsonl" \
        --run-id "$run_id" --policy-pid "$SERVER_PID" \
        --evaluator-pid-file "$evaluator_pid_file" --interval-sec 1.0 \
        >"${condition_dir}/resource_sampler.log" 2>&1 &
    CONDITION_SAMPLER_PID="$!"

    local eval_args=(
        --args.host=127.0.0.1 --args.port="$PORT"
        --args.only-tasks="$task" --args.episode-ids="$episode"
        --args.max-episodes-per-task=1 --args.max-steps="$MAX_STEPS"
        --args.step-budget-semantics="$STEP_BUDGET_SEMANTICS"
        --args.save-dir="${condition_dir}/evaluation" --args.overwrite
        --args.policy-name=groundsg --args.model-ckpt-id=79999 --args.model-seed="$SEED"
        --args.subgoal-type=grounded_subgoal --args.render-backend="$RENDER_BACKEND"
        --args.per-episode-log="${condition_dir}/episode.jsonl"
        --args.per-high-level-call-log="$high_log"
        --args.timing-events-log="$events" --args.run-id="$run_id"
        --args.method-name="$method" --args.gpu-device="physical_gpu_${EVALUATOR_GPU_INDEX}_visible_as_cuda_0"
    )
    if [[ "$LOW_LEVEL_SERVER_WARM" == true ]]; then
        eval_args+=(--args.low-level-server-already-warm)
    fi
    case "$method" in
        oracle)
            eval_args+=(--args.use-oracle)
            ;;
        qwenvl)
            eval_args+=(--args.use-qwenvl
                --args.qwenvl-groundSG-adapter-path="$QWEN_ADAPTER"
                --args.qwen-base-model-path="$QWEN_BASE" --args.qwen-attn-impl=sdpa)
            ;;
        memer)
            eval_args+=(--args.use-memer --args.memer-adapter-path="$MEMER_ADAPTER"
                --args.qwen-base-model-path="$QWEN_BASE" --args.qwen-attn-impl=sdpa
                --args.memer-implementation=robomme_exact --args.keep-memer-artifacts
                --args.memer-read-mode="$mode"
                --args.memer-intervention-seed="$MEMER_INTERVENTION_SEED"
                --args.memer-latest-k="$MEMER_LATEST_K"
                --args.memer-matched-age-exclusion-window="$MEMER_MATCHED_AGE_EXCLUSION_WINDOW"
                --args.memer-selected-event-drop-frame-id="$MEMER_SELECTED_EVENT_DROP_FRAME_ID")
            ;;
        *) die "unsupported method: $method" ;;
    esac
    if [[ -n "$DIAGNOSTIC_ROOT" ]]; then
        eval_args+=(
            --args.artifact-read-audit-log="${DIAGNOSTIC_ROOT}/episode_isolation/artifact_read_audit.jsonl"
            --args.initialization-audit-log="${DIAGNOSTIC_ROOT}/episode_isolation/initialization_audits.jsonl"
            --args.reset-audit-log="${DIAGNOSTIC_ROOT}/episode_isolation/reset_audits.jsonl"
            --args.experience-record-root="${DIAGNOSTIC_ROOT}/experience_records"
            --args.source-commit="$SOURCE_COMMIT"
            --args.checkpoint-revisions-json='{"groundsg":"5db4d53ddb98c7f80cab08792dd53d985d712ab1","memer_adapter":"a243356b18a33a8b812be06952e49d239e8e614d","qwen_base":"ebb281ec70b05090aa6165b016eac8ec08e71b17","qwenvl_adapter":"a243356b18a33a8b812be06952e49d239e8e614d"}'
            --args.run-manifest-path="${condition_dir}/run_manifest.json"
        )
    fi

    CUDA_VISIBLE_DEVICES="$EVALUATOR_GPU_INDEX" "$SIM_PYTHON" "$REPO/examples/robomme/eval.py" \
        "${eval_args[@]}" > >(tee -a "${condition_dir}/evaluator.log") 2>&1 &
    EVALUATOR_PID="$!"
    printf '%s\n' "$EVALUATOR_PID" >"$evaluator_pid_file"
    local eval_status
    set +e
    wait "$EVALUATOR_PID"
    eval_status="$?"
    set -e
    if [[ "$eval_status" -eq 0 ]]; then
        LOW_LEVEL_SERVER_WARM=true
    fi
    EVALUATOR_PID=""
    stop_pid "$CONDITION_SAMPLER_PID"
    CONDITION_SAMPLER_PID=""

    local gate_args=()
    if [[ "$METHODS" == "oracle,qwenvl,memer" && "$TASKS" == "ButtonUnmask" \
          && "$EPISODE_IDS" == "0" && "$MAX_STEPS" == "256" \
          && "$STEP_BUDGET_SEMANTICS" == "released" && "$mode" == "released_full" ]]; then
        gate_args+=(--compatibility-regression-gate)
    fi
    local validation_status=0
    if [[ "$eval_status" -eq 0 ]]; then
        local high_args=()
        if [[ "$method" != "oracle" ]]; then
            high_args+=(--high-level-log "$high_log")
        fi
        set +e
        "$SIM_PYTHON" "$VALIDATE_TOOL" --condition-dir "$condition_dir" \
            --timing-events "$events" --run-id "$run_id" --method "$method" \
            --task "$task" --episode "$episode" "${high_args[@]}" "${gate_args[@]}" \
            > >(tee -a "${condition_dir}/validation.log") 2>&1
        validation_status="$?"
        set -e
    else
        validation_status="$eval_status"
    fi
    local requested_status="success"
    if [[ "$validation_status" -ne 0 ]]; then
        requested_status="failed"
    fi
    "$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$condition_dir" \
        --status "$requested_status" --exit-code "$validation_status" \
        --episode-log "${condition_dir}/episode.jsonl"
    [[ "$validation_status" -eq 0 ]] || die "condition failed: ${condition_name}/${task}/ep${episode}"
}

[[ -x "$POLICY_PYTHON" ]] || die "missing policy Python: $POLICY_PYTHON"
[[ -x "$SIM_PYTHON" ]] || die "missing simulator Python: $SIM_PYTHON"
[[ -d "$POLICY_CKPT/params" ]] || die "missing GroundSG checkpoint: $POLICY_CKPT"
[[ -d "$QWEN_BASE" ]] || die "missing Qwen base: $QWEN_BASE"
[[ -f "$QWEN_ADAPTER/adapter_model.safetensors" ]] || die "missing QwenVL adapter"
[[ -f "$MEMER_ADAPTER/adapter_model.safetensors" ]] || die "missing MemER adapter"
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || die "MAX_STEPS must be a positive integer"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "SEED must be a non-negative integer"
[[ "$MEMER_INTERVENTION_SEED" =~ ^[0-9]+$ ]] || die "MEMER_INTERVENTION_SEED must be non-negative"
[[ "$REQUIRED_GPUS" =~ ^[1-9][0-9]*$ ]] || die "REQUIRED_GPUS must be a positive integer"
[[ "$POLICY_GPU_INDEX" =~ ^[0-9]+$ ]] || die "POLICY_GPU_INDEX must be non-negative"
[[ "$EVALUATOR_GPU_INDEX" =~ ^[0-9]+$ ]] || die "EVALUATOR_GPU_INDEX must be non-negative"
[[ "$POLICY_MEM_FRACTION" =~ ^0\.[0-9]*[1-9][0-9]*$|^1\.0+$ ]] \
    || die "POLICY_MEM_FRACTION must be in (0, 1]"
(( POLICY_GPU_INDEX < REQUIRED_GPUS )) || die "POLICY_GPU_INDEX is outside visible GPU range"
(( EVALUATOR_GPU_INDEX < REQUIRED_GPUS )) || die "EVALUATOR_GPU_INDEX is outside visible GPU range"
[[ "$STEP_BUDGET_SEMANTICS" == "released" || "$STEP_BUDGET_SEMANTICS" == "strict" ]] \
    || die "STEP_BUDGET_SEMANTICS must be released or strict"
validate_csv METHODS "$METHODS" '^[A-Za-z0-9_,-]+$'
validate_csv TASKS "$TASKS" '^[A-Za-z0-9_,-]+$'
validate_csv EPISODE_IDS "$EPISODE_IDS" '^[0-9,]+$'
validate_csv MEMER_READ_MODE "$MEMER_READ_MODE" '^[a-z_,]+$'
[[ ! -e "$RUN_DIR" ]] || die "run directory already exists: $RUN_DIR"
[[ "$(git -C "$REPO" branch --show-current)" == "$EXPECTED_BRANCH" ]] || die "wrong source branch"
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || die "source worktree must be clean"
git -C "$REPO" merge-base --is-ancestor "$PINNED_UPSTREAM" HEAD || die "pinned upstream is not an ancestor"
git -C "$REPO" merge-base --is-ancestor "$REQUIRED_BASE" HEAD || die "required reproduction base is not an ancestor"
command -v nvidia-smi >/dev/null || die "this entrypoint must run inside a GPU task"
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#GPU_NAMES[@]}" -eq "$REQUIRED_GPUS" ]] \
    || die "expected ${REQUIRED_GPUS} visible GPUs; found ${#GPU_NAMES[@]}"
for gpu in "${GPU_NAMES[@]}"; do
    [[ "$gpu" == *H800* ]] || die "expected H800 GPUs, found ${GPU_NAMES[*]}"
done
case ",${NVIDIA_DRIVER_CAPABILITIES:-}," in *,all,*) ;; *) die "NVIDIA_DRIVER_CAPABILITIES=all is required" ;; esac

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true
export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
export PYTHONPATH="${SAPIEN_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
export SAPIEN_VULKAN_LIBRARY_PATH="${SAPIEN_VULKAN_DIR}/libvulkan.so.1.3.224"
export __EGL_VENDOR_LIBRARY_FILENAMES="${SAPIEN_VULKAN_DIR}/10_nvidia.json"

cd "$REPO"
mkdir -p "$RUN_DIR" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR"
export XDG_RUNTIME_DIR="${RUN_DIR}/xdg_runtime"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
exec > >(tee -a "${RUN_DIR}/stdout.log") 2>&1
trap finalize EXIT
SOURCE_COMMIT="$(git rev-parse HEAD)"
readonly JOB_EVENTS="${RUN_DIR}/timing_events.jsonl"
readonly JOB_TOTAL_TOKEN="${RUN_DIR}/job_total.token.json"
readonly STARTUP_TOKEN="${RUN_DIR}/startup_total.token.json"
trace_begin "$JOB_EVENTS" "$JOB_TOTAL_TOKEN" job.total "$RUN_NAME"
trace_begin "$JOB_EVENTS" "$STARTUP_TOKEN" startup.total "$RUN_NAME" "$JOB_TOTAL_TOKEN"

metadata="$($SIM_PYTHON - "$TASKS" "$EPISODE_IDS" "$METHODS" "$MEMER_READ_MODE" "$SEED" "$MAX_STEPS" "$STEP_BUDGET_SEMANTICS" <<'PY'
import json, sys
print(json.dumps({"task": sys.argv[1], "episode": sys.argv[2], "method": sys.argv[3],
                  "memer_read_mode": sys.argv[4], "seed": int(sys.argv[5]),
                  "requested_max_steps": int(sys.argv[6]), "step_budget_semantics": sys.argv[7],
                  "effective_action_limit": int(sys.argv[6]) + (sys.argv[7] == "released"),
                  "actual_action_count": None, "wall_clock_duration_sec": None,
                  "scope": "mechanism diagnosis / hypothesis generation"}, sort_keys=True))
PY
)"
"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$RUN_DIR" \
    --stage memer_profile_causal --source-commit "$SOURCE_COMMIT" --required-gpus "$REQUIRED_GPUS" \
    --entrypoint "$PROFILE_ENTRYPOINT" --metadata-json "$metadata"

"$SIM_PYTHON" "$RESOURCE_TOOL" --output "${RUN_DIR}/resource_samples.jsonl" \
    --run-id "$RUN_NAME" --policy-pid-file "${RUN_DIR}/policy.pid" --interval-sec 1.0 \
    >"${RUN_DIR}/resource_sampler.log" 2>&1 &
ROOT_SAMPLER_PID="$!"

phase_token="${RUN_DIR}/resource_audit.token.json"
trace_begin "$JOB_EVENTS" "$phase_token" startup.resource_audit "$RUN_NAME" "$STARTUP_TOKEN"
"$SIM_PYTHON" "$REPO/research/memer_repro/resource_audit.py" audit \
    --output "${RUN_DIR}/resource_manifest.json" --require-all
trace_finish "$phase_token"

phase_token="${RUN_DIR}/overlay.token.json"
trace_begin "$JOB_EVENTS" "$phase_token" startup.sapien_overlay_check "$RUN_NAME" "$STARTUP_TOKEN"
"$SIM_PYTHON" "$VULKAN_TOOL" verify-sapien-overlay --root "$SAPIEN_OVERLAY" \
    --output "${RUN_DIR}/sapien_overlay_manifest.json" \
    --manifest-sha256 "$SAPIEN_OVERLAY_MANIFEST_SHA256"
trace_finish "$phase_token"

mapfile -t VULKAN_ENV < <(CUDA_VISIBLE_DEVICES="$EVALUATOR_GPU_INDEX" "$SIM_PYTHON" "$VULKAN_TOOL" prepare --run-dir "$RUN_DIR")
[[ "${#VULKAN_ENV[@]}" -eq 2 ]] || die "Vulkan prepare returned invalid environment"
export VK_ICD_FILENAMES="${VULKAN_ENV[0]}"
if [[ -n "${VULKAN_ENV[1]}" ]]; then
    export LD_LIBRARY_PATH="${VULKAN_ENV[1]}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export SAPIEN_RENDER_DEVICE=cuda
phase_token="${RUN_DIR}/native_probe.token.json"
trace_begin "$JOB_EVENTS" "$phase_token" startup.renderer_native_probe "$RUN_NAME" "$STARTUP_TOKEN"
if CUDA_VISIBLE_DEVICES="$EVALUATOR_GPU_INDEX" "$SIM_PYTHON" "$VULKAN_TOOL" probe \
    --device cuda --output "${RUN_DIR}/native_vulkan_preflight.json"; then
    trace_finish "$phase_token"
    RENDER_BACKEND=cuda
    RENDERER="NVIDIA Vulkan via SAPIEN 3.0.0b1"
    cp "${RUN_DIR}/native_vulkan_preflight.json" "${RUN_DIR}/vulkan_preflight.json"
else
    trace_finish "$phase_token"
    phase_token="${RUN_DIR}/swiftshader.token.json"
    trace_begin "$JOB_EVENTS" "$phase_token" startup.renderer_swiftshader_setup "$RUN_NAME" "$STARTUP_TOKEN"
    "$SIM_PYTHON" "$VULKAN_TOOL" verify-swiftshader --root "$SWIFTSHADER_DIR" \
        --output "${RUN_DIR}/swiftshader_manifest.json" \
        --library-sha256 "$SWIFTSHADER_LIB_SHA256" --icd-sha256 "$SWIFTSHADER_ICD_SHA256"
    export VK_ICD_FILENAMES="${SWIFTSHADER_DIR}/vk_swiftshader_icd.json"
    export LD_LIBRARY_PATH="${SWIFTSHADER_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export SAPIEN_RENDER_DEVICE=pci:0
    RENDER_BACKEND=pci:0
    RENDERER="SwiftShader CPU Vulkan fallback"
    CUDA_VISIBLE_DEVICES="$EVALUATOR_GPU_INDEX" "$SIM_PYTHON" "$VULKAN_TOOL" probe \
        --device pci:0 --output "${RUN_DIR}/swiftshader_vulkan_preflight.json"
    cp "${RUN_DIR}/swiftshader_vulkan_preflight.json" "${RUN_DIR}/vulkan_preflight.json"
    trace_finish "$phase_token"
fi

nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader \
    >"${RUN_DIR}/gpu_inventory.txt"
"$SIM_PYTHON" - "$RUN_DIR" "$SOURCE_COMMIT" "$RENDERER" "$RENDER_BACKEND" "$EXPECTED_BRANCH" <<'PY'
import json, os, platform, sys
from pathlib import Path
root = Path(sys.argv[1])
gpus = []
for line in (root / "gpu_inventory.txt").read_text(encoding="utf-8").splitlines():
    fields = [value.strip() for value in line.split(",", 4)]
    if len(fields) == 5:
        gpus.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2],
                     "driver_version": fields[3], "memory_total": fields[4]})
mem_total_bytes = None
for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
    if line.startswith("MemTotal:"):
        mem_total_bytes = int(line.split()[1]) * 1024
        break
cpu_max_path = Path("/sys/fs/cgroup/cpu.max")
cpu_max = cpu_max_path.read_text(encoding="utf-8").strip() if cpu_max_path.is_file() else None
cpu_quota_cores = None
if cpu_max:
    quota, period = cpu_max.split()[:2]
    if quota != "max":
        cpu_quota_cores = int(quota) / int(period)
(root / "source_manifest.json").write_text(json.dumps({
    "schema_version": 1, "branch": sys.argv[5],
    "source_commit": sys.argv[2], "required_base": "bac936bcfbedbc0f1f179e3f2d976e1d68ee9250",
    "pinned_upstream": "ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b",
    "training_performed": False, "benchmark_reproduced": False}, indent=2, sort_keys=True) + "\n")
(root / "environment_manifest.json").write_text(json.dumps({
    "schema_version": 1, "renderer": sys.argv[3], "render_backend": sys.argv[4],
    "sapien_version": "3.0.0b1", "python": sys.version, "platform": platform.platform(),
    "allowed_cpu_count": len(os.sched_getaffinity(0)), "cgroup_cpu_max": cpu_max,
    "cgroup_cpu_quota_cores": cpu_quota_cores, "system_ram_total_bytes": mem_total_bytes,
    "gpus": gpus, "training_performed": False, "benchmark_reproduced": False},
    indent=2, sort_keys=True) + "\n")
PY

phase_token="${RUN_DIR}/policy_restore.token.json"
trace_begin "$JOB_EVENTS" "$phase_token" startup.policy_server_restore_to_ready "$RUN_NAME" "$STARTUP_TOKEN"
CUDA_VISIBLE_DEVICES="$POLICY_GPU_INDEX" XLA_PYTHON_CLIENT_MEM_FRACTION="$POLICY_MEM_FRACTION" "$POLICY_PYTHON" \
    "$REPO/scripts/serve_policy.py" "--seed=${SEED}" "--port=${PORT}" \
    policy:checkpoint "--policy.dir=${POLICY_CKPT}" "--policy.config=mme_vla_suite" \
    >"${RUN_DIR}/policy_server.log" 2>&1 &
SERVER_PID="$!"
printf '%s\n' "$SERVER_PID" >"${RUN_DIR}/policy.pid"
wait_for_server
trace_finish "$phase_token"
trace_finish "$STARTUP_TOKEN"

IFS=',' read -r -a method_list <<<"$METHODS"
IFS=',' read -r -a task_list <<<"$TASKS"
IFS=',' read -r -a episode_list <<<"$EPISODE_IDS"
IFS=',' read -r -a mode_list <<<"$MEMER_READ_MODE"
for method in "${method_list[@]}"; do
    if [[ "$method" == "memer" ]]; then
        active_modes=("${mode_list[@]}")
    else
        active_modes=(released_full)
    fi
    for mode in "${active_modes[@]}"; do
        case "$mode" in
            released_full|recent_only|matched_random|matched_age_random|matched_duplicate_recent|selected_event_drop|temporal_order_shuffle|latest_k|initial_plus_recent) ;;
            *) die "unsupported MEMER_READ_MODE: $mode" ;;
        esac
        for task in "${task_list[@]}"; do
            for episode in "${episode_list[@]}"; do
                run_condition "$method" "$mode" "$task" "$episode"
            done
        done
    done
done

stop_pid "$ROOT_SAMPLER_PID"
ROOT_SAMPLER_PID=""
stop_pid "$SERVER_PID"
SERVER_PID=""

trace_finish "$JOB_TOTAL_TOKEN"
summary_args=(--output-dir "$RUN_DIR" --timing-events "$JOB_EVENTS"
              --resource-samples "${RUN_DIR}/resource_samples.jsonl")
while IFS= read -r -d '' path; do summary_args+=(--timing-events "$path"); done \
    < <(find "${RUN_DIR}/runs" -name timing_events.jsonl -print0)
while IFS= read -r -d '' path; do summary_args+=(--resource-samples "$path"); done \
    < <(find "${RUN_DIR}/runs" -name resource_samples.jsonl -print0)
while IFS= read -r -d '' path; do summary_args+=(--episode-log "$path"); done \
    < <(find "${RUN_DIR}/runs" -name episode.jsonl -print0)
while IFS= read -r -d '' path; do summary_args+=(--high-level-log "$path"); done \
    < <(find "${RUN_DIR}/runs" -name per_high_level_call.jsonl -print0)
while IFS= read -r -d '' path; do summary_args+=(--manifest "$path"); done \
    < <(find "${RUN_DIR}/runs" -name run_manifest.json -print0)
"$SIM_PYTHON" "$SUMMARY_TOOL" "${summary_args[@]}"

JOB_STATUS="success"
root_finish_metadata="$("$SIM_PYTHON" - "${RUN_DIR}/timing_summary.json" "${RUN_DIR}/closed_loop_summary.json" "$RENDERER" "$POLICY_CKPT" "$QWEN_BASE" "$QWEN_ADAPTER" "$MEMER_ADAPTER" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
closed = json.load(open(sys.argv[2], encoding="utf-8"))
wall = summary.get("components", {}).get("job.total", {}).get("inclusive", {}).get("total_sec")
actions = sum(int(item.get("actual_action_count") or 0)
              for item in closed.get("overall", {}).get("episodes", []))
payload = {
    "wall_clock_duration_sec": wall, "actual_action_count": actions,
    "renderer": sys.argv[3],
    "checkpoint_paths": {"groundsg": sys.argv[4], "qwen_base": sys.argv[5],
                         "qwenvl_adapter": sys.argv[6], "memer_adapter": sys.argv[7]},
    "checkpoint_revisions": {
        "groundsg": "5db4d53ddb98c7f80cab08792dd53d985d712ab1",
        "qwen_base": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "qwenvl_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
        "memer_adapter": "a243356b18a33a8b812be06952e49d239e8e614d"}}
print(json.dumps(payload, sort_keys=True))
PY
)"
"$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$RUN_DIR" --status success --exit-code 0 --metadata-json "$root_finish_metadata"
trap - EXIT
printf 'PROFILE_CAUSAL_PASS=yes\nRUN_DIR=%s\n' "$RUN_DIR"
