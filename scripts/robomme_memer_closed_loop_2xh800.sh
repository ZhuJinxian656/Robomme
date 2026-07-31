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
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_memer_repro/closed_loop/button_unmask_ep0}"
readonly RUN_NAME="${RUN_NAME:-run-$(date -u +%Y%m%dT%H%M%SZ)}"
readonly RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
readonly PORT="${PORT:-18131}"
readonly SEED="${SEED:-7}"
readonly MAX_STEPS="${MAX_STEPS:-256}"
readonly PINNED_UPSTREAM="ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
readonly VULKAN_TOOL="${REPO}/research/memer_repro/vulkan_preflight.py"
readonly SAPIEN_OVERLAY="${WORK_ROOT}/envs/robomme-sapien-3.0.0b1-overlay"
readonly SAPIEN_SITE="${SAPIEN_OVERLAY}/lib/python3.11/site-packages"
readonly SAPIEN_VULKAN_DIR="${SAPIEN_SITE}/sapien/vulkan_library"
readonly SAPIEN_OVERLAY_MANIFEST_SHA256="3f4821366c9363c4e4a5590728d9bf94853ed1fd28fb7084c288f06485e9f0a9"
readonly SWIFTSHADER_DIR="${WORK_ROOT}/envs/swiftshader-chrome-151.0.7922.71"
readonly SWIFTSHADER_LIB_SHA256="bb4ad8daddfcaac69154f498c16242cc581f8289350cb0ab0e4822a4dd23724c"
readonly SWIFTSHADER_ICD_SHA256="c9eef28b6b984fec220ef0abfecc40b502d46946706e47bfe97707027cb818bd"
SERVER_PID=""
JOB_STATUS="failed"
RENDER_BACKEND=""
RENDERER=""
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
finalize() {
    local exit_code="$?"
    set +e
    cleanup
    if [[ -f "${RUN_DIR}/run_manifest.json" ]]; then
        "$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$RUN_DIR" --status "$JOB_STATUS" --exit-code "$exit_code"
    fi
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
record_order() {
    "$SIM_PYTHON" - "$RUN_DIR/run_order.jsonl" "$1" "$2" <<'PY'
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
path = Path(sys.argv[1])
with path.open("a") as handle:
    json.dump({"method": sys.argv[2], "state": sys.argv[3], "timestamp_utc": datetime.now(UTC).isoformat()}, handle)
    handle.write("\n")
PY
}
run_eval() {
    local method="$1"
    shift
    record_order "$method" started
    CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$REPO/examples/robomme/eval.py"         --args.host=127.0.0.1 --args.port="$PORT" --args.only-tasks=ButtonUnmask         --args.episode-ids=0 --args.max-episodes-per-task=1 --args.max-steps="$MAX_STEPS"         --args.save-dir="${RUN_DIR}/evaluations" --args.policy-name=groundsg         --args.model-ckpt-id=79999 --args.model-seed="$SEED"         --args.subgoal-type=grounded_subgoal --args.render-backend="$RENDER_BACKEND" --args.per-episode-log="${RUN_DIR}/${method}_episode.jsonl" "$@"         > >(tee -a "${RUN_DIR}/${method}.log") 2>&1
    record_order "$method" completed
}
[[ -x "$POLICY_PYTHON" ]] || die "missing policy Python: $POLICY_PYTHON"
[[ -x "$SIM_PYTHON" ]] || die "missing simulator Python: $SIM_PYTHON"
[[ -f "$REPO/scripts/serve_policy.py" ]] || die "missing policy server"
[[ -d "$POLICY_CKPT/params" ]] || die "missing GroundSG checkpoint: $POLICY_CKPT"
readonly HISTORY_SIDECAR="$(dirname "$POLICY_CKPT")/history_config.txt"
[[ -f "$HISTORY_SIDECAR" ]] || die "missing GroundSG history sidecar: $HISTORY_SIDECAR"
[[ "$(<"$HISTORY_SIDECAR")" == "symbolic-grounded-subgoal.yaml" ]] || die "wrong GroundSG history sidecar content"
[[ -f "$REPO/src/mme_vla_suite/models/config/robomme/$(<"$HISTORY_SIDECAR")" ]] || die "missing GroundSG history YAML"
[[ -d "$QWEN_BASE" ]] || die "missing Qwen base: $QWEN_BASE"
[[ -f "$QWEN_ADAPTER/adapter_model.safetensors" ]] || die "missing QwenVL adapter"
[[ -f "$MEMER_ADAPTER/adapter_model.safetensors" ]] || die "missing MemER adapter"
[[ ! -e "$RUN_DIR" ]] || die "run directory already exists: $RUN_DIR"
[[ "$(git -C "$REPO" branch --show-current)" == "codex/robomme-memer-repro-v0" ]] || die "wrong source branch"
git -C "$REPO" merge-base --is-ancestor "$PINNED_UPSTREAM" HEAD || die "pinned upstream is not an ancestor"
command -v nvidia-smi >/dev/null || die "this entrypoint must run inside a GPU task"
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#GPU_NAMES[@]}" -eq 2 ]] || die "closed loop requires exactly two visible GPUs; found ${#GPU_NAMES[@]}"
for gpu in "${GPU_NAMES[@]}"; do [[ "$gpu" == *H800* ]] || die "expected H800 GPUs, found ${GPU_NAMES[*]}"; done
case ",${NVIDIA_DRIVER_CAPABILITIES:-}," in
    *,all,*) ;;
    *) die "NVIDIA_DRIVER_CAPABILITIES=all is required for the native H800 renderer probe" ;;
esac
[[ -f "${SAPIEN_SITE}/sapien-3.0.0b1.dist-info/METADATA" ]] || die "missing workspace SAPIEN 3.0.0b1 overlay"
[[ -f "${SAPIEN_OVERLAY}/manifest.json" ]] || die "missing workspace SAPIEN overlay manifest"
[[ -f "${SAPIEN_VULKAN_DIR}/libvulkan.so.1.3.224" ]] || die "missing workspace SAPIEN Vulkan loader"
[[ -f "${SAPIEN_VULKAN_DIR}/10_nvidia.json" ]] || die "missing workspace SAPIEN EGL manifest"
[[ -f "${SWIFTSHADER_DIR}/libvk_swiftshader.so" ]] || die "missing workspace SwiftShader library"
[[ -f "${SWIFTSHADER_DIR}/vk_swiftshader_icd.json" ]] || die "missing workspace SwiftShader ICD"
[[ -f "${SWIFTSHADER_DIR}/manifest.json" ]] || die "missing workspace SwiftShader manifest"
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || die "MAX_STEPS must be a positive integer"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true
export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export PYTHONPATH="${SAPIEN_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
export SAPIEN_VULKAN_LIBRARY_PATH="${SAPIEN_VULKAN_DIR}/libvulkan.so.1.3.224"
export __EGL_VENDOR_LIBRARY_FILENAMES="${SAPIEN_VULKAN_DIR}/10_nvidia.json"
cd "$REPO"
mkdir -p "$RUN_DIR" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR"
export XDG_RUNTIME_DIR="${RUN_DIR}/xdg_runtime"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
exec > >(tee -a "${RUN_DIR}/stdout.log") 2>&1
trap finalize EXIT
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader >"${RUN_DIR}/gpu_inventory.txt"
git -C "$REPO" rev-parse HEAD >"${RUN_DIR}/source_commit.txt"
"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$RUN_DIR" --stage closed_loop_button_unmask_ep0 --source-commit "$(<"${RUN_DIR}/source_commit.txt")" --required-gpus 2 --entrypoint "$REPO/scripts/robomme_memer_closed_loop_2xh800.sh"
"$SIM_PYTHON" "$VULKAN_TOOL" verify-sapien-overlay \
    --root "$SAPIEN_OVERLAY" \
    --output "${RUN_DIR}/sapien_overlay_manifest.json" \
    --manifest-sha256 "$SAPIEN_OVERLAY_MANIFEST_SHA256"
mapfile -t VULKAN_ENV < <(CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$VULKAN_TOOL" prepare --run-dir "$RUN_DIR")
[[ "${#VULKAN_ENV[@]}" -eq 2 ]] || die "Vulkan prepare did not return ICD and driver-directory records"
export VK_ICD_FILENAMES="${VULKAN_ENV[0]}"
if [[ -n "${VULKAN_ENV[1]}" ]]; then
    export LD_LIBRARY_PATH="${VULKAN_ENV[1]}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export SAPIEN_RENDER_DEVICE=cuda
if CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$VULKAN_TOOL" probe \
    --device cuda --output "${RUN_DIR}/native_vulkan_preflight.json"; then
    RENDER_BACKEND=cuda
    RENDERER="NVIDIA Vulkan via SAPIEN 3.0.0b1"
    cp "${RUN_DIR}/native_vulkan_preflight.json" "${RUN_DIR}/vulkan_preflight.json"
else
    printf 'Native SAPIEN 3.0.0b1 renderer unavailable; falling back to workspace SwiftShader CPU Vulkan\n'
    "$SIM_PYTHON" "$VULKAN_TOOL" verify-swiftshader \
        --root "$SWIFTSHADER_DIR" \
        --output "${RUN_DIR}/swiftshader_manifest.json" \
        --library-sha256 "$SWIFTSHADER_LIB_SHA256" \
        --icd-sha256 "$SWIFTSHADER_ICD_SHA256"
    export VK_ICD_FILENAMES="${SWIFTSHADER_DIR}/vk_swiftshader_icd.json"
    export LD_LIBRARY_PATH="${SWIFTSHADER_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export SAPIEN_RENDER_DEVICE=pci:0
    RENDER_BACKEND=pci:0
    RENDERER="SwiftShader CPU Vulkan fallback"
    CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$VULKAN_TOOL" probe \
        --device pci:0 --output "${RUN_DIR}/swiftshader_vulkan_preflight.json"
    cp "${RUN_DIR}/swiftshader_vulkan_preflight.json" "${RUN_DIR}/vulkan_preflight.json"
fi
"$SIM_PYTHON" - "${RUN_DIR}/run_config.json" "$SEED" "$MAX_STEPS" "$RENDER_BACKEND" "$RENDERER" <<'PYCONFIG'
import json
import sys
from pathlib import Path
payload = {
    "schema_version": 1,
    "seed": int(sys.argv[2]),
    "max_steps": int(sys.argv[3]),
    "task": "ButtonUnmask",
    "episode_ids": [0],
    "method_order": ["oracle", "qwenvl", "memer"],
    "render_backend": sys.argv[4],
    "renderer": sys.argv[5],
    "sapien_version": "3.0.0b1",
    "native_renderer_attempted": True,
    "cpu_fallback_used": sys.argv[4] == "pci:0",
    "training_performed": False,
}
Path(sys.argv[1]).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PYCONFIG
"$SIM_PYTHON" "$REPO/research/memer_repro/resource_audit.py" audit     --output "${RUN_DIR}/resource_manifest.json" --require-all
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 "$POLICY_PYTHON" "$REPO/scripts/serve_policy.py"     "--seed=${SEED}" "--port=${PORT}" policy:checkpoint     "--policy.dir=${POLICY_CKPT}" "--policy.config=mme_vla_suite"     >"${RUN_DIR}/policy_server.log" 2>&1 &
SERVER_PID="$!"
wait_for_server
run_eval oracle --args.use-oracle
run_eval qwenvl     --args.use-qwenvl     --args.qwenvl-groundSG-adapter-path="$QWEN_ADAPTER"     --args.qwen-base-model-path="$QWEN_BASE"     --args.qwen-attn-impl=sdpa
run_eval memer     --args.use-memer     --args.memer-adapter-path="$MEMER_ADAPTER"     --args.qwen-base-model-path="$QWEN_BASE"     --args.qwen-attn-impl=sdpa     --args.memer-implementation=robomme_exact     --args.keep-memer-artifacts     --args.per-high-level-call-log="${RUN_DIR}/per_high_level_call.jsonl"
cleanup
SERVER_PID=""
readonly EVAL_ROOT="${RUN_DIR}/evaluations/groundsg/ckpt79999/seed${SEED}"
"$SIM_PYTHON" "$REPO/research/memer_repro/validate_closed_loop.py"     --run-dir "$RUN_DIR" --eval-root "$EVAL_ROOT"     --memer-high-level-log "${RUN_DIR}/per_high_level_call.jsonl"
JOB_STATUS="success"
printf 'CLOSED_LOOP_PASS=yes\nRUN_DIR=%s\n' "$RUN_DIR"
