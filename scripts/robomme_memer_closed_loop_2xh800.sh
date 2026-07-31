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
readonly PINNED_UPSTREAM="ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
SERVER_PID=""
JOB_STATUS="failed"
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
    CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$REPO/examples/robomme/eval.py"         --args.host=127.0.0.1 --args.port="$PORT" --args.only-tasks=ButtonUnmask         --args.episode-ids=0 --args.max-episodes-per-task=1 --args.max-steps=1300         --args.save-dir="${RUN_DIR}/evaluations" --args.policy-name=groundsg         --args.model-ckpt-id=79999 --args.model-seed="$SEED"         --args.subgoal-type=grounded_subgoal --args.per-episode-log="${RUN_DIR}/${method}_episode.jsonl" "$@"         > >(tee -a "${RUN_DIR}/${method}.log") 2>&1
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
[[ "${NVIDIA_DRIVER_CAPABILITIES:-}" == "all" ]] || die "set NVIDIA_DRIVER_CAPABILITIES=all in the task environment"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true
export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
cd "$REPO"
mkdir -p "$RUN_DIR" "$HF_HOME" "$XDG_CACHE_HOME" "$JAX_COMPILATION_CACHE_DIR"
exec > >(tee -a "${RUN_DIR}/stdout.log") 2>&1
trap finalize EXIT
nvidia-smi -L >"${RUN_DIR}/gpu_inventory.txt"
git -C "$REPO" rev-parse HEAD >"${RUN_DIR}/source_commit.txt"
"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$RUN_DIR" --stage closed_loop_button_unmask_ep0 --source-commit "$(<"${RUN_DIR}/source_commit.txt")" --required-gpus 2 --entrypoint "$REPO/scripts/robomme_memer_closed_loop_2xh800.sh"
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
