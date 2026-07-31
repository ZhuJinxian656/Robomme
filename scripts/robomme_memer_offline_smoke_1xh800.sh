#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly PYTHON="${SIM_PYTHON:-${WORK_ROOT}/envs/robomme-sim/bin/python}"
readonly BASE_MODEL="${BASE_MODEL:-${WORK_ROOT}/checkpoints/Qwen/Qwen3-VL-4B-Instruct}"
readonly ADAPTER="${ADAPTER:-${REPO}/runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300}"
readonly IMAGES_ZIP="${IMAGES_ZIP:-${WORK_ROOT}/datasets/robomme/robomme_preprocessed_data_full_hfd_staging/memer/images.zip}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_memer_repro/offline_smoke}"
readonly RUN_NAME="${RUN_NAME:-memer-offline-$(date -u +%Y%m%dT%H%M%SZ)}"
readonly RUN_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
JOB_STATUS="failed"
finalize() {
    local exit_code="$?"
    set +e
    if [[ -f "${RUN_DIR}/run_manifest.json" ]]; then
        "$PYTHON" "$MANIFEST_TOOL" finish --run-dir "$RUN_DIR" --status "$JOB_STATUS" --exit-code "$exit_code"
    fi
}
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ -x "$PYTHON" ]] || die "missing simulator Python: $PYTHON"
[[ -d "$BASE_MODEL" ]] || die "missing Qwen base model: $BASE_MODEL"
[[ -f "$ADAPTER/adapter_model.safetensors" ]] || die "missing MemER adapter: $ADAPTER"
[[ -f "$IMAGES_ZIP" ]] || die "missing official images ZIP: $IMAGES_ZIP"
[[ ! -e "$RUN_DIR" ]] || die "run directory already exists: $RUN_DIR"
command -v nvidia-smi >/dev/null || die "this entrypoint must run inside a GPU task"
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#GPU_NAMES[@]}" -eq 1 ]] || die "offline smoke requires exactly one visible GPU; found ${#GPU_NAMES[@]}"
[[ "${GPU_NAMES[0]}" == *H800* ]] || die "expected H800, found ${GPU_NAMES[0]}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0
mkdir -p "$RUN_DIR"
trap finalize EXIT
exec > >(tee -a "${RUN_DIR}/stdout.log") 2>&1
nvidia-smi -L >"${RUN_DIR}/gpu_inventory.txt"
git -C "$REPO" rev-parse HEAD >"${RUN_DIR}/source_commit.txt"
"$PYTHON" "$MANIFEST_TOOL" start --run-dir "$RUN_DIR" --stage offline_smoke --source-commit "$(<"${RUN_DIR}/source_commit.txt")" --required-gpus 1 --entrypoint "$REPO/scripts/robomme_memer_offline_smoke_1xh800.sh"
"$PYTHON" "$REPO/research/memer_repro/offline_smoke.py"     --base-model "$BASE_MODEL" --adapter "$ADAPTER" --images-zip "$IMAGES_ZIP"     --output-dir "${RUN_DIR}/result" --attn-impl sdpa
JOB_STATUS="success"
printf 'OFFLINE_SMOKE_PASS=yes\nRUN_DIR=%s\n' "$RUN_DIR"
