#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly PYTHON="${POLICY_PYTHON:-${WORK_ROOT}/envs/robomme-policy/bin/python}"
readonly DATASET_PATH="${DATASET_PATH:-${WORK_ROOT}/datasets/robomme/robomme_preprocessed_data_ready}"
readonly MME_VLA_TYPE="${MME_VLA_TYPE:-symbolic-grounded-subgoal}"
readonly PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-8}"
readonly NUM_WORKERS="${NUM_WORKERS:-8}"
readonly EXP_NAME="${EXP_NAME:-${MME_VLA_TYPE}-h800-$(date -u +%Y%m%dT%H%M%SZ)}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_training_jobs/${EXP_NAME}}"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ -x "$PYTHON" ]] || die "missing policy Python: $PYTHON"
[[ -d "$DATASET_PATH" ]] || die "prepared VLA dataset is missing: $DATASET_PATH"
for component in data features meta; do
    [[ -d "$DATASET_PATH/$component" ]] || die "dataset is missing required $component directory: $DATASET_PATH"
done
[[ -d "$WORK_ROOT/openpi_data/robomme/openpi-assets/checkpoints/pi05_base/params" ]] || die "missing pi0.5 base checkpoint under OPENPI_DATA_HOME"
[[ -f "$REPO/assets/norm_stats.json" ]] || die "missing reference normalization stats"
[[ -f "$REPO/src/mme_vla_suite/models/config/robomme/${MME_VLA_TYPE}.yaml" ]] || die "unknown MME_VLA_TYPE: $MME_VLA_TYPE"
command -v nvidia-smi >/dev/null || die "this command must run inside the submitted GPU task"
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
GPU_COUNT="${#GPU_NAMES[@]}"
(( GPU_COUNT >= 1 && GPU_COUNT <= 8 )) || die "request 1-8 visible H800 GPUs; found $GPU_COUNT"
for gpu in "${GPU_NAMES[@]}"; do [[ "$gpu" == *H800* ]] || die "expected H800 GPUs, found ${GPU_NAMES[*]}"; done
[[ "$PER_DEVICE_BATCH" =~ ^[1-9][0-9]*$ ]] || die "PER_DEVICE_BATCH must be positive"
GLOBAL_BATCH=$((PER_DEVICE_BATCH * GPU_COUNT))
mkdir -p "$REPO/runs/assets/mme_vla_suite/robomme" "$OUTPUT_ROOT"
cp -f "$REPO/assets/norm_stats.json" "$REPO/runs/assets/mme_vla_suite/robomme/norm_stats.json"
exec > >(tee -a "${OUTPUT_ROOT}/training.log") 2>&1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true
export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi -L
printf 'GPU_COUNT=%s GLOBAL_BATCH=%s FSDP_DEVICES=%s EXP_NAME=%s\n' "$GPU_COUNT" "$GLOBAL_BATCH" "$GPU_COUNT" "$EXP_NAME"
cd "$REPO"
exec "$PYTHON" scripts/train.py mme_vla_suite     --exp-name="$EXP_NAME" --batch-size="$GLOBAL_BATCH" --num-workers="$NUM_WORKERS"     --fsdp-devices="$GPU_COUNT" --dataset-path="$DATASET_PATH"     --model.use-history --model.history-config="${MME_VLA_TYPE}.yaml" --no-wandb-enabled
