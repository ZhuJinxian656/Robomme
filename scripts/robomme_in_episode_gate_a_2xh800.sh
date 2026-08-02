#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly POLICY_PYTHON="${POLICY_PYTHON:-${WORK_ROOT}/envs/robomme-policy/bin/python}"
readonly SIM_PYTHON="${SIM_PYTHON:-${WORK_ROOT}/envs/robomme-sim/bin/python}"
readonly TEST_PYTHON="${TEST_PYTHON:-${REPO}/.venv/bin/python}"
readonly POLICY_CKPT="${POLICY_CKPT:-${REPO}/runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999}"
readonly QWEN_BASE="${QWEN_BASE:-${WORK_ROOT}/checkpoints/Qwen/Qwen3-VL-4B-Instruct}"
readonly MEMER_ADAPTER="${MEMER_ADAPTER:-${REPO}/runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_in_episode_causal_map_v2}"
readonly CALIBRATION_DIR="${OUTPUT_ROOT}/button_unmask_calibration"
readonly CLOSED_LOOP_OUTPUT="${CALIBRATION_DIR}/closed_loop_runs"
readonly CLOSED_LOOP_RUN="${CLOSED_LOOP_OUTPUT}/gate_a"
readonly EXPERIENCE_ROOT="${OUTPUT_ROOT}/experience_records"
readonly ISOLATION_DIR="${OUTPUT_ROOT}/episode_isolation"
readonly TEST_LOG="${ISOLATION_DIR}/gate_a_cpu_tests.log"
readonly PORT="${PORT:-18143}"
readonly EXPECTED_BRANCH="codex/robomme-in-episode-causal-map-v2"
readonly REQUIRED_BASE="bac936bcfbedbc0f1f179e3f2d976e1d68ee9250"
readonly RUNNER="${REPO}/scripts/robomme_memer_profile_causal_2xh800.sh"
readonly REPLAY_TOOL="${REPO}/research/memer_repro/memer_causal_replay.py"
readonly CLAMP_TOOL="${REPO}/research/history_probe/action_clamp_replay.py"
readonly AUDIT_TOOL="${REPO}/research/history_probe/gate_a_audit.py"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"

SOURCE_COMMIT=""
SERVER_PID=""
JOB_STATUS="failed"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}

finalize() {
    local exit_code="$?"
    set +e
    stop_server
    if [[ -f "${CALIBRATION_DIR}/run_manifest.json" ]]; then
        local current_status
        current_status="$($SIM_PYTHON - "${CALIBRATION_DIR}/run_manifest.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("status"))
PY
)"
        if [[ "$current_status" == "running" ]]; then
            "$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$CALIBRATION_DIR" \
                --status "$JOB_STATUS" --exit-code "$exit_code" >/dev/null
        fi
    fi
}

wait_for_server() {
    local attempt
    for attempt in $(seq 1 300); do
        kill -0 "$SERVER_PID" 2>/dev/null || die "clamp policy server exited; inspect ${CALIBRATION_DIR}/clamp_policy_server.log"
        if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return
        fi
        sleep 1
    done
    die "clamp policy server did not listen within 300 seconds"
}

[[ -x "$POLICY_PYTHON" ]] || die "missing policy Python: $POLICY_PYTHON"
[[ -x "$SIM_PYTHON" ]] || die "missing simulator Python: $SIM_PYTHON"
[[ -x "$TEST_PYTHON" ]] || die "missing test Python: $TEST_PYTHON"
[[ -d "$OUTPUT_ROOT" ]] || die "missing bootstrapped output root: $OUTPUT_ROOT"
[[ -f "${OUTPUT_ROOT}/source_manifest.json" ]] || die "missing startup source manifest"
[[ ! -e "$CLOSED_LOOP_RUN" ]] || die "refusing to overwrite closed-loop Gate A run: $CLOSED_LOOP_RUN"
[[ ! -e "${CALIBRATION_DIR}/run_manifest.json" ]] || die "refusing to overwrite Gate A run manifest"
[[ ! -e "${CALIBRATION_DIR}/replay_predictions.jsonl" ]] || die "refusing to overwrite replay predictions"
[[ ! -e "${CALIBRATION_DIR}/clamp_results.jsonl" ]] || die "refusing to overwrite clamp results"
[[ "$(git -C "$REPO" branch --show-current)" == "$EXPECTED_BRANCH" ]] || die "wrong source branch"
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || die "source worktree must be clean"
git -C "$REPO" merge-base --is-ancestor "$REQUIRED_BASE" HEAD || die "required reproduction base is not an ancestor"

cd "$REPO"
SOURCE_COMMIT="$(git rev-parse HEAD)"
mkdir -p "$CALIBRATION_DIR" "$ISOLATION_DIR"
trap finalize EXIT

"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$CALIBRATION_DIR" \
    --stage in_episode_gate_a --source-commit "$SOURCE_COMMIT" --required-gpus 2 \
    --entrypoint "$REPO/scripts/robomme_in_episode_gate_a_2xh800.sh" \
    --metadata-json '{"task":"ButtonUnmask","episode":0,"seed":7,"step_budget_semantics":"strict","max_steps":512,"closed_loop_conditions":["released_full","recent_only","matched_random"],"fixed_trajectory_conditions":["released_full","recent_only","matched_random","matched_age_random","matched_duplicate_recent","selected_event_drop","temporal_order_shuffle","latest_k_1","latest_k_2","latest_k_4","latest_k_8","initial_plus_recent"],"diagnostic_only_replay":true,"training_performed":false,"benchmark_reproduced":false}'

PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}" "$TEST_PYTHON" -m pytest -q tests/memer \
    > >(tee "$TEST_LOG") 2>&1

env \
EXPECTED_BRANCH="$EXPECTED_BRANCH" \
OUTPUT_ROOT="$CLOSED_LOOP_OUTPUT" \
RUN_NAME=gate_a \
METHODS=memer \
TASKS=ButtonUnmask \
EPISODE_IDS=0 \
SEED=7 \
MAX_STEPS=512 \
STEP_BUDGET_SEMANTICS=strict \
MEMER_READ_MODE=released_full,recent_only,matched_random \
MEMER_INTERVENTION_SEED=7 \
DIAGNOSTIC_ROOT="$OUTPUT_ROOT" \
/bin/bash "$RUNNER"

readonly RELEASED_DIR="${CLOSED_LOOP_RUN}/runs/memer_released_full/ButtonUnmask/ep0"
readonly RELEASED_TRACE="${RELEASED_DIR}/per_high_level_call.jsonl"
readonly RELEASED_EXPERIENCE="${EXPERIENCE_ROOT}/ButtonUnmask/0/released_full/experience_records.jsonl"
[[ -f "$RELEASED_TRACE" ]] || die "missing released_full high-level trace"
[[ -f "$RELEASED_EXPERIENCE" ]] || die "missing released_full ExperienceRecords"

export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true

CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$REPLAY_TOOL" \
    --run-dir "$RELEASED_DIR" \
    --high-level-trace "$RELEASED_TRACE" \
    --output-dir "$CALIBRATION_DIR" \
    --adapter-path "$MEMER_ADAPTER" \
    --base-model-path "$QWEN_BASE" \
    --intervention-seed 7 \
    --attention-implementation sdpa \
    --gpu-device cuda:0 \
    --artifact-read-audit "${ISOLATION_DIR}/artifact_read_audit.jsonl" \
    --matched-age-exclusion-window 8 \
    --selected-event-drop-frame-id 120 \
    --selected-event-id ButtonUnmask-ep0-first-pick-stage-transition \
    > >(tee "${CALIBRATION_DIR}/replay.log") 2>&1

CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 "$POLICY_PYTHON" \
    "$REPO/scripts/serve_policy.py" "--seed=7" "--port=${PORT}" \
    policy:checkpoint "--policy.dir=${POLICY_CKPT}" "--policy.config=mme_vla_suite" \
    >"${CALIBRATION_DIR}/clamp_policy_server.log" 2>&1 &
SERVER_PID="$!"
printf '%s\n' "$SERVER_PID" >"${CALIBRATION_DIR}/clamp_policy.pid"
wait_for_server

CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$CLAMP_TOOL" \
    --experience-records "$RELEASED_EXPERIENCE" \
    --replay-predictions "${CALIBRATION_DIR}/replay_predictions.jsonl" \
    --output-dir "$CALIBRATION_DIR" \
    --host 127.0.0.1 --port "$PORT" --exec-horizon 16 --maximum-calls 8 \
    --source-commit "$SOURCE_COMMIT" \
    --run-manifest "${CALIBRATION_DIR}/run_manifest.json" \
    > >(tee "${CALIBRATION_DIR}/clamp.log") 2>&1
stop_server

"$SIM_PYTHON" "$AUDIT_TOOL" \
    --output-root "$OUTPUT_ROOT" \
    --closed-loop-run "$CLOSED_LOOP_RUN" \
    --test-log "$TEST_LOG" \
    --source-commit "$SOURCE_COMMIT" \
    > >(tee "${CALIBRATION_DIR}/gate_a_audit.log") 2>&1

JOB_STATUS="success"
"$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$CALIBRATION_DIR" \
    --status success --exit-code 0 \
    --metadata-json '{"gate_a_passed":true,"training_performed":false,"cross_episode_memory_used":false,"future_frame_memory_used":false,"benchmark_reproduced":false}'
trap - EXIT
printf 'GATE_A_PASS=yes\nOUTPUT_ROOT=%s\nSOURCE_COMMIT=%s\n' "$OUTPUT_ROOT" "$SOURCE_COMMIT"
