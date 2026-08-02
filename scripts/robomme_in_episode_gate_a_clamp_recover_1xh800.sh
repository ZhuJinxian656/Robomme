#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly POLICY_PYTHON="${POLICY_PYTHON:-${WORK_ROOT}/envs/robomme-policy/bin/python}"
readonly SIM_PYTHON="${SIM_PYTHON:-${WORK_ROOT}/envs/robomme-sim/bin/python}"
readonly TEST_PYTHON="${TEST_PYTHON:-${REPO}/.venv/bin/python}"
readonly POLICY_CKPT="${POLICY_CKPT:-${REPO}/runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_in_episode_causal_map_v2}"
readonly CALIBRATION_DIR="${OUTPUT_ROOT}/button_unmask_calibration"
readonly CLOSED_LOOP_RUN="${CALIBRATION_DIR}/closed_loop_runs/gate_a"
readonly RELEASED_EXPERIENCE="${OUTPUT_ROOT}/experience_records/ButtonUnmask/0/released_full/experience_records.jsonl"
readonly REPLAY_PREDICTIONS="${CALIBRATION_DIR}/replay_predictions.jsonl"
readonly ISOLATION_DIR="${OUTPUT_ROOT}/episode_isolation"
readonly TEST_LOG="${ISOLATION_DIR}/gate_a_cpu_tests.log"
readonly EXPECTED_BRANCH="codex/robomme-in-episode-causal-map-v2"
readonly REQUIRED_BASE="bac936bcfbedbc0f1f179e3f2d976e1d68ee9250"
readonly CLAMP_TOOL="${REPO}/research/history_probe/action_clamp_replay.py"
readonly AUDIT_TOOL="${REPO}/research/history_probe/gate_a_audit.py"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
readonly PORT="${PORT:-18144}"

SOURCE_COMMIT=""
SERVER_PID=""
JOB_STATUS="failed"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

json_field() {
    "$SIM_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2]))' "$1" "$2"
}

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
    if [[ -f "${CALIBRATION_DIR}/run_manifest.json" ]] \
        && [[ "$(json_field "${CALIBRATION_DIR}/run_manifest.json" status)" == "running" ]]; then
        "$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$CALIBRATION_DIR" \
            --status "$JOB_STATUS" --exit-code "$exit_code" >/dev/null
    fi
}

wait_for_server() {
    local attempt
    for attempt in $(seq 1 300); do
        kill -0 "$SERVER_PID" 2>/dev/null \
            || die "policy server exited; inspect ${CALIBRATION_DIR}/clamp_policy_server.log"
        if (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
            exec 3>&-
            exec 3<&-
            return
        fi
        sleep 1
    done
    die "policy server did not listen within 300 seconds"
}

[[ -x "$POLICY_PYTHON" ]] || die "missing policy Python"
[[ -x "$SIM_PYTHON" ]] || die "missing simulator Python"
[[ -x "$TEST_PYTHON" ]] || die "missing test Python"
[[ -f "${CALIBRATION_DIR}/run_manifest.json" ]] || die "missing completed Gate A manifest"
[[ "$(json_field "${CALIBRATION_DIR}/run_manifest.json" status)" == "success" ]] \
    || die "clamp correction requires a successful Gate A manifest"
[[ -f "${OUTPUT_ROOT}/completion_audit.json" ]] || die "missing completion audit"
[[ "$(json_field "${OUTPUT_ROOT}/completion_audit.json" gate_a_passed)" == "True" ]] \
    || die "existing Gate A audit is not passed"
[[ -f "${CLOSED_LOOP_RUN}/run_manifest.json" ]] || die "missing closed-loop manifest"
[[ "$(json_field "${CLOSED_LOOP_RUN}/run_manifest.json" status)" == "success" ]] \
    || die "closed-loop run is not successful"
[[ -f "$RELEASED_EXPERIENCE" ]] || die "missing released ExperienceRecords"
[[ -f "$REPLAY_PREDICTIONS" ]] || die "missing fixed-trajectory replay predictions"
[[ -f "${CALIBRATION_DIR}/clamp_results.jsonl" ]] || die "missing superseded clamp results"
[[ "$(git -C "$REPO" branch --show-current)" == "$EXPECTED_BRANCH" ]] || die "wrong source branch"
[[ -z "$(git -C "$REPO" status --porcelain)" ]] || die "source worktree must be clean"
git -C "$REPO" merge-base --is-ancestor "$REQUIRED_BASE" HEAD \
    || die "required reproduction base is not an ancestor"
command -v nvidia-smi >/dev/null || die "this correction must run inside a GPU task"
mapfile -t GPU_NAMES < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#GPU_NAMES[@]}" -eq 1 ]] || die "exactly one visible GPU is required"
[[ "${GPU_NAMES[0]}" == *H800* ]] || die "expected one H800 GPU"
case ",${NVIDIA_DRIVER_CAPABILITIES:-}," in *,all,*) ;; *)
    die "NVIDIA_DRIVER_CAPABILITIES=all is required"
esac

cd "$REPO"
SOURCE_COMMIT="$(git rev-parse HEAD)"
readonly CORRECTION_ID="gate_a_clamp_superseded_${SOURCE_COMMIT:0:8}_$(date -u +%Y%m%dT%H%M%SZ)"
readonly ARCHIVE_DIR="${OUTPUT_ROOT}/superseded_attempts/${CORRECTION_ID}"
[[ ! -e "$ARCHIVE_DIR" ]] || die "correction archive already exists"
mkdir -p "$ARCHIVE_DIR"

mv "${CALIBRATION_DIR}/run_manifest.json" "${ARCHIVE_DIR}/previous_run_manifest.json"
for name in clamp.log clamp_results.jsonl clamp_summary.json clamp_summary.md \
    gate_a_audit.log clamp_policy_server.log clamp_policy.pid; do
    if [[ -e "${CALIBRATION_DIR}/$name" ]]; then
        mv "${CALIBRATION_DIR}/$name" "${ARCHIVE_DIR}/$name"
    fi
done
if [[ -d "${CALIBRATION_DIR}/action_chunks" ]]; then
    mv "${CALIBRATION_DIR}/action_chunks" "${ARCHIVE_DIR}/action_chunks"
fi
if [[ -f "$TEST_LOG" ]]; then
    mv "$TEST_LOG" "${ARCHIVE_DIR}/gate_a_cpu_tests.log"
fi

metadata="$("$SIM_PYTHON" - "$CLOSED_LOOP_RUN" "$REPLAY_PREDICTIONS" "$ARCHIVE_DIR" <<'PY'
import json
import sys
print(json.dumps({
    "task": "ButtonUnmask",
    "episode": 0,
    "seed": 7,
    "correction_scope": "fixed_input_action_clamp_and_gate_a_reaudit",
    "reused_closed_loop_run": sys.argv[1],
    "reused_replay_predictions": sys.argv[2],
    "archived_superseded_clamp": sys.argv[3],
    "replayed_from_scratch": False,
    "required_gpus": 1,
    "training_performed": False,
    "benchmark_reproduced": False,
}, sort_keys=True))
PY
)"
"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$CALIBRATION_DIR" \
    --stage in_episode_gate_a_clamp_correction --source-commit "$SOURCE_COMMIT" --required-gpus 1 \
    --entrypoint "$REPO/scripts/robomme_in_episode_gate_a_clamp_recover_1xh800.sh" \
    --metadata-json "$metadata"
trap finalize EXIT

PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}" "$TEST_PYTHON" -m pytest -q tests/memer \
    > >(tee "$TEST_LOG") 2>&1

export OPENPI_DATA_HOME="${WORK_ROOT}/openpi_data/robomme"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export XDG_CACHE_HOME="${WORK_ROOT}/cache/xdg"
export JAX_COMPILATION_CACHE_DIR="${WORK_ROOT}/cache/jax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy \
    HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY || true

CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 "$POLICY_PYTHON" \
    "$REPO/scripts/serve_policy.py" "--seed=7" "--port=${PORT}" \
    policy:checkpoint "--policy.dir=${POLICY_CKPT}" "--policy.config=mme_vla_suite" \
    >"${CALIBRATION_DIR}/clamp_policy_server.log" 2>&1 &
SERVER_PID="$!"
printf '%s\n' "$SERVER_PID" >"${CALIBRATION_DIR}/clamp_policy.pid"
wait_for_server

CUDA_VISIBLE_DEVICES=0 "$SIM_PYTHON" "$CLAMP_TOOL" \
    --experience-records "$RELEASED_EXPERIENCE" \
    --replay-predictions "$REPLAY_PREDICTIONS" \
    --output-dir "$CALIBRATION_DIR" --host 127.0.0.1 --port "$PORT" \
    --exec-horizon 16 --maximum-calls 8 --source-commit "$SOURCE_COMMIT" \
    --run-manifest "${CALIBRATION_DIR}/run_manifest.json" \
    > >(tee "${CALIBRATION_DIR}/clamp.log") 2>&1
stop_server

"$SIM_PYTHON" "$AUDIT_TOOL" --output-root "$OUTPUT_ROOT" \
    --closed-loop-run "$CLOSED_LOOP_RUN" --test-log "$TEST_LOG" \
    --source-commit "$SOURCE_COMMIT" \
    > >(tee "${CALIBRATION_DIR}/gate_a_audit.log") 2>&1

JOB_STATUS="success"
"$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$CALIBRATION_DIR" \
    --status success --exit-code 0 \
    --metadata-json '{"gate_a_passed":true,"corrected_clamp_only":true,"reused_closed_loop":true,"reused_replay":true,"required_gpus":1,"training_performed":false,"cross_episode_memory_used":false,"future_frame_memory_used":false,"benchmark_reproduced":false}'
trap - EXIT
printf 'GATE_A_CLAMP_CORRECTION_PASS=yes\nOUTPUT_ROOT=%s\nSOURCE_COMMIT=%s\n' \
    "$OUTPUT_ROOT" "$SOURCE_COMMIT"

