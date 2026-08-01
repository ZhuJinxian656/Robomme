#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

readonly WORK_ROOT="/workspace/zhujinxian"
readonly REPO="${REPO:-${WORK_ROOT}/repos/robomme_policy_learning}"
readonly SIM_PYTHON="${SIM_PYTHON:-${WORK_ROOT}/envs/robomme-sim/bin/python}"
readonly OUTPUT_ROOT="${OUTPUT_ROOT:-${WORK_ROOT}/outputs/robomme_memer_profile_causal}"
readonly RUNNER="${REPO}/scripts/robomme_memer_profile_causal_2xh800.sh"
readonly REPLAY_TOOL="${REPO}/research/memer_repro/memer_causal_replay.py"
readonly ASSESS_TOOL="${REPO}/research/memer_repro/generate_assessments.py"
readonly MANIFEST_TOOL="${REPO}/research/memer_repro/job_manifest.py"
readonly RESOURCE_TOOL="${REPO}/research/memer_repro/resource_sampler.py"
readonly TRACE_TOOL="${REPO}/research/memer_repro/performance_trace.py"
readonly QWEN_BASE="${QWEN_BASE:-${WORK_ROOT}/checkpoints/Qwen/Qwen3-VL-4B-Instruct}"
readonly MEMER_ADAPTER="${MEMER_ADAPTER:-${REPO}/runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300}"
readonly SEED="${SEED:-7}"
readonly MEMER_INTERVENTION_SEED="${MEMER_INTERVENTION_SEED:-7}"
readonly COMPATIBILITY_DIR="${OUTPUT_ROOT}/compatibility_profile"
readonly CAUSAL_DIR="${OUTPUT_ROOT}/closed_loop_causal"
readonly REPLAY_DIR="${OUTPUT_ROOT}/fixed_trajectory_replay"

REPLAY_PID=""
SAMPLER_PID=""

stop_pid() {
    local pid="$1"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}

cleanup() {
    stop_pid "$REPLAY_PID"
    stop_pid "$SAMPLER_PID"
}
trap cleanup EXIT

[[ -x "$RUNNER" ]] || { printf 'missing runner: %s\n' "$RUNNER" >&2; exit 1; }
[[ ! -e "$COMPATIBILITY_DIR" ]] || { printf 'existing output: %s\n' "$COMPATIBILITY_DIR" >&2; exit 1; }
[[ ! -e "$CAUSAL_DIR" ]] || { printf 'existing output: %s\n' "$CAUSAL_DIR" >&2; exit 1; }
[[ ! -e "$REPLAY_DIR" ]] || { printf 'existing output: %s\n' "$REPLAY_DIR" >&2; exit 1; }
mkdir -p "$OUTPUT_ROOT"

/usr/bin/env METHODS=oracle,qwenvl,memer \
TASKS=ButtonUnmask EPISODE_IDS=0 SEED="$SEED" MAX_STEPS=256 \
STEP_BUDGET_SEMANTICS=released MEMER_READ_MODE=released_full \
MEMER_INTERVENTION_SEED="$MEMER_INTERVENTION_SEED" \
RUN_NAME=compatibility_profile OUTPUT_ROOT="$OUTPUT_ROOT" \
/bin/bash "$RUNNER"

/usr/bin/env METHODS=memer TASKS=ButtonUnmask EPISODE_IDS=0 SEED="$SEED" MAX_STEPS=512 \
STEP_BUDGET_SEMANTICS=strict \
MEMER_READ_MODE=released_full,recent_only,matched_random \
MEMER_INTERVENTION_SEED="$MEMER_INTERVENTION_SEED" \
RUN_NAME=closed_loop_causal OUTPUT_ROOT="$OUTPUT_ROOT" \
/bin/bash "$RUNNER"

mkdir -p "$REPLAY_DIR"
readonly SOURCE_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
metadata="$($SIM_PYTHON - "$SEED" "$MEMER_INTERVENTION_SEED" "$MEMER_ADAPTER" "$QWEN_BASE" <<'PY'
import json, sys
print(json.dumps({
    "task": "ButtonUnmask", "episode": 0, "seed": int(sys.argv[1]),
    "method": "memer_fixed_trajectory_replay",
    "memer_read_mode": ["released_full", "recent_only", "matched_random"],
    "requested_max_steps": 0, "effective_action_limit": 0,
    "step_budget_semantics": "not_applicable_fixed_trajectory",
    "actual_action_count": 0, "wall_clock_duration_sec": None,
    "checkpoint_paths": {"memer_adapter": sys.argv[3], "qwen_base": sys.argv[4]},
    "checkpoint_revisions": {
        "memer_adapter": "a243356b18a33a8b812be06952e49d239e8e614d",
        "qwen_base": "ebb281ec70b05090aa6165b016eac8ec08e71b17"},
    "renderer": "not_used_retained_trajectory", "qwen_model_reused": True,
    "intervention_seed": int(sys.argv[2])}, sort_keys=True))
PY
)"
"$SIM_PYTHON" "$MANIFEST_TOOL" start --run-dir "$REPLAY_DIR" \
    --stage fixed_trajectory_causal_replay --source-commit "$SOURCE_COMMIT" \
    --required-gpus 2 --entrypoint "$REPO/scripts/robomme_memer_profile_causal_full_2xh800.sh" \
    --metadata-json "$metadata"

"$SIM_PYTHON" "$RESOURCE_TOOL" --output "${REPLAY_DIR}/resource_samples.jsonl" \
    --run-id fixed-trajectory-replay --evaluator-pid-file "${REPLAY_DIR}/replay.pid" \
    --interval-sec 1.0 >"${REPLAY_DIR}/resource_sampler.log" 2>&1 &
SAMPLER_PID="$!"
"$SIM_PYTHON" "$TRACE_TOOL" begin --events "${REPLAY_DIR}/timing_events.jsonl" \
    --token "${REPLAY_DIR}/replay_total.token.json" --run-id fixed-trajectory-replay \
    --component replay.total --method memer --task ButtonUnmask --episode-id 0 \
    --model-seed "$SEED" >/dev/null

CUDA_VISIBLE_DEVICES=1 "$SIM_PYTHON" "$REPLAY_TOOL" \
    --run-dir "${CAUSAL_DIR}/runs/memer_released_full/ButtonUnmask/ep0" \
    --high-level-trace "${CAUSAL_DIR}/runs/memer_released_full/ButtonUnmask/ep0/per_high_level_call.jsonl" \
    --output-dir "$REPLAY_DIR" --adapter-path "$MEMER_ADAPTER" \
    --base-model-path "$QWEN_BASE" --intervention-seed "$MEMER_INTERVENTION_SEED" \
    --attention-implementation sdpa --gpu-device physical_gpu_1_visible_as_cuda_0 \
    > >(tee -a "${REPLAY_DIR}/replay.log") 2>&1 &
REPLAY_PID="$!"
printf '%s\n' "$REPLAY_PID" >"${REPLAY_DIR}/replay.pid"
set +e
wait "$REPLAY_PID"
replay_status="$?"
set -e
REPLAY_PID=""
stop_pid "$SAMPLER_PID"
SAMPLER_PID=""
"$SIM_PYTHON" "$TRACE_TOOL" finish --token "${REPLAY_DIR}/replay_total.token.json" >/dev/null
requested_status=success
if [[ "$replay_status" -ne 0 ]]; then requested_status=failed; fi
replay_finish_metadata="{}"
if [[ -f "${REPLAY_DIR}/replay_summary.json" ]]; then
    replay_finish_metadata="$($SIM_PYTHON - "${REPLAY_DIR}/replay_summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({"wall_clock_duration_sec": summary.get("complete_replay_wall_clock_sec"),
                  "actual_action_count": 0}, sort_keys=True))
PY
)"
fi
"$SIM_PYTHON" "$MANIFEST_TOOL" finish --run-dir "$REPLAY_DIR" --status "$requested_status" --exit-code "$replay_status" --metadata-json "$replay_finish_metadata"
[[ "$replay_status" -eq 0 ]] || exit "$replay_status"

"$SIM_PYTHON" "$ASSESS_TOOL" --output-root "$OUTPUT_ROOT" \
    --compatibility-run "$COMPATIBILITY_DIR" --causal-run "$CAUSAL_DIR" \
    --replay-dir "$REPLAY_DIR"

printf 'FULL_PROFILE_CAUSAL_PASS=yes\nOUTPUT_ROOT=%s\n' "$OUTPUT_ROOT"
