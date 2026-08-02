# RoboMME in-episode memory diagnosis — Gate A report

> Status: Gate A complete and audited. Gate B/C were explicitly deferred by the user to a new goal. This is a single-task, single-episode mechanism diagnosis, not a benchmark reproduction or a success-rate claim.

## Executive conclusion

Gate A passes for `ButtonUnmask`, episode 0, seed 7. The released MemER path succeeded in 249 actions, `recent_only` timed out at the strict 512-action limit, and the released `matched_random` control succeeded in 260 actions. Empty-start, reset, ExperienceRecord coverage, temporal provenance, fixed-trajectory controls, event mapping, and clamp validity checks all passed.

The strongest supported causal statement is narrow but useful: on the released trajectory, changing only current-episode memory changes the high-level output; after holding the observation history, current images, robot state, and task prompt fixed, those high-level changes alter the recomputed low-level action chunk. Early differences are primarily grounding changes. At calls 8, 9, and 15, `recent_only` also remains in the “press button” stage while released-full has moved to “pick up container”; neither a semantic-only nor a grounding-only clamp restores the released action because both fields differ, while the complete released high-level output restores it.

The experiment does **not** establish that a particular selected keyframe caused environment success, that an executed clamped action changes the later consequence, or that recurrent/TTT memory is needed. Exact simulator snapshot/restore was unavailable, the recomputed released action hashes did not exactly equal the original closed-loop hashes, and no clamp was executed. Under the required A–F threshold, the only valid current recommendation is **F. Collect more diagnostic evidence before training**.

## Scope and provenance

| Field | Value |
|---|---|
| Base upstream | `ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b` |
| Required reproduction base | `bac936bcfbedbc0f1f179e3f2d976e1d68ee9250` |
| Final Gate A correction commit | `7810e16ea60f74638d1b3dcce244b27e26d842a1` |
| Branch | `codex/robomme-in-episode-causal-map-v2` |
| Task / episode / seed | `ButtonUnmask` / `0` / `7` |
| Closed-loop budget | strict 512 executed actions |
| Training | `training_performed=false` |
| Cross-episode memory | `cross_episode_memory_used=false` |
| Future-frame memory | `future_frame_memory_used=false` |
| Benchmark reproduction | `benchmark_reproduced=false` |

Checkpoints recorded by the closed-loop manifest:

- GroundSG: `runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999`, revision `5db4d53ddb98c7f80cab08792dd53d985d712ab1`.
- MemER adapter: `runs/ckpts/vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300`, revision `a243356b18a33a8b812be06952e49d239e8e614d`.
- Qwen base: `/workspace/zhujinxian/checkpoints/Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
- Qwen GroundSG adapter: `runs/ckpts/vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200`, revision `a243356b18a33a8b812be06952e49d239e8e614d`.

The exact GPU entrypoints used during the accepted evidence chain were:

```bash
/bin/bash /workspace/zhujinxian/repos/robomme_policy_learning/scripts/robomme_in_episode_gate_a_2xh800.sh
/bin/bash /workspace/zhujinxian/repos/robomme_policy_learning/scripts/robomme_in_episode_gate_a_recover_1xh800.sh
/bin/bash /workspace/zhujinxian/repos/robomme_policy_learning/scripts/robomme_in_episode_gate_a_clamp_recover_1xh800.sh
```

The final correction entrypoint used exactly one H800, reused the accepted closed-loop trajectories and 192 fixed-trajectory predictions, reran only corrected fixed-input action clamps, and reaudited Gate A.

## GPU jobs and infrastructure history

| Job | GPUs | Scope | Result |
|---|---:|---|---|
| Initial Gate A preflight, commit `e91a208` | 2 H800 allocated | CPU tests and preflight | Failed in 7 s on readonly `EXPECTED_BRANCH`; no experimental inference. |
| Gate A main run, commit `aaa46be` | 2 H800 | Three closed-loop conditions, then replay | Closed-loop accepted; later replay phase failed and was not accepted. |
| Gate A recovery, commit `a768b10` | 1 H800 | Recompute all 192 fixed-trajectory predictions, clamps, audit | Replay accepted; clamp output later superseded after a high-level composition bug was found. |
| Clamp correction, commit `7810e16` | 1 H800 | Corrected clamps and Gate A reaudit | Success in about 35.4 s; authoritative Gate A result. |

The old malformed clamp files are preserved under `superseded_attempts/` and are excluded from the accepted conclusion.

## Episode-isolation audit

All ten isolation checks pass:

- Three closed-loop conditions started from canonical empty current-episode state.
- All three exit paths produced a verified empty reset: two successes and one timeout.
- All 65 high-level/action chunks have ExperienceRecords, covering exactly 1,021 executed actions.
- All action sidecars, before/after observations, timestamps, and inference latencies validate.
- 2,557 artifact reads were audited; there were no accepted cross-episode or future-frame reads and no rejected leakage attempts in the accepted runtime.
- Deterministic rejection tests cover cross-episode mutable reads, cross-task episode reads, future frames, and memory not strictly earlier than the decision.
- Existing released behavior and protected prior outputs retain their expected hashes.
- The final deterministic test log reports 130 passing tests.

## Closed-loop observations

These are three trajectories of one episode, not three independent trials and not a success-rate estimate.

| Condition | Status | Executed actions | Episode wall time |
|---|---|---:|---:|
| `released_full` | success | 249 | 345.30 s |
| `recent_only` | timeout | 512 | 484.06 s |
| `matched_random` | success | 260 | 357.79 s |

The main closed-loop job used SwiftShader CPU Vulkan fallback. Its total trace envelope was 1,376.96 s. The three episode-inclusive durations sum to 1,199.03 s.

## ButtonUnmask event-to-decision chain

1. At call 0 there is no selected memory, so all fixed-trajectory conditions reproduce the initial “press the button” output.
2. By call 1, `released_full` and `recent_only` first differ in grounding while retaining the same semantic stage. This proves immediate memory-read sensitivity, not selected-keyframe utility.
3. Calls 0–7 of the released trace repeat the canonical “press button” stage. Candidate writes occur at timesteps 0, 38, 56, and 96, but their physical content remains unresolved.
4. At call 8 / timestep 120, the released trace first changes to “pick up the container that hides the red cube.” This is deterministic policy-stage-transition evidence; it is not a deterministically observed physical button/unmask event.
5. Dropping selected frame 120 is applicable on seven later calls. The semantic stage remains equal to released-full on all seven, but grounding/output changes occur at calls 9, 10, and 15. Thus this frame is traceably read and affects where-to-act, while unique necessity for what-next reasoning is not shown.
6. The released trajectory succeeds at action 249. The independent `recent_only` trajectory emits “press the button” for all 32 high-level calls and times out at action 512. `matched_random` follows a different successful trajectory and finishes at action 260.

The event map contains 11 events and 82 decision-event links. Except for trace-level repetition and the policy-stage transition, candidate physical event labels remain unresolved.

## Fixed-trajectory controls

The released trajectory, recent observations, timestep, and pre-call memory snapshot were held fixed. Each counterfactual was one-call only; its output and state were not consumed by a later closed-loop decision.

| Condition | Applicable calls | Canonical-stage agreement | Exact parsed output | Mean visible memories | Mean latency |
|---|---:|---:|---:|---:|---:|
| `released_full` | 16 | 100.0% | 100.0% | 4.19 | 17.63 s |
| `recent_only` | 16 | 50.0% | 25.0% | 0.00 | 11.57 s |
| `matched_random` | 16 | 87.5% | 43.8% | 4.19 | 17.45 s |
| `matched_age_random` | 16 | 87.5% | 62.5% | 4.19 | 17.50 s |
| `matched_duplicate_recent` | 16 | 87.5% | 18.8% | 4.19 | 17.56 s |
| `selected_event_drop` | 7 | 100.0% | 57.1% | 5.86 | 20.38 s |
| `temporal_order_shuffle` | 12 | 75.0% | 8.3% | 5.33 | 19.64 s |
| `latest_k_1` | 16 | 50.0% | 25.0% | 0.94 | 12.91 s |
| `latest_k_2` | 16 | 56.3% | 31.3% | 1.69 | 13.95 s |
| `latest_k_4` | 16 | 100.0% | 56.3% | 2.94 | 15.75 s |
| `latest_k_8` | 16 | 100.0% | 93.8% | 4.13 | 17.43 s |
| `initial_plus_recent` | 15 | 46.7% | 20.0% | 1.00 | 13.61 s |

Interpretation:

- Memory count alone is insufficient: duplicate-recent matches the released selected-memory count but has only 18.8% exact parsed agreement.
- Age matching narrows the random-control ambiguity but still changes two canonical stages and many groundings.
- Order matters on this fixed trajectory: shuffling retains the same items yet has only 75% stage and 8.3% exact-output agreement on applicable calls.
- The smallest K with maximal canonical-stage agreement is K=4. It is 1.88 s/call faster than full on this replay, but exact output agreement is only 56.3% and mean grounding distance remains 26.08 scaled pixels. K=4 is therefore a promising simple baseline, not a validated replacement.
- `initial_plus_recent` does not preserve the released stage transition and is not an adequate explanation of the released behavior.

## Corrected semantic / grounding / action factorization

The accepted clamp run contains 114 rows: 110 usable action rows and four explicit `not_applicable` rows. Six selected calls were tested: 1, 2, 4, 8, 9, and 15. Within each call, the observation history, current front/wrist image, robot state, and task prompt have identical hashes; the low-level server was reset before each unique high-level input.

Among 16 condition/call pairs where the unclamped alternative action differs from recomputed released-full:

| Source condition | Action divergences | Semantic-only clamp restores | Grounding-only clamp restores | Full output clamp restores |
|---|---:|---:|---:|---:|
| `recent_only` | 5 | 0 | 2 | 5 |
| `matched_age_random` | 3 | 0 | 3 | 3 |
| `latest_k_4` | 2 | 0 | 2 | 2 |
| `selected_event_drop` | 2 | 0 | 2 | 2 |
| `initial_plus_recent` | 4 | 0 | 1 | 4 |
| **Total** | **16** | **0** | **8** | **16** |

“Semantic-only restores = 0” does not mean semantics are irrelevant. At the late `recent_only` and `initial_plus_recent` calls, both the semantic stage and grounding coordinates differ. Substituting the released semantic text while retaining the alternative coordinates, or substituting released coordinates while retaining the wrong semantic stage, produces a third prompt rather than the released prompt. Only the complete released output restores the recomputed released action.

For matched-age, latest-K4, and selected-event-drop divergences in the selected calls, the canonical semantic stage is already the same; grounding-only replacement exactly restores the recomputed released action. This is direct fixed-input evidence that those particular differences propagate through the where-to-act interface.

## Why `recent_only` failed

The failure is localized to a trace-supported chain, with one unresolved link:

- Removing non-local current-episode memory changes grounding from call 1.
- On the released fixed trajectory, `recent_only` first changes semantic stage at call 8 and agrees with the released stage on only 8/16 calls.
- On its own closed-loop trajectory, `recent_only` never changes from “press button” across 32 calls and exhausts all 512 actions.
- At selected calls 1 and 2, grounding replacement alone restores the recomputed released action.
- At calls 8, 9, and 15, both stage and coordinates must be restored together to reproduce the recomputed released action.

This supports a combination of task-belief/what-next and grounding failure after removing non-local episode evidence. It does **not** prove Consequence Assimilation failure: the ExperienceRecords lack an operational oracle annotation showing that an informative physical consequence occurred, was visible to the policy, and was later ignored or contradicted.

## Why `matched_random` succeeded

`matched_random` success narrows, but does not resolve, the mechanism:

- It succeeds in 260 actions despite only 43.8% exact parsed agreement with released-full on the fixed released trajectory.
- Its canonical stage agrees on 14/16 calls, so much of the coarse what-next sequence survives while grounding and wording often change.
- Success therefore shows that the released selector/content is not uniquely necessary for this single episode and that the executor/environment tolerates at least some alternative same-episode histories.
- It does not show that arbitrary history is generally helpful, that memory content is irrelevant, or that the control is semantically matched. The stronger matched-age and duplicate-recent controls were fixed-trajectory diagnostics only and were not run closed-loop.

## Action and consequence evidence

The ExperienceRecords prove exact action coverage and before/after observation timing. They record terminal success/timeout and visible observations after each executed prefix. They do not provide deterministic object-state or task-progress annotations for the button press, unmask, grasp, or later container state.

Consequently:

- One-call high-level sensitivity: supported.
- Fixed-trajectory high-level causal effect: supported.
- Fixed-input low-level action-policy effect: supported relative to a recomputed released reference.
- Executed clamped-action consequence: unavailable.
- Consequence Assimilation failure: insufficient evidence and intentionally not labeled.

## Compute and resource observations

- The 192 sequential Qwen replay calls took 2,936.61 s (48.94 min). This is why the recovery job appeared slow; it was not one episode rollout.
- The three closed-loop episodes together took 1,199.03 s (19.98 min), with individual durations of 5.75–8.07 min.
- Closed-loop Qwen inference accounted for 969.14 s over 65 calls, mean 14.91 s/call; this dominates the rollout cost.
- Low-level inference totaled only 7.07 s over the same 65 calls.
- In the original two-GPU run, peak observed memory was about 8,852 MiB on the low-level GPU and 10,088 MiB on the simulator/Qwen GPU. During Qwen inference, the low-level GPU had 0% mean utilization while remaining allocated.
- The corrected clamp job completed successfully on one H800. Future profiling should default to one H800 unless simultaneous memory pressure is measured to require more.

## Evidence-content assessment

| Content | Current evidence | Assessment |
|---|---|---|
| E1 static visual evidence | Selected same-episode frames change grounding; dropping frame 120 changes later grounding. | Supported as useful content, but no individual keyframe is proven necessary for success. |
| E2 structured task belief | Full and recent diverge at the “press → pick” transition; recent stays in the old stage closed-loop. | Supported as a plausible missing representation; structured encoding itself was not tested. |
| E3 observation-action-consequence | Before/after observations exist, but informative consequence and later contradiction are not operationally annotated. | Insufficient evidence. |
| E4 dense motion/feedback history | No released FrameSamp checkpoint or controlled dense-history baseline is available locally. | Unobservable in Gate A. |

## Evidence relevant to recurrent / TTT memory

Gate A does not justify an M3 recurrent state or M4 TTT fast-weight carrier. A small explicit K=4 buffer reproduces the released canonical stage on all 16 fixed calls and is faster, which is evidence against claiming recurrent necessity from this trajectory. Grounding remains imperfect and the closed-loop K=4 behavior is unknown, so a compressed persistent state may still become relevant if later tasks show dense/high-frequency or consequence-dependent needs. That evidence must repeat across two episodes or two tasks and survive executor and simpler-buffer controls.

## Exactly one current implementation recommendation

**F. Collect more diagnostic evidence before training.**

The A–E recurrence threshold is not met: evidence comes from one episode of one task; Oracle executor control, executed clamp consequences, cross-task recurrence, and cross-episode recurrence are missing. The recommendation is therefore forced by protocol, not selected by preference.

Evidence against F: Gate A already gives actionable signals—E1 grounding sensitivity, an E2-like stage transition, a traceable selected-event intervention, and a K=4 latency/semantics tradeoff. These signals might tempt immediate implementation. They are still insufficient to identify a general information need or carrier without overfitting ButtonUnmask episode 0.

## Constructive suggestions for the next goal

1. Keep one H800 as the default. Run each task/condition independently and materialize successful conditions atomically so a web-job timeout does not invalidate completed evidence.
2. Promote `latest_k_4` to the first simple closed-loop comparison. It is the smallest fixed-trajectory buffer preserving the released semantic stage, but it must be tested for grounding and trajectory outcomes.
3. Add deterministic simulator object/task-state annotations before claiming Consequence Assimilation. Record whether the button press/unmask/grasp consequence occurred, whether it was policy-visible, and whether a later decision contradicted it.
4. Add exact simulator snapshot/restore or deterministic prefix replay. Without state equivalence, keep clamps action-only; with it, execute semantic, grounding, and full clamps and compare consequences.
5. Use Oracle GroundSG to separate executor feasibility from memory failure. Do not interpret a memory condition on a task where Oracle cannot complete the low-level interaction.
6. Treat matched-age as the strongest current same-episode wrong-memory control. Run it closed-loop only on tasks where event age and semantic relevance remain interpretable.
7. Avoid exhaustive 192-call replay on every breadth task. First collect primary closed-loop traces, then run targeted controls only around observed divergence/event windows.
8. If FrameSamp+Modul remains unavailable, record `unavailable` with the checkpoint search evidence; do not fabricate semantic or grounding labels.
9. Preserve the strict distinction among output sensitivity, fixed-trajectory effect, closed-loop trajectory effect, within-episode repetition, across-episode repetition, and across-task repetition.

## Remaining confounds

- Single task and single episode.
- No Oracle closed-loop executor control in Gate A.
- No closed-loop matched-age, duplicate-recent, selected-event-drop, temporal-shuffle, K=4, K=8, or initial-plus-recent trajectories.
- Candidate event frames lack deterministic physical labels.
- No simulator-state-equivalent action-clamp execution.
- Recomputed released action hashes differ from original closed-loop action hashes at all six selected calls.
- SwiftShader rather than native Vulkan rendered the accepted closed-loop run.
- Qwen latency varies with prompt image count, and counterfactual conditions have different prompt sizes.
- Closed-loop success differences are observed trajectories, not randomized repeated causal estimates.
- Gate B/C evidence is intentionally absent and deferred to a new goal by the user.

## Authoritative artifacts

- Gate A run manifest: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/run_manifest.json`
- Completion state: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/completion_audit.json`
- Isolation audit: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/episode_isolation/isolation_test_report.json`
- ExperienceRecords: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/experience_records/ButtonUnmask/0/`
- Event map: `research/history_probe/IN_EPISODE_EVENT_MAP.md`
- Event records: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/event_records.jsonl`
- Contact sheets: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/contact_sheets/`
- Fixed-trajectory replay: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/replay_predictions.jsonl`
- Latest-K curve: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/latest_k_curve.json`
- Corrected clamp results: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/button_unmask_calibration/clamp_results.jsonl`
- Superseded clamp archive: `/workspace/zhujinxian/outputs/robomme_in_episode_causal_map_v2/superseded_attempts/gate_a_clamp_superseded_7810e16e_20260802T123742Z/`

The root `completion_audit.json` correctly remains `acceptance_passed=false` because the original broader Gate B/C acceptance is not complete. Its `gate_a_passed=true` field is the authoritative state for this report.
