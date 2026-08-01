# RoboMME MemER minimal reproduction

This directory implements a bounded, observable reproduction of the official
RoboMME-adapted MemER pipeline at upstream commit
`ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b`. It does not train a model and
does not extract the full RoboMME dataset.

## Compatibility modes

- `robomme_exact` is the default. For valid official responses it retains the
  released prompt, relative keyframe mapping, distance-8 clustering, upper
  median selection, and 1000-to-256 coordinate scaling. It also makes empty
  memory, short histories, malformed JSON, and invalid relative positions
  deterministic and observable.
- `author_release` intentionally retains the released empty-memory,
  short-history, and fallback exceptions for regression comparison.

Every MemER high-level call can write JSONL containing the raw response, parsed
JSON, prompt image count/order, relative and absolute candidates, invalid
positions, selected medians, memory before/after, fallback state, and subgoal
transition.

## Pinned resources

| Resource | Classification | Revision | Expected archive SHA-256 |
| --- | --- | --- | --- |
| Qwen/Qwen3-VL-4B-Instruct | full base checkpoint | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | local shard hashes are recorded by the audit |
| MemER checkpoint-1300 | LoRA adapter | `a243356b18a33a8b812be06952e49d239e8e614d` | `8483177bbbbea73359af23dbc2d60cd521b18c69aaeff4c42726bfc8cc0a0cac` |
| QwenVL grounded checkpoint-1200 | LoRA adapter | `a243356b18a33a8b812be06952e49d239e8e614d` | `0d6ed2574c88cc503e9f011a84b57530268e50c6d438ab1f6d6f7c511bba72dd` |
| GroundSG 79999 | full policy checkpoint | `5db4d53ddb98c7f80cab08792dd53d985d712ab1` | `4a9577f5afa8e5225cb2e69e3820d4c7e5c7deb18f2ef00c10b4401eab575f94` |

`resource_audit.py` verifies exact archive sizes and hashes, rejects traversal,
symbolic links, and special files, and extracts only inference files from LoRA
archives. GroundSG is a full policy checkpoint and is extracted in full.

## Verified results

### Frozen minimal-reproduction milestone

The completed reproduction is frozen at source commit
`bac936bcfbedbc0f1f179e3f2d976e1d68ee9250` by annotated tag
`robomme-memer-minimal-repro-20260731`. Its protected run directory is:

`/workspace/zhujinxian/outputs/robomme_memer_repro/closed_loop/button_unmask_ep0/button-unmask-ep0-20260731T085615Z`

The shared evidence manifests recorded for that milestone are:

| Manifest | SHA-256 |
| --- | --- |
| `resource_manifest.json` | `b4b6f77b5b91f0d3f50ee8975a58122edea2a45bfebb1db6e7e87e4bceb0823b` |
| `environment_manifest.json` | `99ceea111a1a91323800ac98656553df984613001ea68194898a810f6f074665` |
| `source_manifest.json` | `d3818140b0c55a1731beab9dfdda326248f2435ddec6c7fffc2f3960d67310a9` |

Those prior artifacts are immutable inputs to this profiling work and must
not be overwritten or appended to.

The minimal two-H800 closed-loop job completed successfully on 2026-07-31.
It ran the released evaluation pipeline in this order:

| Policy | Actions | Episode result |
| --- | ---: | --- |
| Oracle | 238 | success |
| ordinary QwenVL grounded | 257 | timeout, not successful |
| MemER | 249 | success |

The MemER episode made 16 high-level VLM calls in `robomme_exact` mode with
zero parse errors and zero fallbacks. It recorded 9 memory transitions and 8
subgoal transitions, with final memory indices
`[0, 38, 56, 96, 120, 146, 168, 184, 216]`.

All three H.264 videos were decoded and frame-count checked (239 Oracle, 257
QwenVL, and 250 MemER frames). The local run directory is
`/workspace/zhujinxian/outputs/robomme_memer_repro/closed_loop/button_unmask_ep0/button-unmask-ep0-20260731T085615Z`;
its `successful_run_validation.json` records the video hashes and validation
evidence. These artifacts are intentionally not committed to Git.

The same source revision also passes all 56 CPU MemER tests. An offline GPU
smoke test loaded the pinned Qwen3-VL-4B base model plus the official adapter
and returned a valid grounded subgoal. Native H800 Vulkan rendering was not
available on this cluster node, so the completed simulator job automatically
used the verified CPU SwiftShader fallback.

This proves the minimal end-to-end integration only. It does not establish a
full benchmark score, and `training_performed` remains false.

## Deterministic checks

Run the CPU suite:

```bash
/workspace/zhujinxian/envs/robomme-policy/bin/python -m pytest -q tests/memer
```

Audit all resources:

```bash
/workspace/zhujinxian/envs/robomme-sim/bin/python   research/memer_repro/resource_audit.py audit   --output /workspace/zhujinxian/outputs/robomme_memer_repro/resource_manifest.json   --require-all
```

## GPU task entrypoints

The development shell intentionally has no GPU.

### Current mechanism-diagnosis job

The current profiling stage deliberately remains one task and one episode:
`ButtonUnmask`, episode 0. It profiles Oracle, ordinary QwenVL, and released
MemER compatibility behavior, then runs the three MemER read conditions
(`released_full`, `recent_only`, and seeded `matched_random`) plus fixed-
trajectory causal replay. Submit the complete two-H800 workflow with:

```bash
cd /workspace/zhujinxian/repos/robomme_policy_learning && NVIDIA_DRIVER_CAPABILITIES=all OUTPUT_ROOT=/workspace/zhujinxian/outputs/robomme_memer_profile_causal /bin/bash scripts/robomme_memer_profile_causal_full_2xh800.sh
```

The lower-level runner accepts comma-separated `TASKS`, `EPISODE_IDS`, and
`METHODS`, and its summaries report task/method episode counts, successes, and
success percentages. That capability is reserved for the next stage; the
command above does not silently expand the current diagnostic scope.

The staged interpretation is:

1. one episode: mechanism diagnosis and hypothesis generation (current);
2. six tasks by three episodes: stable baseline-weakness validation;
3. ten to twenty episodes on the selected weakness: targeted confirmation;
4. the complete official benchmark: comparison with a new method.

- Allocate exactly one H800 (80 GB) and run
  `/bin/bash scripts/robomme_memer_offline_smoke_1xh800.sh`.
- Allocate exactly two H800s (80 GB each), set
  `NVIDIA_DRIVER_CAPABILITIES=all`, and run
  `/bin/bash scripts/robomme_memer_closed_loop_2xh800.sh`.
  GPU 0 hosts GroundSG; GPU 1 runs the simulator and VLM. The entrypoint first
  loads the persistent SAPIEN 3.0.0b1 overlay that already completed an
  H800 SAPIEN rollout on this cluster, then probes native NVIDIA Vulkan.
  SAPIEN 3.0.2 remains in the base simulator environment but is not used by
  this entrypoint because it found no rendering device on the same H800 nodes.
  The entrypoint enforces Oracle, ordinary QwenVL grounded, then MemER on
  ButtonUnmask episode 0, with a recorded 256-action diagnostic bound that can
  be overridden through `MAX_STEPS`.

  If that native probe fails, the same command automatically falls back to
  CPU SwiftShader extracted beneath `/workspace/zhujinxian/envs` from Google
  Chrome for Testing Stable `151.0.7922.71` (revision `1654411`). The pinned
  120,170,857-byte archive SHA-256 is
  `7dd9d23b46fa7a9bfa26f1af96f413e0514c32698f6a43a57e1ade48d88a6578`.
  Before policy restore, the entrypoint verifies all 1,192 SAPIEN overlay
  files plus the SwiftShader library and ICD, selects the supported fallback
  device as `pci:0`, and proves a SAPIEN RenderSystem. It never installs or
  modifies packages in the task image, and unset eval arguments retain the
  released ManiSkill renderer default.
- `/bin/bash scripts/train_mme_vla_h800.sh` is the future 1-8 H800 training
  entrypoint. It auto-detects the allocation, derives a divisible global batch,
  uses all visible devices for FSDP, and fails before JAX initialization unless
  `DATASET_PATH` points to a fully prepared VLA dataset. It has not been run as
  part of this reproduction.

All scripts are offline-only at execution time. Output is written beneath
`/workspace/zhujinxian/outputs/robomme_memer_repro/` (training uses the
separate `robomme_training_jobs` root). A completed closed-loop run is a
minimal simulator reproduction, not a benchmark reproduction.

## Next steps

1. Run more tasks, episodes, and seeds for Oracle, QwenVL, and MemER, then
   aggregate task-level success rates and confidence intervals.
2. Inspect the ordinary QwenVL timeout and determine whether it is a policy
   failure or only needs a larger action budget before comparing baselines.
3. Keep SwiftShader as the reproducible fallback while separately diagnosing
   native NVIDIA Vulkan availability and performance on H800 worker nodes.
4. Run the official full evaluation protocol before making benchmark-level
   claims. Training is optional and should begin only after a prepared VLA
   dataset is available and an evaluation result motivates a new checkpoint.
