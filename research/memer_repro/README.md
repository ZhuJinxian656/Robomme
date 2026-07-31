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

- Allocate exactly one H800 (80 GB) and run
  `/bin/bash scripts/robomme_memer_offline_smoke_1xh800.sh`.
- Allocate exactly two H800s (80 GB each), set
  `NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility,video` (or `all`) in the
  task environment before the container starts, and run
  `/bin/bash scripts/robomme_memer_closed_loop_2xh800.sh`.
  GPU 0 hosts GroundSG; GPU 1 runs RoboMME and the VLM. The entrypoint enforces
  Oracle, ordinary QwenVL grounded, then MemER on ButtonUnmask episode 0.
  It uses the Vulkan loader and vendor manifests from the simulator environment
  below `/workspace/zhujinxian`, resolves the runtime-mounted NVIDIA driver to
  a run-local ICD, and proves a CUDA SAPIEN RenderSystem before restoring the
  policy checkpoint. It never installs packages into the task image. The
  host-matched NVIDIA driver library itself must still be injected by the GPU
  runtime; exporting driver capabilities only inside the shell entry command is
  too late to request that mount.
- `/bin/bash scripts/train_mme_vla_h800.sh` is the future 1-8 H800 training
  entrypoint. It auto-detects the allocation, derives a divisible global batch,
  uses all visible devices for FSDP, and fails before JAX initialization unless
  `DATASET_PATH` points to a fully prepared VLA dataset. It has not been run as
  part of this reproduction.

All scripts are offline-only at execution time. Output is written beneath
`/workspace/zhujinxian/outputs/robomme_memer_repro/` (training uses the
separate `robomme_training_jobs` root). A completed closed-loop run is a
minimal simulator reproduction, not a benchmark reproduction.
