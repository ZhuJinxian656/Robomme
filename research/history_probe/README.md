# RoboMME history causality probe v0

This directory contains the frozen, offline history-causality probe for the
official RoboMME perceptual FrameSamp policy. It evaluates seven paired memory
conditions without training and without running the simulator.

The implementation is based on upstream repository commit
`ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b`. Its strict-past baseline adapts
the official inclusive even-spacing helper by passing `t - 1`, so every history
index is strictly earlier than the current timestep. All conditions preserve
the same 32-frame/512-token interface, current observations, action targets,
flow noise, and interpolation time.

## Frozen conditions

1. `correct_uniform`
2. `zero_memory`
3. `same_episode_shuffled`
4. `same_episode_reversed`
5. `cross_episode_swapped`
6. `distractor_augmented`
7. `random_history`

The authoritative completed run is
`robomme-history-probe-v0-20260729T083909Z`. It used 256 distinct recipient
samples across `PickXtimes`, `VideoUnmaskSwap`, and `VideoPlaceOrder`, one seed,
and produced 1,792 rows. The two-sample correct-only gate completed before the
full probe and had exact official-loss parity. No training or simulator episode
was performed.

The compact committed result is in
[`RESULT_SUMMARY.json`](RESULT_SUMMARY.json). The full outputs remain outside
Git:

```text
/workspace/zhujinxian/outputs/robomme_history_probe/robomme-history-probe-v0-20260729T083909Z/
```

The full `summary.json` SHA-256 is
`cfb4a36ff41f70ebe2730c809f22695a5e3032aafac15a38b6cf92df2bae3cae`;
the full `run_manifest.json` SHA-256 is
`85624af6ec8d6ca690827ba6ce05bf9883ea9048b2aadc8018d390a597f7a72f`.

## Verification

Run the deterministic CPU contracts with:

```bash
/workspace/zhujinxian/envs/robomme-policy/bin/python -m pytest -q tests/history_probe
```

The freeze verification on 2026-07-31 passed all 58 tests.

The completed GPU probe invocation, reconstructed verbatim from its manifest,
was:

```bash
/workspace/zhujinxian/envs/robomme-policy/bin/python \
  research/history_probe/run_offline_probe.py \
  --config research/history_probe/configs/probe_smoke.yaml \
  --dataset-path /workspace/zhujinxian/datasets/robomme/robomme_preprocessed_data_sample \
  --checkpoint-path /workspace/zhujinxian/checkpoints/robomme/perceptual-framesamp-modul/79999 \
  --output-root /workspace/zhujinxian/outputs/robomme_history_probe \
  --run-name robomme-history-probe-v0-20260729T083909Z \
  --tasks PickXtimes,VideoUnmaskSwap,VideoPlaceOrder \
  --max-samples 256 \
  --batch-size 1 \
  --num-workers 0 \
  --smoke-correct-samples 2 \
  --conditions correct_uniform,zero_memory,same_episode_shuffled,same_episode_reversed,cross_episode_swapped,distractor_augmented,random_history \
  --seeds 0 \
  --require-jax-gpu \
  --no-train
```

This command is recorded for provenance; do not reuse the same run name when
launching a new run.
