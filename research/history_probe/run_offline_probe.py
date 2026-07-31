#!/usr/bin/env python3
"""GPU-only, read-only offline causality probe for RoboMME history memory.

The command deliberately performs no training and never writes a checkpoint.
Heavy JAX/RoboMME imports happen only after an H800 preflight succeeds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
import csv
from dataclasses import asdict, dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import platform
import re
import subprocess
import sys
import traceback
from typing import Any


ALL_CONDITIONS = (
    "correct_uniform",
    "zero_memory",
    "same_episode_shuffled",
    "same_episode_reversed",
    "cross_episode_swapped",
    "distractor_augmented",
    "random_history",
)
DONOR_CONDITIONS = frozenset(
    {"cross_episode_swapped", "distractor_augmented"}
)
EXPECTED_TASKS = (
    "PickXtimes",
    "VideoUnmaskSwap",
    "VideoPlaceOrder",
)
MAX_DISTINCT_SAMPLES = 256
CATALOG_SCHEMA = "robomme_episode_catalog_v1"
CATALOG_MAPPING_METHOD = "front_rgb_sha256"


class ProbeError(RuntimeError):
    """An expected fail-closed probe error."""


@dataclass(frozen=True)
class CatalogEpisode:
    epis_idx: int
    raw_episode_id: str | None
    task_name: str | None
    difficulty: str | None
    split: str | None
    num_timesteps: int | None
    keyframe_indices: tuple[int, ...] | None


@dataclass(frozen=True)
class LoadedCatalog:
    episodes: Mapping[int, CatalogEpisode]
    scope_tasks: tuple[str, ...]
    out_of_scope_episode_ids: frozenset[int]
    expected_episode_count: int
    preprocessed_episode_count: int


@dataclass(frozen=True)
class SampleRef:
    sample_index: int
    epis_idx: int
    step_idx: int
    task_name: str | None
    difficulty: str | None
    split: str | None
    num_timesteps: int | None
    keyframe_indices: tuple[int, ...] | None

    @property
    def progress(self) -> float | None:
        if self.num_timesteps is None or self.num_timesteps <= 1:
            return None
        return min(max(self.step_idx / (self.num_timesteps - 1), 0.0), 1.0)


@dataclass(frozen=True)
class PreparedProbeTarget:
    target: SampleRef
    transform_seed_base: int
    correct_history: Any
    official_current: Mapping[str, Any]
    current_digest: str
    annotation: Mapping[str, Any]
    correct_observation: Any
    actions: Any


@dataclass(frozen=True)
class CorrectEvaluation:
    root_rng: Any
    result: Any
    loss: float
    parity_error: float | None


def _smoke_target_plan(
    targets: Sequence[SampleRef],
    distinct_target_count: int,
) -> tuple[SampleRef, ...]:
    if distinct_target_count < 1:
        raise ProbeError("correct-only smoke requires at least one distinct target")
    if distinct_target_count > len(targets):
        raise ProbeError(
            "correct-only smoke requested more distinct targets than selection "
            f"provided: requested={distinct_target_count}, selected={len(targets)}"
        )
    selected = tuple(targets[:distinct_target_count])
    sample_indices = [target.sample_index for target in selected]
    if len(sample_indices) != len(set(sample_indices)):
        raise ProbeError("correct-only smoke targets must be distinct samples")
    return selected


def _execute_correct_only_phase(
    targets: Sequence[SampleRef],
    run_one: Callable[[SampleRef], Any],
) -> dict[int, Any]:
    """Run every correct-only smoke target before returning to the probe."""

    completed: dict[int, Any] = {}
    for target in targets:
        if target.sample_index in completed:
            raise ProbeError(
                f"duplicate correct-only smoke sample_index={target.sample_index}"
            )
        completed[target.sample_index] = run_one(target)
    return completed


def _new_probe_phase_manifest(
    smoke_targets: Sequence[SampleRef],
    smoke_seed: int,
    conditions: Sequence[str],
) -> dict[str, Any]:
    return {
        "correct_only_smoke": {
            "status": "running",
            "completed": False,
            "required_before_probe": True,
            "started_at_utc": _utc_now(),
            "requested_distinct_targets": len(smoke_targets),
            "selected_sample_indices": [
                target.sample_index for target in smoke_targets
            ],
            "seed": smoke_seed,
            "condition": "correct_uniform",
            "records": [],
        },
        "all_conditions_probe": {
            "status": "not_started",
            "started_after_correct_only_smoke": False,
            "conditions": list(conditions),
        },
    }


def _summary_run_metadata(
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    phases = manifest.get("phases")
    if not isinstance(phases, Mapping):
        raise ProbeError("run manifest is missing phase audit data")
    smoke = phases.get("correct_only_smoke")
    probe = phases.get("all_conditions_probe")
    if not isinstance(smoke, Mapping) or smoke.get("status") != "completed":
        raise ProbeError("cannot summarize before correct-only smoke completes")
    if smoke.get("completed") is not True:
        raise ProbeError("correct-only smoke completion marker is not true")
    if not isinstance(probe, Mapping) or probe.get("status") != "completed":
        raise ProbeError("cannot summarize before all-conditions probe completes")
    return {
        "run_name": config["run_name"],
        "seeds": config["seeds"],
        "conditions": config["conditions"],
        "correct_only_smoke": dict(smoke),
        "all_conditions_probe": dict(probe),
        "training_performed": False,
    }


class Tee:
    def __init__(self, *streams: Any):
        self.streams = streams

    def __getattr__(self, name: str) -> Any:
        """Expose the primary stream's full file-like interface."""
        return getattr(self.streams[0], name)

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def close(self) -> None:
        """Do not close borrowed process streams when a logging handler exits."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _comma_list(value: str | None) -> list[str] | None:
    if value is None:
        return None
    result = [item.strip() for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("comma-separated list cannot be empty")
    return result


def _integer_list(value: str | None) -> list[int] | None:
    items = _comma_list(value)
    if items is None:
        return None
    try:
        return [int(item) for item in items]
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a GPU-only, no-training RoboMME history causality probe. "
            "The command fails closed without one visible H800."
        )
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--checkpoint-path", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--tasks", type=_comma_list)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--smoke-correct-samples", type=int)
    parser.add_argument("--conditions", type=_comma_list)
    parser.add_argument("--seeds", type=_integer_list)
    parser.add_argument("--require-jax-gpu", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    return parser


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ProbeError(f"config does not exist: {path}")
    try:
        import yaml
    except ImportError as error:
        raise ProbeError("PyYAML is required to read probe config") from error
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ProbeError("probe config must contain a YAML mapping")
    return loaded


def _dump_yaml(path: Path, value: Mapping[str, Any]) -> None:
    try:
        import yaml

        text = yaml.safe_dump(
            dict(value), sort_keys=True, allow_unicode=True
        )
    except ImportError:
        text = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolved_config(args: argparse.Namespace, raw: Mapping[str, Any]) -> dict[str, Any]:
    def choose(cli_name: str, config_name: str, default: Any) -> Any:
        cli_value = getattr(args, cli_name)
        return raw.get(config_name, default) if cli_value is None else cli_value

    config_path = args.config.resolve()
    episode_catalog = raw.get("episode_catalog")
    if episode_catalog:
        episode_catalog = Path(str(episode_catalog))
        if not episode_catalog.is_absolute():
            episode_catalog = (config_path.parent / episode_catalog).resolve()
        episode_catalog = str(episode_catalog)

    config: dict[str, Any] = {
        "schema_version": int(raw.get("schema_version", 1)),
        "official_train_config": "mme_vla_suite",
        "required_history_config": "perceptual-framesamp-modul.yaml",
        "dataset_path": str(args.dataset_path.resolve()),
        "checkpoint_path": str(args.checkpoint_path.resolve()),
        "output_root": str(args.output_root.resolve()),
        "run_name": args.run_name,
        "tasks": choose("tasks", "tasks", list(EXPECTED_TASKS)),
        "max_samples": choose("max_samples", "max_samples", 8),
        "batch_size": choose("batch_size", "batch_size", 1),
        "num_workers": choose("num_workers", "num_workers", 0),
        "smoke_correct_samples": choose(
            "smoke_correct_samples", "smoke_correct_samples", 2
        ),
        "conditions": choose(
            "conditions", "conditions", list(ALL_CONDITIONS)
        ),
        "seeds": choose("seeds", "seeds", [0]),
        "episode_catalog": episode_catalog,
        "scan_limit": int(raw.get("scan_limit", 20_000)),
        "min_timestep": int(raw.get("min_timestep", 32)),
        "distractor_frames": int(raw.get("distractor_frames", 8)),
        "near_keyframe_radius": int(raw.get("near_keyframe_radius", 3)),
        "parity_atol": float(raw.get("parity_atol", 2e-5)),
        "parity_rtol": float(raw.get("parity_rtol", 2e-5)),
        "require_jax_gpu": bool(args.require_jax_gpu),
        "no_train": bool(args.no_train),
        "training_performed": False,
    }
    for key in ("tasks", "conditions"):
        if isinstance(config[key], str):
            config[key] = _comma_list(config[key])
        config[key] = list(config[key])
    if isinstance(config["seeds"], str):
        config["seeds"] = _integer_list(config["seeds"])
    config["seeds"] = [int(seed) for seed in config["seeds"]]
    _validate_config(config)
    return config


def _validate_config(config: Mapping[str, Any]) -> None:
    if not config["require_jax_gpu"]:
        raise ProbeError(
            "--require-jax-gpu is mandatory; CPU execution is intentionally disabled"
        )
    if not config["no_train"]:
        raise ProbeError(
            "--no-train is mandatory; this program never authorizes training"
        )
    if config["batch_size"] != 1:
        raise ProbeError("batch_size must be exactly 1")
    if config["num_workers"] != 0:
        raise ProbeError("num_workers must be exactly 0")
    if not 1 <= int(config["max_samples"]) <= MAX_DISTINCT_SAMPLES:
        raise ProbeError(
            f"max_samples must be in [1, {MAX_DISTINCT_SAMPLES}]"
        )
    if not 1 <= int(config["smoke_correct_samples"]) <= int(
        config["max_samples"]
    ):
        raise ProbeError(
            "smoke_correct_samples must be between one and max_samples; "
            "it counts distinct targets, not sample/seed pairs"
        )
    if int(config["scan_limit"]) < int(config["max_samples"]):
        raise ProbeError("scan_limit must be at least max_samples")
    if int(config["min_timestep"]) < 32:
        raise ProbeError(
            "min_timestep must be at least 32 so every probe condition has "
            "the fixed 32-frame/512-token memory interface"
        )
    if not 1 <= int(config["distractor_frames"]) <= 32:
        raise ProbeError("distractor_frames must be in [1, 32]")
    unknown = set(config["conditions"]) - set(ALL_CONDITIONS)
    if unknown:
        raise ProbeError(f"unsupported conditions: {sorted(unknown)}")
    if len(config["conditions"]) != len(set(config["conditions"])):
        raise ProbeError("conditions must be unique")
    if set(config["conditions"]) != set(ALL_CONDITIONS):
        raise ProbeError(
            "the causality probe requires all seven history conditions"
        )
    if not config["seeds"]:
        raise ProbeError("at least one seed is required")
    if len(config["seeds"]) != len(set(config["seeds"])):
        raise ProbeError("seeds must be unique")
    if not config["tasks"]:
        raise ProbeError("at least one canonical task is required")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(config["run_name"])):
        raise ProbeError(
            "run-name may contain only letters, digits, dot, underscore, and dash"
        )


def _run_checked(command: Sequence[str], *, cwd: Path | None = None) -> str:
    result = subprocess.run(
        list(command),
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ProbeError(f"{command[0]} failed: {detail}")
    return result.stdout.strip()


def _gpu_preflight() -> dict[str, Any]:
    query = _run_checked(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    devices = [line.strip() for line in query.splitlines() if line.strip()]
    if len(devices) != 1:
        raise ProbeError(
            f"expected exactly one visible GPU, found {len(devices)}"
        )
    fields = [item.strip() for item in devices[0].split(",")]
    if len(fields) != 4:
        raise ProbeError(f"unexpected nvidia-smi output: {devices[0]}")
    if "H800" not in fields[0].upper():
        raise ProbeError(f"expected an H800 GPU, found {fields[0]}")

    # Import JAX only after the hardware-only check has succeeded.
    import jax

    jax_devices = jax.devices()
    if len(jax_devices) != 1 or jax_devices[0].platform != "gpu":
        raise ProbeError(
            "JAX must see exactly one GPU device; got "
            + ", ".join(f"{d.platform}:{d}" for d in jax_devices)
        )
    return {
        "nvidia_name": fields[0],
        "nvidia_uuid": fields[1],
        "driver_version": fields[2],
        "memory_mib": int(fields[3]),
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax_devices],
    }


def _git_metadata(repo: Path) -> dict[str, Any]:
    try:
        commit = _run_checked(["git", "rev-parse", "HEAD"], cwd=repo)
        status = _run_checked(["git", "status", "--short"], cwd=repo)
        branch = _run_checked(
            ["git", "branch", "--show-current"], cwd=repo
        )
    except ProbeError as error:
        return {"available": False, "error": str(error)}
    return {
        "available": True,
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "status_short": status.splitlines(),
    }


def _json_write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _parse_keyframes(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null", "nan", "unavailable"}:
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = [item for item in re.split(r"[,; ]+", text) if item]
    if not isinstance(value, (list, tuple)):
        raise ProbeError(f"invalid keyframe_indices: {value!r}")
    return tuple(sorted({int(item) for item in value}))


def _find_catalog(dataset_root: Path, configured: str | None) -> Path:
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise ProbeError(f"episode catalog does not exist: {path}")
        return path
    candidates = [
        dataset_root / "episode_catalog.json",
        dataset_root / "meta" / "episode_catalog.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise ProbeError(
        "canonical episode catalog is required; tried: "
        + ", ".join(str(path) for path in candidates)
    )


def _load_catalog(path: Path) -> LoadedCatalog:
    if path.suffix.lower() != ".json":
        raise ProbeError(
            "the probe requires the authoritative JSON document emitted by "
            "build_episode_catalog.py; CSV/JSONL lack document-level provenance"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProbeError(f"failed to read episode catalog {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ProbeError("authoritative episode catalog must be a JSON object")
    if payload.get("schema_version") != CATALOG_SCHEMA:
        raise ProbeError(
            f"episode catalog schema_version must be {CATALOG_SCHEMA!r}"
        )
    if payload.get("mapping_method") != CATALOG_MAPPING_METHOD:
        raise ProbeError(
            "episode catalog mapping_method must be front_rgb_sha256"
        )
    if payload.get("authoritative") is not True or payload.get("status") != "ok":
        raise ProbeError(
            "episode catalog is not authoritative/status=ok; donor identity "
            "and task labels cannot be used safely"
        )
    for field in ("ambiguities", "unmatched", "duplicates"):
        if field not in payload or not isinstance(payload[field], list):
            raise ProbeError(f"episode catalog {field} must be an explicit list")
        if payload[field]:
            raise ProbeError(
                f"episode catalog has unresolved {field}: {payload[field]!r}"
            )

    def required_int(
        container: Mapping[str, Any],
        field: str,
        *,
        minimum: int = 0,
    ) -> int:
        value = container.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ProbeError(
                f"episode catalog {field} must be an integer >= {minimum}"
            )
        return value

    scope = payload.get("scope")
    if not isinstance(scope, Mapping):
        raise ProbeError("episode catalog scope must be an object")
    raw_scope_tasks = scope.get("tasks")
    if (
        not isinstance(raw_scope_tasks, list)
        or not raw_scope_tasks
        or any(not isinstance(task, str) or not task for task in raw_scope_tasks)
        or len(raw_scope_tasks) != len(set(raw_scope_tasks))
    ):
        raise ProbeError("episode catalog scope.tasks must be unique non-empty strings")
    scope_tasks = tuple(raw_scope_tasks)
    max_raw_episodes = required_int(
        scope, "max_raw_episodes_per_file", minimum=1
    )
    expected_episode_count = required_int(
        scope, "expected_episode_count", minimum=1
    )
    if expected_episode_count != len(scope_tasks) * max_raw_episodes:
        raise ProbeError(
            "episode catalog scope expected_episode_count does not equal "
            "len(tasks) * max_raw_episodes_per_file"
        )
    declared_out_of_scope_count = required_int(
        scope, "out_of_scope_preprocessed_episode_count"
    )

    items = payload.get("episodes")
    if not isinstance(items, list):
        raise ProbeError("authoritative episode catalog episodes must be a list")
    catalog_episode_count = required_int(payload, "catalog_episode_count", minimum=1)
    raw_episode_count = required_int(payload, "raw_episode_count", minimum=1)
    preprocessed_episode_count = required_int(
        payload, "preprocessed_episode_count", minimum=1
    )
    if (
        catalog_episode_count != len(items)
        or catalog_episode_count != expected_episode_count
        or raw_episode_count != expected_episode_count
    ):
        raise ProbeError(
            "episode catalog scoped episode counts are internally inconsistent"
        )

    raw_out_of_scope = payload.get("out_of_scope_unmatched")
    if not isinstance(raw_out_of_scope, list):
        raise ProbeError(
            "episode catalog out_of_scope_unmatched must be an explicit list"
        )
    out_of_scope_ids: set[int] = set()
    for position, item in enumerate(raw_out_of_scope):
        if not isinstance(item, Mapping):
            raise ProbeError(
                "out_of_scope_unmatched entries must be objects; "
                f"position={position}"
            )
        global_id = item.get("global_epis_idx")
        if isinstance(global_id, bool) or not isinstance(global_id, int):
            raise ProbeError(
                "out_of_scope_unmatched entry has invalid global_epis_idx at "
                f"position={position}"
            )
        if global_id in out_of_scope_ids:
            raise ProbeError(
                f"duplicate out-of-scope global_epis_idx={global_id}"
            )
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason:
            raise ProbeError(
                f"out-of-scope global_epis_idx={global_id} lacks a reason"
            )
        out_of_scope_ids.add(global_id)
    if len(out_of_scope_ids) != declared_out_of_scope_count:
        raise ProbeError(
            "scope out_of_scope_preprocessed_episode_count does not match "
            "out_of_scope_unmatched"
        )
    if preprocessed_episode_count != expected_episode_count + len(out_of_scope_ids):
        raise ProbeError(
            "preprocessed_episode_count is not fully partitioned into scoped "
            "episodes and out_of_scope_unmatched"
        )

    episodes: dict[int, CatalogEpisode] = {}
    sha256_pattern = re.compile(r"[0-9a-f]{64}")
    for position, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ProbeError(
                f"catalog episode at position={position} must be an object"
            )
        global_id = item.get("global_epis_idx")
        if isinstance(global_id, bool) or not isinstance(global_id, int):
            raise ProbeError(
                f"catalog episode at position={position} has invalid global_epis_idx"
            )
        for alias in ("epis_idx", "episode_id"):
            if item.get(alias) != global_id:
                raise ProbeError(
                    f"catalog episode {global_id} has inconsistent {alias}"
                )
        if global_id in episodes:
            raise ProbeError(
                f"duplicate catalog record for global_epis_idx={global_id}"
            )
        task_name = item.get("task_name")
        difficulty = item.get("difficulty")
        split = item.get("split")
        raw_episode_id = item.get("raw_episode_id")
        if not isinstance(task_name, str) or not task_name:
            raise ProbeError(f"catalog episode {global_id} lacks task_name")
        if task_name not in scope_tasks:
            raise ProbeError(
                f"catalog episode {global_id} task {task_name!r} is outside scope.tasks"
            )
        if not isinstance(difficulty, str) or not difficulty:
            raise ProbeError(f"catalog episode {global_id} lacks difficulty")
        if not isinstance(split, str) or not split:
            raise ProbeError(f"catalog episode {global_id} lacks split")
        if raw_episode_id is None:
            raise ProbeError(f"catalog episode {global_id} lacks raw_episode_id")
        num_timesteps = required_int(item, "num_timesteps", minimum=1)
        if item.get("match_count") != 1:
            raise ProbeError(
                f"catalog episode {global_id} match_count must equal one"
            )
        required_int(item, "verified_frame_count", minimum=1)
        pkl_hash = item.get("pkl_front_rgb_sha256")
        raw_hash = item.get("raw_front_rgb_sha256")
        if (
            not isinstance(pkl_hash, str)
            or sha256_pattern.fullmatch(pkl_hash) is None
            or raw_hash != pkl_hash
        ):
            raise ProbeError(
                f"catalog episode {global_id} has invalid or mismatched "
                "front_rgb hashes"
            )
        keyframes = _parse_keyframes(item.get("keyframe_indices"))
        if keyframes is None:
            raise ProbeError(
                f"catalog episode {global_id} must explicitly provide keyframe_indices"
            )
        if any(index < 0 or index >= num_timesteps for index in keyframes):
            raise ProbeError(
                f"catalog episode {global_id} has out-of-range keyframe_indices"
            )
        episodes[global_id] = CatalogEpisode(
            epis_idx=global_id,
            raw_episode_id=str(raw_episode_id),
            task_name=task_name,
            difficulty=difficulty,
            split=split,
            num_timesteps=num_timesteps,
            keyframe_indices=keyframes,
        )

    if len(episodes) != expected_episode_count:
        raise ProbeError(
            "episode catalog mapped episode count does not match scope"
        )
    overlap = set(episodes).intersection(out_of_scope_ids)
    if overlap:
        raise ProbeError(
            "mapped and out-of-scope episode ids overlap: "
            f"{sorted(overlap)}"
        )
    return LoadedCatalog(
        episodes=episodes,
        scope_tasks=scope_tasks,
        out_of_scope_episode_ids=frozenset(out_of_scope_ids),
        expected_episode_count=expected_episode_count,
        preprocessed_episode_count=preprocessed_episode_count,
    )


def _resolve_dataset_layout(path: Path) -> tuple[Path, Path, Path]:
    root = path.resolve()
    if not root.is_dir():
        raise ProbeError(f"dataset path is not a directory: {root}")
    candidates = [root, root / "robomme", root / "dataset"]
    candidates.extend(
        child
        for child in root.iterdir()
        if child.is_dir()
    )
    matches: list[tuple[Path, Path, Path]] = []
    for candidate in candidates:
        data_dir = candidate / "data"
        feature_dir = candidate / "features"
        if data_dir.is_dir() and feature_dir.is_dir():
            if next(data_dir.glob("*.pkl"), None) is not None:
                matches.append((candidate, data_dir, feature_dir))
    unique = {str(item[0]): item for item in matches}
    if len(unique) != 1:
        raise ProbeError(
            "expected exactly one dataset layout containing data/*.pkl and "
            f"features/episode_*/token_emb_*.npy under {root}; found "
            f"{sorted(unique)}"
        )
    return next(iter(unique.values()))


def _scalar_int(sample: Mapping[str, Any], key: str) -> int:
    if key not in sample:
        raise ProbeError(f"sample is missing {key!r}")
    value = sample[key]
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _load_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        sample = pickle.load(handle)
    if not isinstance(sample, dict):
        raise ProbeError(f"{path} did not contain a dictionary")
    return sample


def _numeric_pickle_paths(data_dir: Path) -> list[tuple[int, Path]]:
    paths: list[tuple[int, Path]] = []
    for path in data_dir.glob("*.pkl"):
        try:
            index = int(path.stem)
        except ValueError:
            continue
        paths.append((index, path))
    return sorted(paths)


def _scan_samples(
    data_dir: Path,
    catalog: LoadedCatalog,
    *,
    requested_tasks: set[str],
    scan_limit: int,
    min_timestep: int,
) -> tuple[list[SampleRef], dict[str, Any]]:
    refs: list[SampleRef] = []
    pickle_paths = _numeric_pickle_paths(data_dir)
    if not pickle_paths:
        raise ProbeError(f"no numeric pickle samples found in {data_dir}")
    out_of_scope_samples_skipped = 0
    out_of_scope_episode_ids_seen: set[int] = set()
    considered = pickle_paths[:scan_limit]
    for sample_index, path in considered:
        sample = _load_pickle(path)
        epis_idx = _scalar_int(sample, "epis_idx")
        episode = catalog.episodes.get(epis_idx)
        if episode is None:
            if epis_idx in catalog.out_of_scope_episode_ids:
                out_of_scope_samples_skipped += 1
                out_of_scope_episode_ids_seen.add(epis_idx)
                continue
            raise ProbeError(
                "sample references an episode that is neither mapped inside "
                "catalog.scope nor declared in out_of_scope_unmatched: "
                f"global_epis_idx={epis_idx}, sample={sample_index}"
            )
        step_idx = _scalar_int(sample, "step_idx")
        if step_idx < min_timestep:
            continue
        if episode.task_name not in requested_tasks:
            continue
        refs.append(
            SampleRef(
                sample_index=sample_index,
                epis_idx=epis_idx,
                step_idx=step_idx,
                task_name=episode.task_name,
                difficulty=episode.difficulty,
                split=episode.split,
                num_timesteps=episode.num_timesteps,
                keyframe_indices=episode.keyframe_indices,
            )
        )
    missing_tasks = sorted(
        requested_tasks - {ref.task_name for ref in refs if ref.task_name}
    )
    if missing_tasks:
        raise ProbeError(
            f"scan_limit={scan_limit} found no eligible samples for tasks "
            f"{missing_tasks}"
        )
    return refs, {
        "pickle_samples_considered": len(considered),
        "out_of_scope_samples_skipped": out_of_scope_samples_skipped,
        "out_of_scope_episode_ids_seen": sorted(out_of_scope_episode_ids_seen),
    }


def _select_targets(
    candidates: Sequence[SampleRef],
    requested_tasks: Sequence[str],
    max_samples: int,
) -> list[SampleRef]:
    by_task_episode: dict[str, dict[int, list[SampleRef]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for ref in candidates:
        if ref.task_name is not None:
            by_task_episode[ref.task_name][ref.epis_idx].append(ref)
    queues: dict[str, list[SampleRef]] = {}
    for task in requested_tasks:
        episodes = by_task_episode[task]
        ordered: list[SampleRef] = []
        episode_lists = []
        for _, values in sorted(episodes.items()):
            ordered_values = sorted(
                values, key=lambda item: (item.step_idx, item.sample_index)
            )
            midpoint = (
                ordered_values[0].step_idx + ordered_values[-1].step_idx
            ) / 2.0
            episode_lists.append(
                sorted(
                    ordered_values,
                    key=lambda item: (
                        abs(item.step_idx - midpoint),
                        item.step_idx,
                        item.sample_index,
                    ),
                )
            )
        depth = 0
        while any(depth < len(values) for values in episode_lists):
            for values in episode_lists:
                if depth < len(values):
                    ordered.append(values[depth])
            depth += 1
        queues[task] = ordered

    selected: list[SampleRef] = []
    cursor = {task: 0 for task in requested_tasks}
    while len(selected) < max_samples:
        changed = False
        for task in requested_tasks:
            index = cursor[task]
            if index < len(queues[task]) and len(selected) < max_samples:
                selected.append(queues[task][index])
                cursor[task] += 1
                changed = True
        if not changed:
            break
    if not selected:
        raise ProbeError("sample selection produced no targets")
    return selected


def _donor_for(
    target: SampleRef,
    candidates: Sequence[SampleRef],
) -> SampleRef:
    if target.task_name is None:
        raise ProbeError(
            f"sample {target.sample_index} lacks task required for donor matching"
        )
    target_count = min(target.step_idx, 32)
    eligible = [
        item
        for item in candidates
        if item.epis_idx != target.epis_idx
        and item.task_name == target.task_name
        and item.step_idx >= target_count
    ]
    if not eligible:
        raise ProbeError(
            "no distinct donor with the same canonical task and enough legal history "
            f"for sample={target.sample_index}, epis_idx={target.epis_idx}, "
            f"task={target.task_name}, difficulty={target.difficulty}"
        )
    same_difficulty = [
        item
        for item in eligible
        if target.difficulty is not None
        and item.difficulty == target.difficulty
    ]
    donor_pool = same_difficulty or eligible

    def score(item: SampleRef) -> tuple[float, int, int]:
        if target.progress is not None and item.progress is not None:
            progress_distance = abs(item.progress - target.progress)
        else:
            progress_distance = float(abs(item.step_idx - target.step_idx))
        return progress_distance, abs(item.step_idx - target.step_idx), item.sample_index

    return min(donor_pool, key=score)


def _assert_fixed_history_interface(
    history: Any,
    correct_history: Any,
    layout: Any,
) -> None:
    """Fail closed unless one row uses the released 32x16 memory interface."""

    if int(layout.total_tokens) != 512:
        raise ProbeError(
            f"probe layout must contain exactly 512 tokens, got {layout.total_tokens}"
        )
    expected_shapes = {
        "static_image_emb": (512, int(layout.image_dim)),
        "static_pos_emb": (512, int(layout.position_dim)),
        "static_state_emb": (512, int(layout.state_dim)),
        "static_mask": (512,),
    }
    for label, result in (
        ("correct_uniform", correct_history),
        (str(history.condition), history),
    ):
        if int(result.memory_token_count) != 512:
            raise ProbeError(
                f"{label} must expose exactly 512 valid memory tokens, "
                f"got {result.memory_token_count}"
            )
        if int(result.valid_frame_count) != 32:
            raise ProbeError(
                f"{label} must expose exactly 32 valid frame blocks, "
                f"got {result.valid_frame_count}"
            )
        for field, expected in expected_shapes.items():
            actual = tuple(getattr(result, field).shape)
            if actual != expected:
                raise ProbeError(
                    f"{label} {field} has shape {actual}, expected {expected}"
                )
            correct_shape = tuple(getattr(correct_history, field).shape)
            if actual != correct_shape:
                raise ProbeError(
                    f"{label} {field} shape {actual} does not match correct "
                    f"history shape {correct_shape}"
                )


def _assert_transformed_history_shapes(
    transformed: Mapping[str, Any],
    layout: Any,
    condition: str,
) -> None:
    expected_shapes = {
        "static_image_emb": (512, int(layout.image_dim)),
        "static_pos_emb": (512, int(layout.position_dim)),
        "static_state_emb": (512, int(layout.state_dim)),
        "static_mask": (512,),
    }
    for field, expected in expected_shapes.items():
        if field not in transformed:
            raise ProbeError(f"{condition} transformed input is missing {field}")
        actual = tuple(transformed[field].shape)
        if actual != expected:
            raise ProbeError(
                f"{condition} transformed {field} has shape {actual}, "
                f"expected {expected}"
            )


def _resolve_checkpoint(path: Path) -> tuple[Path, str]:
    root = path.resolve()
    candidates: list[Path] = []
    if (root / "params").is_dir():
        candidates.append(root)
    if (root / "79999" / "params").is_dir():
        candidates.append(root / "79999")
    if root.is_dir():
        candidates.extend(
            child
            for child in root.iterdir()
            if child.is_dir()
            and child.name.isdigit()
            and (child / "params").is_dir()
        )
    unique = {str(candidate.resolve()): candidate.resolve() for candidate in candidates}
    if len(unique) != 1:
        raise ProbeError(
            f"expected exactly one extracted checkpoint directory with params under {root}; "
            f"found {sorted(unique)}"
        )
    checkpoint_dir = next(iter(unique.values()))
    history_candidates = [
        checkpoint_dir.parent / "history_config.txt",
        root / "history_config.txt",
        checkpoint_dir / "history_config.txt",
    ]
    history_path = next(
        (candidate for candidate in history_candidates if candidate.is_file()),
        None,
    )
    if history_path is None:
        raise ProbeError("checkpoint is missing history_config.txt")
    history_config = history_path.read_text(encoding="utf-8").strip()
    if history_config != "perceptual-framesamp-modul.yaml":
        raise ProbeError(
            "expected perceptual-framesamp-modul.yaml, got "
            f"{history_config!r}"
        )
    if not (checkpoint_dir / "assets" / "robomme" / "norm_stats.json").is_file():
        raise ProbeError(
            f"checkpoint assets are incomplete: {checkpoint_dir / 'assets/robomme/norm_stats.json'}"
        )
    return checkpoint_dir, history_config


def _checkpoint_identity(root: Path, checkpoint_dir: Path) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "requested_path": str(root.resolve()),
        "resolved_step_dir": str(checkpoint_dir),
        "step": checkpoint_dir.name,
        "history_config": "perceptual-framesamp-modul.yaml",
    }
    git_root = root.resolve()
    while git_root != git_root.parent and not (git_root / ".git").exists():
        git_root = git_root.parent
    if (git_root / ".git").exists():
        identity["repository"] = _git_metadata(git_root)
    metadata_files = sorted(
        path
        for path in (checkpoint_dir / "params").rglob("*")
        if path.is_file() and path.stat().st_size < 10_000_000
    )
    digest = hashlib.sha256()
    for path in metadata_files:
        digest.update(str(path.relative_to(checkpoint_dir)).encode())
        digest.update(path.read_bytes())
    identity["small_metadata_sha256"] = digest.hexdigest()
    identity["small_metadata_file_count"] = len(metadata_files)
    return identity


def _load_runtime(checkpoint_dir: Path, history_config: str) -> tuple[Any, Any, Any]:
    import dataclasses

    import jax.numpy as jnp

    from openpi import transforms
    from openpi.models import model as openpi_model
    from openpi.training import checkpoints
    from mme_vla_suite.training import config as training_config

    base = training_config.get_config("mme_vla_suite")
    model_config = dataclasses.replace(
        base.model,
        history_config=history_config,
        use_history=True,
    )
    model = model_config.load(
        openpi_model.restore_params(
            checkpoint_dir / "params", dtype=jnp.bfloat16
        )
    )
    data_config = base.data.create(base.assets_dirs, model_config)
    norm_stats = checkpoints.load_norm_stats(
        checkpoint_dir / "assets", "robomme"
    )
    data_config = dataclasses.replace(data_config, norm_stats=norm_stats)
    official_input_transform = transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ]
    )
    return model, data_config, official_input_transform


def _normalize_memory_state(values: Any, data_config: Any) -> Any:
    import numpy as np

    stats = data_config.norm_stats["state"]
    values = np.asarray(values, dtype=np.float32)
    if data_config.use_quantile_norm:
        return (
            (values - stats.q01)
            / (stats.q99 - stats.q01 + 1e-6)
            * 2.0
            - 1.0
        ).astype(np.float32)
    return ((values - stats.mean) / (stats.std + 1e-6)).astype(np.float32)


def _feature_loader(feature_dir: Path):
    import numpy as np

    def load(episode_id: Any, frame_index: int) -> Mapping[str, Any]:
        path = (
            feature_dir
            / f"episode_{int(episode_id)}"
            / f"token_emb_{int(frame_index)}.npy"
        )
        if not path.is_file():
            raise ProbeError(f"missing history feature: {path}")
        value = np.load(path, allow_pickle=True)
        if hasattr(value, "item"):
            value = value.item()
        if not isinstance(value, Mapping):
            raise ProbeError(f"history feature is not a mapping: {path}")
        return value

    return load


def _prepare_official_current(
    raw: Mapping[str, Any],
    correct_history: Any,
    data_config: Any,
    transform: Any,
) -> dict[str, Any]:
    sample = dict(raw)
    sample["actions"] = sample["actions"][:20]
    sample["static_image_emb"] = correct_history.static_image_emb
    sample["static_pos_emb"] = correct_history.static_pos_emb
    sample["static_state_emb"] = _normalize_memory_state(
        correct_history.static_state_emb, data_config
    )
    sample["static_mask"] = correct_history.static_mask
    for key in (
        "recur_image_emb",
        "recur_pos_emb",
        "recur_state_emb",
        "recur_mask",
        "simple_subgoal",
        "grounded_subgoal",
    ):
        sample.setdefault(key, None)
    transformed = transform(sample)
    if "actions" not in transformed:
        raise ProbeError("official input transforms dropped actions")
    return transformed


def _with_history(
    base: Mapping[str, Any],
    history: Any,
    data_config: Any,
) -> dict[str, Any]:
    result = dict(base)
    result["static_image_emb"] = history.static_image_emb
    result["static_pos_emb"] = history.static_pos_emb
    state = _normalize_memory_state(history.static_state_emb, data_config)
    if history.condition == "zero_memory":
        import numpy as np

        state = np.zeros_like(state)
    result["static_state_emb"] = state
    result["static_mask"] = history.static_mask
    return result


def _to_model_batch(transformed: Mapping[str, Any]) -> tuple[Any, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from mme_vla_suite.models.integration.history_observation import (
        HistAugObservation,
    )

    def add_batch(value: Any) -> Any:
        if value is None:
            return None
        return jnp.asarray(np.expand_dims(np.asarray(value), axis=0))

    batch = jax.tree.map(
        add_batch,
        dict(transformed),
        is_leaf=lambda value: value is None,
    )
    actions = batch["actions"]
    observation = HistAugObservation.from_dict(batch)
    return observation, actions


def _current_digest(transformed: Mapping[str, Any]) -> str:
    import numpy as np

    digest = hashlib.sha256()
    history_keys = {
        "static_image_emb",
        "static_pos_emb",
        "static_state_emb",
        "static_mask",
    }

    def visit(prefix: str, value: Any) -> None:
        if value is None:
            digest.update(f"{prefix}=None".encode())
        elif isinstance(value, Mapping):
            for key in sorted(value):
                visit(f"{prefix}/{key}", value[key])
        else:
            array = np.asarray(value)
            digest.update(prefix.encode())
            digest.update(str(array.shape).encode())
            digest.update(str(array.dtype).encode())
            digest.update(array.tobytes())

    for key in sorted(transformed):
        if key not in history_keys:
            visit(key, transformed[key])
    return digest.hexdigest()


def _array_sha256(value: Any) -> str:
    import numpy as np

    array = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _prediction_metrics(prediction: Any, correct: Any) -> dict[str, float]:
    import numpy as np

    pred = np.asarray(prediction, dtype=np.float64)
    base = np.asarray(correct, dtype=np.float64)
    delta = pred - base
    l2 = float(np.linalg.norm(delta.reshape(-1)))
    rmse = float(np.sqrt(np.mean(np.square(delta))))
    pred_norm = float(np.linalg.norm(pred.reshape(-1)))
    base_norm = float(np.linalg.norm(base.reshape(-1)))
    if pred_norm == 0.0 and base_norm == 0.0:
        cosine_distance = 0.0
    elif pred_norm == 0.0 or base_norm == 0.0:
        cosine_distance = 1.0
    else:
        similarity = float(
            np.dot(pred.reshape(-1), base.reshape(-1))
            / (pred_norm * base_norm)
        )
        cosine_distance = 1.0 - min(max(similarity, -1.0), 1.0)
    return {
        "prediction_l2_delta_vs_correct": l2,
        "prediction_rmse_delta_vs_correct": rmse,
        "prediction_cosine_distance_vs_correct": cosine_distance,
    }


def _annotation(ref: SampleRef, radius: int) -> dict[str, Any]:
    progress = ref.progress
    if ref.keyframe_indices is None:
        distance: int | None = None
        near: bool | None = None
    elif not ref.keyframe_indices:
        distance = None
        near = None
    else:
        distance = min(abs(ref.step_idx - index) for index in ref.keyframe_indices)
        near = distance <= radius
    return {
        "progress": progress,
        "near_keyframe": near,
        "keyframe_distance": distance,
    }


CSV_FIELDS = (
    "sample_index",
    "epis_idx",
    "step_idx",
    "task",
    "task_name",
    "episode_id",
    "raw_episode_id",
    "timestep",
    "difficulty",
    "split",
    "progress",
    "progress_ratio",
    "near_keyframe",
    "near_subgoal_boundary",
    "keyframe_distance",
    "condition",
    "seed",
    "random_seed",
    "donor_epis_idx",
    "donor_step_idx",
    "donor_progress_distance",
    "donor_difficulty",
    "donor_difficulty_match",
    "memory_semantics",
    "selection_policy",
    "memory_indices",
    "source_episode_ids",
    "memory_token_count",
    "zero_memory_mode",
    "flow_loss",
    "flow_matching_loss",
    "correct_flow_loss",
    "flow_loss_delta_vs_correct",
    "loss_delta_vs_correct",
    "prediction_l2_delta_vs_correct",
    "prediction_rmse_delta_vs_correct",
    "prediction_delta_vs_correct",
    "prediction_cosine_distance_vs_correct",
    "checkpoint_revision",
    "tau",
    "noise_sha256",
    "prediction_sha256",
    "current_input_sha256",
    "official_parity_max_abs_error",
)

REQUIRED_CSV_FIELDS = frozenset(
    {
        "task_name",
        "episode_id",
        "timestep",
        "progress_ratio",
        "condition",
        "memory_indices",
        "memory_token_count",
        "flow_matching_loss",
        "loss_delta_vs_correct",
        "prediction_delta_vs_correct",
        "near_keyframe",
        "near_subgoal_boundary",
        "random_seed",
        "checkpoint_revision",
    }
)


def _csv_value(value: Any) -> Any:
    if value is None:
        return "unavailable"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return value


def _run_probe(
    config: Mapping[str, Any],
    run_dir: Path,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    import jax
    import numpy as np

    from openpi.shared import nnx_utils
    from research.history_probe.history_transforms import (
        MemoryLayout,
        build_history_condition,
    )
    from research.history_probe.model_adapter import (
        assert_supported_model,
        make_jitted_probe_forward,
    )

    dataset_root, data_dir, feature_dir = _resolve_dataset_layout(
        Path(config["dataset_path"])
    )
    catalog_path = _find_catalog(dataset_root, config["episode_catalog"])
    catalog = _load_catalog(catalog_path)
    candidates, scan_audit = _scan_samples(
        data_dir,
        catalog,
        requested_tasks=set(config["tasks"]),
        scan_limit=int(config["scan_limit"]),
        min_timestep=int(config["min_timestep"]),
    )
    targets = _select_targets(
        candidates, config["tasks"], int(config["max_samples"])
    )
    smoke_targets = _smoke_target_plan(
        targets, int(config["smoke_correct_samples"])
    )
    smoke_seed = int(config["seeds"][0])
    if DONOR_CONDITIONS.intersection(config["conditions"]):
        for ref in targets:
            if ref.task_name is None:
                raise ProbeError(
                    "donor conditions require canonical task_name "
                    f"for global epis_idx={ref.epis_idx}"
                )

    checkpoint_dir, history_config = _resolve_checkpoint(
        Path(config["checkpoint_path"])
    )
    manifest["dataset"] = {
        "root": str(dataset_root),
        "data_dir": str(data_dir),
        "feature_dir": str(feature_dir),
        "catalog": str(catalog_path),
        "catalog_episode_count": len(catalog.episodes),
        "catalog_scope_tasks": list(catalog.scope_tasks),
        "catalog_expected_episode_count": catalog.expected_episode_count,
        "catalog_out_of_scope_episode_count": len(
            catalog.out_of_scope_episode_ids
        ),
        **scan_audit,
        "eligible_scanned_samples": len(candidates),
        "selected_distinct_samples": len(targets),
        "selected_sample_indices": [item.sample_index for item in targets],
    }
    manifest["checkpoint"] = _checkpoint_identity(
        Path(config["checkpoint_path"]), checkpoint_dir
    )
    checkpoint_revision = manifest["checkpoint"].get("repository", {}).get("commit")
    if not isinstance(checkpoint_revision, str) or not re.fullmatch(
        r"[0-9a-f]{40}", checkpoint_revision
    ):
        raise ProbeError("checkpoint Git revision could not be verified")
    _json_write(run_dir / "run_manifest.json", manifest)

    model, data_config, official_transform = _load_runtime(
        checkpoint_dir, history_config
    )
    assert_supported_model(model)
    normal_forward = make_jitted_probe_forward(model)
    zero_forward = make_jitted_probe_forward(
        model, force_post_encoder_zero=True
    )
    official_loss_forward = nnx_utils.module_jit(
        model.compute_loss, static_argnames=("train",)
    )
    loader = _feature_loader(feature_dir)
    layout = MemoryLayout()
    rows: list[dict[str, Any]] = []
    csv_path = run_dir / "per_sample.csv"
    manifest["phases"] = _new_probe_phase_manifest(
        smoke_targets, smoke_seed, config["conditions"]
    )
    _json_write(run_dir / "run_manifest.json", manifest)
    print(
        "[phase A] starting correct_uniform-only smoke: "
        f"distinct_targets={len(smoke_targets)} seed={smoke_seed}"
    )

    prepared_smoke_cache: dict[int, PreparedProbeTarget] = {}

    def prepare_target(target: SampleRef) -> PreparedProbeTarget:
        raw_path = data_dir / f"{target.sample_index}.pkl"
        raw = _load_pickle(raw_path)
        if _scalar_int(raw, "epis_idx") != target.epis_idx:
            raise ProbeError(f"sample changed while running: {raw_path}")
        if _scalar_int(raw, "step_idx") != target.step_idx:
            raise ProbeError(f"sample timestep changed while running: {raw_path}")
        transform_seed_base = (
            target.sample_index * 1_000_003 + target.epis_idx * 97
        )
        correct_history = build_history_condition(
            "correct_uniform",
            target_episode_id=target.epis_idx,
            timestep=target.step_idx,
            feature_source=loader,
            layout=layout,
            seed=transform_seed_base,
        )
        _assert_fixed_history_interface(
            correct_history, correct_history, layout
        )
        official_current = _prepare_official_current(
            raw, correct_history, data_config, official_transform
        )
        _assert_transformed_history_shapes(
            official_current, layout, "correct_uniform"
        )
        current_digest = _current_digest(official_current)
        correct_transformed = _with_history(
            official_current, correct_history, data_config
        )
        _assert_transformed_history_shapes(
            correct_transformed, layout, "correct_uniform"
        )
        if _current_digest(correct_transformed) != current_digest:
            raise ProbeError(
                "correct-only smoke changed current observation/language/action"
            )
        correct_observation, actions = _to_model_batch(correct_transformed)
        return PreparedProbeTarget(
            target=target,
            transform_seed_base=transform_seed_base,
            correct_history=correct_history,
            official_current=official_current,
            current_digest=current_digest,
            annotation=_annotation(
                target, int(config["near_keyframe_radius"])
            ),
            correct_observation=correct_observation,
            actions=actions,
        )

    def evaluate_correct(
        prepared: PreparedProbeTarget,
        seed: int,
        *,
        require_official_parity: bool,
    ) -> CorrectEvaluation:
        root_rng = jax.random.fold_in(
            jax.random.PRNGKey(seed), prepared.target.sample_index
        )
        result = normal_forward(
            root_rng, prepared.correct_observation, prepared.actions
        )
        loss = float(np.asarray(result.loss).mean())
        parity_error: float | None = None
        if require_official_parity:
            official = official_loss_forward(
                root_rng,
                prepared.correct_observation,
                prepared.actions,
                train=False,
            )
            official_loss = official[0] if isinstance(official, tuple) else official
            adapter_loss = np.asarray(result.loss)
            official_array = np.asarray(official_loss)
            parity_error = float(np.max(np.abs(adapter_loss - official_array)))
            if not np.allclose(
                adapter_loss,
                official_array,
                atol=float(config["parity_atol"]),
                rtol=float(config["parity_rtol"]),
            ):
                raise ProbeError(
                    "probe adapter disagrees with official compute_loss during "
                    "correct-only smoke: "
                    f"sample={prepared.target.sample_index}, seed={seed}, "
                    f"max_abs={parity_error}"
                )
        return CorrectEvaluation(
            root_rng=root_rng,
            result=result,
            loss=loss,
            parity_error=parity_error,
        )

    phase_a = manifest["phases"]["correct_only_smoke"]

    def run_smoke_target(target: SampleRef) -> CorrectEvaluation:
        prepared = prepare_target(target)
        prepared_smoke_cache[target.sample_index] = prepared
        evaluation = evaluate_correct(
            prepared, smoke_seed, require_official_parity=True
        )
        record = {
            "sample_index": target.sample_index,
            "epis_idx": target.epis_idx,
            "task_name": target.task_name,
            "timestep": target.step_idx,
            "seed": smoke_seed,
            "condition": "correct_uniform",
            "memory_token_count": prepared.correct_history.memory_token_count,
            "history_shapes": {
                "static_image_emb": list(
                    prepared.correct_history.static_image_emb.shape
                ),
                "static_pos_emb": list(
                    prepared.correct_history.static_pos_emb.shape
                ),
                "static_state_emb": list(
                    prepared.correct_history.static_state_emb.shape
                ),
                "static_mask": list(prepared.correct_history.static_mask.shape),
            },
            "current_input_sha256": prepared.current_digest,
            "flow_matching_loss": evaluation.loss,
            "official_parity_max_abs_error": evaluation.parity_error,
            "noise_sha256": _array_sha256(evaluation.result.noise),
            "tau": float(np.asarray(evaluation.result.tau).reshape(-1)[0]),
        }
        phase_a["records"].append(record)
        phase_a["completed_distinct_targets"] = len(phase_a["records"])
        _json_write(run_dir / "run_manifest.json", manifest)
        print(
            "[phase A] correct_uniform smoke passed: "
            f"sample={target.sample_index} task={target.task_name} "
            f"seed={smoke_seed} loss={evaluation.loss:.8g} "
            f"parity_max_abs={evaluation.parity_error:.8g}"
        )
        return evaluation

    try:
        phase_a_cache = _execute_correct_only_phase(
            smoke_targets, run_smoke_target
        )
    except Exception as error:
        phase_a["status"] = "failed"
        phase_a["completed"] = False
        phase_a["failed_at_utc"] = _utc_now()
        phase_a["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        _json_write(run_dir / "run_manifest.json", manifest)
        print(f"[phase A] correct-only smoke failed: {error}")
        raise

    phase_a["status"] = "completed"
    phase_a["completed"] = True
    phase_a["completed_at_utc"] = _utc_now()
    phase_a["completed_distinct_targets"] = len(phase_a_cache)
    phase_b = manifest["phases"]["all_conditions_probe"]
    phase_b["status"] = "running"
    phase_b["started_after_correct_only_smoke"] = True
    phase_b["started_at_utc"] = _utc_now()
    _json_write(run_dir / "run_manifest.json", manifest)
    print(
        "[phase A] completed all correct-only smoke targets; "
        "[phase B] starting seven-condition probe"
    )

    smoke_sample_indices = set(phase_a_cache)
    try:
        with csv_path.open("x", newline="", encoding="utf-8") as csv_handle:
            writer = csv.DictWriter(csv_handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for target_number, target in enumerate(targets, start=1):
                prepared = prepared_smoke_cache.get(target.sample_index)
                if prepared is None:
                    prepared = prepare_target(target)
                donor = (
                    _donor_for(target, candidates)
                    if DONOR_CONDITIONS.intersection(config["conditions"])
                    else None
                )

                for seed in config["seeds"]:
                    seed = int(seed)
                    if (
                        target.sample_index in smoke_sample_indices
                        and seed == smoke_seed
                    ):
                        correct_evaluation = phase_a_cache.get(
                            target.sample_index
                        )
                        if correct_evaluation is None:
                            raise ProbeError(
                                "missing cached Phase A correct evaluation for "
                                f"sample={target.sample_index}"
                            )
                    else:
                        correct_evaluation = evaluate_correct(
                            prepared,
                            seed,
                            require_official_parity=False,
                        )
                    root_rng = correct_evaluation.root_rng
                    correct_result = correct_evaluation.result
                    correct_loss = correct_evaluation.loss
                    parity_error = correct_evaluation.parity_error
                    actions = prepared.actions

                    for condition in config["conditions"]:
                        condition_seed = (
                            prepared.transform_seed_base
                            + seed * 65_537
                            + ALL_CONDITIONS.index(condition)
                        )
                        history = (
                            prepared.correct_history
                            if condition == "correct_uniform"
                            else build_history_condition(
                                condition,
                                target_episode_id=target.epis_idx,
                                timestep=target.step_idx,
                                feature_source=loader,
                                layout=layout,
                                seed=condition_seed,
                                donor_episode_id=(
                                    None if donor is None else donor.epis_idx
                                ),
                                donor_timestep=(
                                    None if donor is None else donor.step_idx
                                ),
                                distractor_frames=int(
                                    config["distractor_frames"]
                                ),
                            )
                        )
                        _assert_fixed_history_interface(
                            history, prepared.correct_history, layout
                        )
                        transformed = _with_history(
                            prepared.official_current, history, data_config
                        )
                        _assert_transformed_history_shapes(
                            transformed, layout, condition
                        )
                        if (
                            _current_digest(transformed)
                            != prepared.current_digest
                        ):
                            raise ProbeError(
                                "current observation/language/action changed "
                                "across conditions"
                            )
                        observation, condition_actions = _to_model_batch(
                            transformed
                        )
                        if not np.array_equal(
                            np.asarray(actions), np.asarray(condition_actions)
                        ):
                            raise ProbeError("actions changed across conditions")
                        if condition == "correct_uniform":
                            result = correct_result
                        elif condition == "zero_memory":
                            result = zero_forward(
                                root_rng, observation, condition_actions
                            )
                        else:
                            result = normal_forward(
                                root_rng, observation, condition_actions
                            )
                        if not np.array_equal(
                            np.asarray(result.noise),
                            np.asarray(correct_result.noise),
                        ):
                            raise ProbeError(
                                "noise was not shared across conditions"
                            )
                        if not np.array_equal(
                            np.asarray(result.tau),
                            np.asarray(correct_result.tau),
                        ):
                            raise ProbeError(
                                "tau was not shared across conditions"
                            )

                        loss = float(np.asarray(result.loss).mean())
                        pred_metrics = _prediction_metrics(
                            result.prediction, correct_result.prediction
                        )
                        if (
                            donor is not None
                            and target.progress is not None
                            and donor.progress is not None
                        ):
                            donor_progress_distance: float | None = abs(
                                target.progress - donor.progress
                            )
                        else:
                            donor_progress_distance = None
                        if (
                            donor is not None
                            and target.difficulty is not None
                            and donor.difficulty is not None
                        ):
                            donor_difficulty_match: bool | None = (
                                donor.difficulty == target.difficulty
                            )
                        else:
                            donor_difficulty_match = None
                        metadata = history.as_metadata()
                        row: dict[str, Any] = {
                            "sample_index": target.sample_index,
                            "epis_idx": target.epis_idx,
                            "step_idx": target.step_idx,
                            "task": target.task_name,
                            "task_name": target.task_name,
                            "episode_id": target.epis_idx,
                            "raw_episode_id": catalog.episodes[
                                target.epis_idx
                            ].raw_episode_id,
                            "timestep": target.step_idx,
                            "difficulty": target.difficulty,
                            "split": target.split,
                            **prepared.annotation,
                            "progress_ratio": prepared.annotation["progress"],
                            "near_subgoal_boundary": prepared.annotation[
                                "near_keyframe"
                            ],
                            "condition": condition,
                            "seed": seed,
                            "random_seed": seed,
                            "donor_epis_idx": (
                                donor.epis_idx
                                if donor is not None
                                and condition in DONOR_CONDITIONS
                                else None
                            ),
                            "donor_step_idx": (
                                donor.step_idx
                                if donor is not None
                                and condition in DONOR_CONDITIONS
                                else None
                            ),
                            "donor_progress_distance": (
                                donor_progress_distance
                                if condition in DONOR_CONDITIONS
                                else None
                            ),
                            "donor_difficulty": (
                                donor.difficulty
                                if donor is not None
                                and condition in DONOR_CONDITIONS
                                else None
                            ),
                            "donor_difficulty_match": (
                                donor_difficulty_match
                                if condition in DONOR_CONDITIONS
                                else None
                            ),
                            "memory_semantics": metadata["memory_semantics"],
                            "selection_policy": metadata["selection_policy"],
                            "memory_indices": metadata["memory_indices"],
                            "source_episode_ids": metadata[
                                "source_episode_ids"
                            ],
                            "memory_token_count": metadata[
                                "memory_token_count"
                            ],
                            "zero_memory_mode": result.zero_memory_mode,
                            "flow_loss": loss,
                            "flow_matching_loss": loss,
                            "correct_flow_loss": correct_loss,
                            "flow_loss_delta_vs_correct": loss - correct_loss,
                            "loss_delta_vs_correct": loss - correct_loss,
                            **pred_metrics,
                            "prediction_delta_vs_correct": pred_metrics[
                                "prediction_rmse_delta_vs_correct"
                            ],
                            "checkpoint_revision": checkpoint_revision,
                            "tau": float(
                                np.asarray(result.tau).reshape(-1)[0]
                            ),
                            "noise_sha256": _array_sha256(result.noise),
                            "prediction_sha256": _array_sha256(
                                result.prediction
                            ),
                            "current_input_sha256": prepared.current_digest,
                            "official_parity_max_abs_error": parity_error,
                        }
                        writer.writerow(
                            {
                                key: _csv_value(row.get(key))
                                for key in CSV_FIELDS
                            }
                        )
                        csv_handle.flush()
                        rows.append(row)
                print(
                    f"[phase B][{target_number}/{len(targets)}] "
                    f"sample={target.sample_index} epis={target.epis_idx} "
                    f"task={target.task_name} step={target.step_idx}"
                )
        if not rows:
            raise ProbeError("seven-condition probe produced no rows")
    except Exception as error:
        phase_b["status"] = "failed"
        phase_b["failed_at_utc"] = _utc_now()
        phase_b["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        phase_b["row_count_before_failure"] = len(rows)
        _json_write(run_dir / "run_manifest.json", manifest)
        print(f"[phase B] seven-condition probe failed: {error}")
        raise

    phase_b["status"] = "completed"
    phase_b["completed_at_utc"] = _utc_now()
    phase_b["row_count"] = len(rows)
    _json_write(run_dir / "run_manifest.json", manifest)
    print(f"[phase B] completed seven-condition probe: rows={len(rows)}")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        raw_config = _load_yaml(args.config.resolve())
        config = _resolved_config(args, raw_config)
        output_root = Path(config["output_root"])
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = output_root / config["run_name"]
        run_dir.mkdir(parents=False, exist_ok=False)
    except Exception as error:
        print(f"preflight error: {error}", file=sys.stderr)
        return 2

    stdout_path = run_dir / "stdout.log"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "starting",
        "training_performed": False,
        "started_at_utc": _utc_now(),
        "argv": sys.argv if argv is None else [sys.argv[0], *argv],
        "config": config,
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version,
        },
        "repository": _git_metadata(Path(__file__).resolve().parents[2]),
    }
    _dump_yaml(run_dir / "config_resolved.yaml", config)
    _json_write(run_dir / "run_manifest.json", manifest)

    with stdout_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        tee_out = Tee(sys.stdout, log_handle)
        tee_err = Tee(sys.stderr, log_handle)
        with contextlib.redirect_stdout(tee_out), contextlib.redirect_stderr(tee_err):
            try:
                print(f"run started at {manifest['started_at_utc']}")
                manifest["gpu"] = _gpu_preflight()
                manifest["status"] = "running"
                _json_write(run_dir / "run_manifest.json", manifest)
                rows = _run_probe(config, run_dir, manifest)
                if len({row["sample_index"] for row in rows}) > MAX_DISTINCT_SAMPLES:
                    raise ProbeError("distinct sample cap was violated")
                from research.history_probe.metrics import summarize_rows

                summary = summarize_rows(
                    rows,
                    run_metadata=_summary_run_metadata(config, manifest),
                )
                _json_write(run_dir / "summary.json", summary)
                manifest["status"] = "complete"
                manifest["completed_at_utc"] = _utc_now()
                manifest["row_count"] = len(rows)
                manifest["distinct_sample_count"] = len(
                    {row["sample_index"] for row in rows}
                )
                manifest["outputs"] = {
                    "per_sample_csv": str(run_dir / "per_sample.csv"),
                    "summary_json": str(run_dir / "summary.json"),
                    "config_resolved_yaml": str(
                        run_dir / "config_resolved.yaml"
                    ),
                    "run_manifest_json": str(run_dir / "run_manifest.json"),
                    "stdout_log": str(stdout_path),
                }
                _json_write(run_dir / "run_manifest.json", manifest)
                print(
                    f"probe complete: rows={len(rows)} "
                    f"distinct_samples={manifest['distinct_sample_count']}"
                )
                return 0
            except Exception as error:
                manifest["status"] = "failed"
                manifest["failed_at_utc"] = _utc_now()
                manifest["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
                _json_write(run_dir / "run_manifest.json", manifest)
                traceback.print_exc()
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
