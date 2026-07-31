#!/usr/bin/env python3
"""Inspect RoboMME preprocessed samples without importing JAX or model code.

The official pickle schema does not contain a canonical task name, dataset
split, difficulty, raw episode id, or keyframe annotation.  In particular,
VideoUnmask and VideoUnmaskSwap cannot be distinguished from their prompt or
subgoal text.  This inspector therefore refuses to select requested tasks
unless an authoritative episode catalog is supplied.

Abbreviated catalog shape (production JSON must come unmodified from
``build_episode_catalog.py``)::

    {
      "schema_version": "robomme_episode_catalog_v1",
      "authoritative": true,
      "status": "ok",
      "mapping_method": "front_rgb_sha256",
      "scope": {
        "tasks": ["PickXtimes"],
        "max_raw_episodes_per_file": 1,
        "expected_episode_count": 1,
        "out_of_scope_preprocessed_episode_count": 1
      },
      "ambiguities": [],
      "unmatched": [],
      "out_of_scope_unmatched": [
        {"global_epis_idx": 20, "reason": "outside scoped raw subset"}
      ],
      "duplicates": [],
      "episodes": [
        {
          "global_epis_idx": 0,
          "epis_idx": 0,
          "episode_id": 0,
          "raw_episode_id": 3,
          "task_name": "PickXtimes",
          "difficulty": "medium",
          "split": "train",
          "keyframe_indices": [42, 81]
        }
      ]
    }

The authority marker means the mapping was established by matching current
``front_rgb`` content to pickle ``image`` content with SHA-256, not by relying
on filesystem iteration order or language-text heuristics. Unresolved in-scope
matches make the catalog non-authoritative. Explicit ``out_of_scope_unmatched``
episode ids are skipped; any other missing mapping remains a hard failure.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import re
import sys
from typing import Any

import numpy as np

if __package__:
    from .history_transforms import TOKENS_PER_FRAME
    from .history_transforms import strict_past_even_sampling_indices
else:
    from history_transforms import TOKENS_PER_FRAME
    from history_transforms import strict_past_even_sampling_indices


MANIFEST_SCHEMA = "robomme_data_inspection_v1"
CATALOG_SCHEMA = "robomme_episode_catalog_v1"
CATALOG_MAPPING_METHOD = "front_rgb_sha256"
DEFAULT_TASKS = "PickXTimes,VideoUnmaskSwap,VideoPlaceOrder"

# The benchmark's canonical spelling is PickXtimes.  This explicit spelling
# alias is metadata normalization, not task inference from language.
TASK_ALIASES = {
    "PickXTimes": "PickXtimes",
    "PickXtimes": "PickXtimes",
}

OBSERVATION_KEYS = ("image", "wrist_image", "state")
SUBGOAL_KEYS = (
    "simple_subgoal",
    "grounded_subgoal",
    "simple_subgoal_online",
    "grounded_subgoal_online",
)
PICKLE_KEYFRAME_KEYS = (
    "is_subgoal_boundary",
    "is_keyframe",
    "keyframe",
)


class InspectionError(RuntimeError):
    """Fatal dataset/schema error that should still be written to JSON."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _canonical_task_name(task_name: str) -> str:
    return TASK_ALIASES.get(task_name, task_name)


def _parse_tasks(raw: str) -> list[dict[str, str]]:
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    if not requested:
        raise InspectionError("--tasks must contain at least one task")

    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for name in requested:
        canonical = _canonical_task_name(name)
        if canonical in seen:
            continue
        seen.add(canonical)
        result.append({"requested": name, "canonical": canonical})
    return result


def _safe_text(value: Any, *, max_chars: int = 2048) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        array = np.asarray(value)
        if array.size != 1:
            return None
        scalar = array.reshape(-1)[0]
        if isinstance(scalar, bytes):
            text = scalar.decode("utf-8", errors="replace")
        else:
            text = str(scalar)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "…"


def _describe_value(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        return {
            "python_type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, str):
        return {
            "python_type": "str",
            "length": len(value),
        }
    if isinstance(value, bytes):
        return {
            "python_type": "bytes",
            "length": len(value),
        }
    try:
        array = np.asarray(value)
    except Exception:
        return {"python_type": type(value).__name__}
    return {
        "python_type": type(value).__name__,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def _scalar_int(data: Mapping[str, Any], key: str) -> int:
    if key not in data:
        raise InspectionError(f"pickle sample is missing required field {key!r}")
    value = np.asarray(data[key])
    if value.size != 1:
        raise InspectionError(
            f"pickle field {key!r} must contain one value, got shape {value.shape}"
        )
    try:
        return int(value.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError) as error:
        raise InspectionError(f"pickle field {key!r} is not an integer") from error


def _scalar_bool(data: Mapping[str, Any], key: str) -> bool | None:
    if key not in data:
        return None
    value = np.asarray(data[key])
    if value.size != 1:
        return None
    return bool(value.reshape(-1)[0])


def _load_pickle(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            data = pickle.load(stream)
    except Exception as error:
        raise InspectionError(f"failed to read pickle {path}: {error}") from error
    if not isinstance(data, dict):
        raise InspectionError(
            f"pickle {path} contains {type(data).__name__}, expected dict"
        )
    return data


def _numeric_pickle_paths(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise InspectionError(f"pickle data directory does not exist: {data_dir}")
    paths: list[tuple[int, Path]] = []
    ignored: list[str] = []
    for path in data_dir.glob("*.pkl"):
        try:
            sample_id = int(path.stem)
        except ValueError:
            ignored.append(path.name)
            continue
        paths.append((sample_id, path))
    if not paths:
        raise InspectionError(f"no numeric *.pkl samples found under {data_dir}")
    paths.sort(key=lambda item: item[0])
    return [path for _, path in paths]


def _load_stats(dataset_path: Path) -> dict[str, Any]:
    stats_path = dataset_path / "meta" / "stats.json"
    if not stats_path.is_file():
        raise InspectionError(f"dataset stats file does not exist: {stats_path}")
    try:
        with stats_path.open("r", encoding="utf-8") as stream:
            stats = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise InspectionError(f"failed to read {stats_path}: {error}") from error
    if not isinstance(stats, dict):
        raise InspectionError(f"{stats_path} must contain a JSON object")
    return stats


def _catalog_problem(
    code: str, message: str, **details: Any
) -> dict[str, Any]:
    return {"code": code, "message": message, **details}


def _list_field(document: Mapping[str, Any], key: str) -> list[Any]:
    value = document.get(key, [])
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _parse_catalog_scope(
    document: Mapping[str, Any],
    problems: list[dict[str, Any]],
) -> tuple[frozenset[int], dict[str, Any]]:
    scope = document.get("scope")
    if not isinstance(scope, Mapping):
        problems.append(
            _catalog_problem(
                "catalog_scope_invalid",
                "catalog scope must be an object",
            )
        )
        scope = {}

    raw_tasks = scope.get("tasks")
    if (
        not isinstance(raw_tasks, list)
        or not raw_tasks
        or any(not isinstance(task, str) or not task for task in raw_tasks)
        or len(raw_tasks) != len(set(raw_tasks))
    ):
        problems.append(
            _catalog_problem(
                "catalog_scope_tasks_invalid",
                "scope.tasks must be unique non-empty strings",
            )
        )
        scope_tasks: tuple[str, ...] = ()
    else:
        scope_tasks = tuple(_canonical_task_name(task) for task in raw_tasks)

    def integer_field(
        container: Mapping[str, Any],
        key: str,
        *,
        minimum: int = 0,
    ) -> int | None:
        value = container.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            problems.append(
                _catalog_problem(
                    "catalog_count_invalid",
                    f"{key} must be an integer >= {minimum}",
                    field=key,
                    observed=value,
                )
            )
            return None
        return value

    max_raw_episodes = integer_field(
        scope, "max_raw_episodes_per_file", minimum=1
    )
    expected_episode_count = integer_field(
        scope, "expected_episode_count", minimum=1
    )
    declared_out_of_scope_count = integer_field(
        scope, "out_of_scope_preprocessed_episode_count"
    )
    if (
        scope_tasks
        and max_raw_episodes is not None
        and expected_episode_count is not None
        and expected_episode_count != len(scope_tasks) * max_raw_episodes
    ):
        problems.append(
            _catalog_problem(
                "catalog_scope_count_inconsistent",
                "scope expected_episode_count must equal "
                "len(tasks) * max_raw_episodes_per_file",
            )
        )

    raw_out_of_scope = document.get("out_of_scope_unmatched")
    if not isinstance(raw_out_of_scope, list):
        problems.append(
            _catalog_problem(
                "catalog_out_of_scope_invalid",
                "out_of_scope_unmatched must be an explicit list",
            )
        )
        raw_out_of_scope = []
    out_of_scope_ids: set[int] = set()
    for position, raw_entry in enumerate(raw_out_of_scope):
        if not isinstance(raw_entry, Mapping):
            problems.append(
                _catalog_problem(
                    "catalog_out_of_scope_entry_invalid",
                    "out_of_scope_unmatched entries must be objects",
                    position=position,
                )
            )
            continue
        global_id = raw_entry.get("global_epis_idx")
        if isinstance(global_id, bool) or not isinstance(global_id, int):
            problems.append(
                _catalog_problem(
                    "catalog_out_of_scope_episode_invalid",
                    "out-of-scope entry has no integer global_epis_idx",
                    position=position,
                )
            )
            continue
        if global_id in out_of_scope_ids:
            problems.append(
                _catalog_problem(
                    "catalog_out_of_scope_episode_duplicate",
                    "out-of-scope global_epis_idx appears more than once",
                    global_epis_idx=global_id,
                )
            )
            continue
        reason = raw_entry.get("reason")
        if not isinstance(reason, str) or not reason:
            problems.append(
                _catalog_problem(
                    "catalog_out_of_scope_reason_missing",
                    "out-of-scope episode must include a reason",
                    global_epis_idx=global_id,
                )
            )
            continue
        out_of_scope_ids.add(global_id)

    if (
        declared_out_of_scope_count is not None
        and declared_out_of_scope_count != len(out_of_scope_ids)
    ):
        problems.append(
            _catalog_problem(
                "catalog_out_of_scope_count_inconsistent",
                "scope out-of-scope count does not match out_of_scope_unmatched",
                declared=declared_out_of_scope_count,
                observed=len(out_of_scope_ids),
            )
        )

    return frozenset(out_of_scope_ids), {
        "scope_tasks": list(scope_tasks),
        "max_raw_episodes_per_file": max_raw_episodes,
        "expected_episode_count": expected_episode_count,
        "declared_out_of_scope_episode_count": declared_out_of_scope_count,
        "preprocessed_episode_count": integer_field(
            document, "preprocessed_episode_count", minimum=1
        ),
        "raw_episode_count": integer_field(
            document, "raw_episode_count", minimum=1
        ),
        "catalog_episode_count": integer_field(
            document, "catalog_episode_count", minimum=1
        ),
    }


def _load_episode_catalog(
    path: Path,
) -> tuple[
    dict[int, dict[str, Any]],
    frozenset[int],
    dict[str, Any],
    list[dict[str, Any]],
]:
    problems: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        return {}, frozenset(), {"path": str(path), "authoritative": False}, [
            _catalog_problem(
                "catalog_read_failed",
                f"failed to read episode catalog: {error}",
            )
        ]
    if not isinstance(document, dict):
        return {}, frozenset(), {"path": str(path), "authoritative": False}, [
            _catalog_problem(
                "catalog_not_object",
                "episode catalog must contain a JSON object",
            )
        ]

    matching = document.get("matching", {})
    if not isinstance(matching, dict):
        matching = {}
    schema = document.get("schema_version")
    method = document.get("mapping_method")
    declared_authoritative = document.get("authoritative") is True
    status = document.get("status")

    if schema != CATALOG_SCHEMA:
        problems.append(
            _catalog_problem(
                "catalog_schema_mismatch",
                f"schema_version must be {CATALOG_SCHEMA!r}",
                observed=schema,
            )
        )
    if method != CATALOG_MAPPING_METHOD:
        problems.append(
            _catalog_problem(
                "catalog_mapping_method_not_authoritative",
                "catalog must be built from unique front_rgb/image SHA-256 matches",
                expected=CATALOG_MAPPING_METHOD,
                observed=method,
            )
        )
    if not declared_authoritative:
        problems.append(
            _catalog_problem(
                "catalog_not_declared_authoritative",
                "catalog must set authoritative=true",
            )
        )
    if status != "ok":
        problems.append(
            _catalog_problem(
                "catalog_status_not_ok",
                "catalog status must be 'ok'",
                observed=status,
            )
        )

    out_of_scope_ids, scope_audit = _parse_catalog_scope(
        document, problems
    )

    unresolved: dict[str, list[Any]] = {}
    for key in ("ambiguities", "unmatched", "duplicates"):
        direct = document.get(key)
        if not isinstance(direct, list):
            problems.append(
                _catalog_problem(
                    "catalog_unresolved_field_invalid",
                    f"catalog {key} must be an explicit list",
                    field=key,
                )
            )
            direct = []
        values = [*direct, *_list_field(matching, key)]
        if values:
            unresolved[key] = values
    if unresolved:
        problems.append(
            _catalog_problem(
                "catalog_has_unresolved_matches",
                "catalog contains unmatched, duplicate, or ambiguous hash matches",
                unresolved=unresolved,
            )
        )

    episodes = document.get("episodes")
    if not isinstance(episodes, (list, dict)):
        problems.append(
            _catalog_problem(
                "catalog_episodes_missing",
                "catalog must contain an episodes list or mapping",
            )
        )
        episodes = []

    if isinstance(episodes, dict):
        raw_entries: list[Any] = []
        for raw_global_id, raw_entry in episodes.items():
            if isinstance(raw_entry, dict):
                entry = dict(raw_entry)
                entry.setdefault("global_epis_idx", raw_global_id)
                raw_entries.append(entry)
            else:
                raw_entries.append(raw_entry)
    else:
        raw_entries = list(episodes)

    mapping: dict[int, dict[str, Any]] = {}
    required_fields = (
        "task_name",
        "difficulty",
        "split",
        "raw_episode_id",
        "num_timesteps",
        "keyframe_indices",
        "match_count",
        "verified_frame_count",
        "pkl_front_rgb_sha256",
        "raw_front_rgb_sha256",
    )
    sha256_pattern = re.compile(r"[0-9a-f]{64}")
    for position, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, dict):
            problems.append(
                _catalog_problem(
                    "catalog_episode_not_object",
                    "each catalog episode must be an object",
                    position=position,
                )
            )
            continue
        entry = dict(raw_entry)
        raw_global_id = entry.get("global_epis_idx", entry.get("epis_idx"))
        try:
            global_id = int(raw_global_id)
        except (TypeError, ValueError, OverflowError):
            problems.append(
                _catalog_problem(
                    "catalog_global_episode_invalid",
                    "episode entry has no valid global_epis_idx",
                    position=position,
                )
            )
            continue
        if global_id in mapping:
            problems.append(
                _catalog_problem(
                    "catalog_global_episode_duplicate",
                    "global_epis_idx appears more than once",
                    global_epis_idx=global_id,
                )
            )
            continue

        missing = [key for key in required_fields if entry.get(key) is None]
        raw_episode_id = entry.get("raw_episode_id")
        if missing:
            problems.append(
                _catalog_problem(
                    "catalog_episode_fields_missing",
                    "episode entry lacks required authoritative metadata",
                    global_epis_idx=global_id,
                    missing=missing,
                )
            )
            continue

        for alias in ("epis_idx", "episode_id"):
            if entry.get(alias) != global_id:
                problems.append(
                    _catalog_problem(
                        "catalog_episode_global_id_inconsistent",
                        f"episode {alias} must equal global_epis_idx",
                        global_epis_idx=global_id,
                        observed=entry.get(alias),
                    )
                )
                break
        else:
            alias = None
        if alias is not None:
            continue
        for field in ("task_name", "difficulty", "split"):
            if not isinstance(entry[field], str) or not entry[field]:
                problems.append(
                    _catalog_problem(
                        "catalog_episode_string_field_invalid",
                        f"episode {field} must be a non-empty string",
                        global_epis_idx=global_id,
                        field=field,
                    )
                )
                break
        else:
            field = None
        if field is not None:
            continue
        match_count = entry["match_count"]
        if isinstance(match_count, bool) or match_count != 1:
            problems.append(
                _catalog_problem(
                    "catalog_episode_match_not_unique",
                    "episode match_count must equal one",
                    global_epis_idx=global_id,
                    match_count=match_count,
                )
            )
            continue
        verified_frame_count = entry["verified_frame_count"]
        if (
            isinstance(verified_frame_count, bool)
            or not isinstance(verified_frame_count, int)
            or verified_frame_count < 1
        ):
            problems.append(
                _catalog_problem(
                    "catalog_episode_verification_count_invalid",
                    "verified_frame_count must be a positive integer",
                    global_epis_idx=global_id,
                    verified_frame_count=verified_frame_count,
                )
            )
            continue
        num_timesteps = entry["num_timesteps"]
        if (
            isinstance(num_timesteps, bool)
            or not isinstance(num_timesteps, int)
            or num_timesteps < 1
        ):
            problems.append(
                _catalog_problem(
                    "catalog_episode_timestep_count_invalid",
                    "num_timesteps must be a positive integer",
                    global_epis_idx=global_id,
                    num_timesteps=num_timesteps,
                )
            )
            continue
        pkl_hash = entry["pkl_front_rgb_sha256"]
        raw_hash = entry["raw_front_rgb_sha256"]
        if (
            not isinstance(pkl_hash, str)
            or sha256_pattern.fullmatch(pkl_hash) is None
            or raw_hash != pkl_hash
        ):
            problems.append(
                _catalog_problem(
                    "catalog_episode_hash_invalid",
                    "raw and pickle front_rgb hashes must be equal 64-hex SHA-256",
                    global_epis_idx=global_id,
                )
            )
            continue

        entry["global_epis_idx"] = global_id
        entry["epis_idx"] = global_id
        entry["task_name"] = _canonical_task_name(str(entry["task_name"]))
        entry["raw_episode_id"] = raw_episode_id
        entry["episode_id"] = entry.get("episode_id", global_id)
        keyframes = entry["keyframe_indices"]
        if not isinstance(keyframes, list) or any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in keyframes
        ):
            problems.append(
                _catalog_problem(
                    "catalog_keyframes_invalid",
                    "keyframe_indices must be an explicit list of integers",
                    global_epis_idx=global_id,
                )
            )
            continue
        entry["keyframe_indices"] = sorted(set(keyframes))
        if any(
            index < 0 or index >= num_timesteps
            for index in entry["keyframe_indices"]
        ):
            problems.append(
                _catalog_problem(
                    "catalog_keyframes_out_of_range",
                    "keyframe_indices must fall within num_timesteps",
                    global_epis_idx=global_id,
                )
            )
            continue
        mapping[global_id] = entry

    expected_episode_count = scope_audit["expected_episode_count"]
    catalog_episode_count = scope_audit["catalog_episode_count"]
    raw_episode_count = scope_audit["raw_episode_count"]
    preprocessed_episode_count = scope_audit["preprocessed_episode_count"]
    scope_tasks = set(scope_audit["scope_tasks"])
    if (
        expected_episode_count is not None
        and len(mapping) != expected_episode_count
    ):
        problems.append(
            _catalog_problem(
                "catalog_scoped_mapping_incomplete",
                "mapped episode count does not match scope expected_episode_count",
                mapped=len(mapping),
                expected=expected_episode_count,
            )
        )
    if catalog_episode_count is not None and catalog_episode_count != len(mapping):
        problems.append(
            _catalog_problem(
                "catalog_episode_count_inconsistent",
                "catalog_episode_count does not match episodes",
                declared=catalog_episode_count,
                observed=len(mapping),
            )
        )
    if (
        raw_episode_count is not None
        and expected_episode_count is not None
        and raw_episode_count != expected_episode_count
    ):
        problems.append(
            _catalog_problem(
                "catalog_raw_scope_count_inconsistent",
                "raw_episode_count does not match scope expected_episode_count",
            )
        )
    if (
        preprocessed_episode_count is not None
        and preprocessed_episode_count != len(mapping) + len(out_of_scope_ids)
    ):
        problems.append(
            _catalog_problem(
                "catalog_preprocessed_partition_incomplete",
                "preprocessed episodes are not fully partitioned into mapped "
                "scope and out_of_scope_unmatched",
            )
        )
    outside_scope_tasks = sorted(
        {entry["task_name"] for entry in mapping.values()} - scope_tasks
    )
    if outside_scope_tasks:
        problems.append(
            _catalog_problem(
                "catalog_episode_task_outside_scope",
                "mapped episodes contain tasks outside scope.tasks",
                tasks=outside_scope_tasks,
            )
        )
    overlap = set(mapping).intersection(out_of_scope_ids)
    if overlap:
        problems.append(
            _catalog_problem(
                "catalog_scope_overlap",
                "episodes cannot be both mapped and out-of-scope",
                global_epis_idx=sorted(overlap),
            )
        )

    audit = {
        "path": str(path.resolve()),
        "schema_version": schema,
        "mapping_method": method,
        "declared_authoritative": declared_authoritative,
        "status": status,
        "episode_count": len(mapping),
        "out_of_scope_episode_count": len(out_of_scope_ids),
        **scope_audit,
        "authoritative": not problems,
    }
    return mapping, out_of_scope_ids, audit, problems


def _schema_probe(path: Path, data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "sample_file": str(path),
        "keys": sorted(data),
        "fields": {
            key: _describe_value(value)
            for key, value in sorted(data.items())
        },
        "canonical_task_field_present": "task_name" in data,
        "split_field_present": "split" in data,
        "difficulty_field_present": "difficulty" in data,
        "keyframe_field_present": any(
            key in data for key in PICKLE_KEYFRAME_KEYS
        ),
    }


def _inspect_sample(
    sample_path: Path,
    data: Mapping[str, Any],
    catalog_entry: Mapping[str, Any],
    dataset_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample_problems: list[dict[str, Any]] = []
    sample_id = int(sample_path.stem)
    global_episode_id = _scalar_int(data, "epis_idx")
    timestep = _scalar_int(data, "step_idx")
    exec_start_idx = _scalar_int(data, "exec_start_idx")
    history_indices = strict_past_even_sampling_indices(timestep)
    leakage_violations = [
        index for index in history_indices if not 0 <= index < timestep
    ]
    if leakage_violations:
        sample_problems.append(
            _catalog_problem(
                "future_history_detected",
                "one or more history frames are not strictly before timestep",
                sample_id=sample_id,
                timestep=timestep,
                violations=leakage_violations,
            )
        )

    feature_dir = (
        dataset_path / "features" / f"episode_{global_episode_id}"
    )
    memory_blocks: list[dict[str, Any]] = []
    missing_features: list[int] = []
    for slot, frame_index in enumerate(history_indices):
        feature_path = feature_dir / f"token_emb_{frame_index}.npy"
        exists = feature_path.is_file()
        if not exists:
            missing_features.append(frame_index)
        memory_blocks.append(
            {
                "memory_block": slot,
                "source_frame_index": frame_index,
                "token_start": slot * TOKENS_PER_FRAME,
                "token_stop_exclusive": (slot + 1) * TOKENS_PER_FRAME,
                "feature_exists": exists,
            }
        )
    if missing_features:
        sample_problems.append(
            _catalog_problem(
                "history_features_missing",
                "one or more sampled strict-past feature files are missing",
                sample_id=sample_id,
                global_epis_idx=global_episode_id,
                missing_frame_indices=missing_features,
            )
        )

    observations = {
        key: _describe_value(data[key])
        for key in OBSERVATION_KEYS
        if key in data
    }
    missing_observations = [
        key for key in OBSERVATION_KEYS if key not in data
    ]
    if missing_observations:
        sample_problems.append(
            _catalog_problem(
                "observation_fields_missing",
                "sample lacks required current observation fields",
                sample_id=sample_id,
                missing=missing_observations,
            )
        )

    action_description = (
        _describe_value(data["actions"]) if "actions" in data else None
    )
    if action_description is None:
        sample_problems.append(
            _catalog_problem(
                "actions_missing",
                "sample lacks the action chunk",
                sample_id=sample_id,
            )
        )

    subgoals = {
        key: {
            "present": key in data,
            "value": _safe_text(data.get(key)),
        }
        for key in SUBGOAL_KEYS
    }
    pickle_keyframe_keys = [
        key for key in PICKLE_KEYFRAME_KEYS if key in data
    ]
    catalog_has_keyframes = "keyframe_indices" in catalog_entry
    keyframe_indices = list(catalog_entry.get("keyframe_indices", []))
    keyframe_available = bool(pickle_keyframe_keys) or catalog_has_keyframes
    current_is_keyframe: bool | None
    if pickle_keyframe_keys:
        current_is_keyframe = _scalar_bool(data, pickle_keyframe_keys[0])
    elif catalog_has_keyframes:
        current_is_keyframe = timestep in set(keyframe_indices)
    else:
        current_is_keyframe = None

    num_timesteps = catalog_entry.get("num_timesteps")
    progress_ratio: float | None = None
    if isinstance(num_timesteps, int) and num_timesteps > 1:
        progress_ratio = timestep / (num_timesteps - 1)

    sample = {
        "sample_id": sample_id,
        "sample_file": str(sample_path),
        "task_name": catalog_entry["task_name"],
        "episode_id": catalog_entry["episode_id"],
        "raw_episode_id": catalog_entry["raw_episode_id"],
        "global_epis_idx": global_episode_id,
        "difficulty": catalog_entry["difficulty"],
        "split": catalog_entry["split"],
        "timestep": timestep,
        "exec_start_idx": exec_start_idx,
        "progress_ratio": progress_ratio,
        "is_demo": _scalar_bool(data, "is_demo"),
        "instruction": _safe_text(data.get("prompt")),
        "current_observation_keys": list(observations),
        "current_observations": observations,
        "action_chunk": action_description,
        "strict_past_definition": "source_frame_index < timestep",
        "sampled_history_frame_indices": list(history_indices),
        "memory_blocks": memory_blocks,
        "memory_token_count": len(history_indices) * TOKENS_PER_FRAME,
        "right_padding_token_count": (
            32 - len(history_indices)
        )
        * TOKENS_PER_FRAME,
        "history_features_complete": not missing_features,
        "history_strictly_past": not leakage_violations,
        "subgoal_annotation_available": any(
            item["present"] for item in subgoals.values()
        ),
        "subgoals": subgoals,
        "keyframe_annotation_available": keyframe_available,
        "keyframe_annotation_source": (
            "pickle"
            if pickle_keyframe_keys
            else "episode_catalog"
            if catalog_has_keyframes
            else None
        ),
        "keyframe_indices": keyframe_indices if catalog_has_keyframes else None,
        "current_is_keyframe": current_is_keyframe,
    }
    return sample, sample_problems


def _base_manifest(
    dataset_path: Path, requested_tasks: Sequence[Mapping[str, str]]
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA,
        "generated_at_utc": _utc_now().isoformat(),
        "status": "running",
        "dataset_path": str(dataset_path.resolve()),
        "loader_semantics": {
            "batch_size": 1,
            "num_workers": 0,
            "access": "sequential_direct_pickle",
            "model_or_gpu_imports": False,
        },
        "requested_tasks": list(requested_tasks),
        "dataset_summary": {},
        "episode_catalog": None,
        "schema_probe": None,
        "samples": [],
        "ambiguities": [],
        "errors": [],
        "no_future_leakage": {
            "definition": "every selected history frame index must be < timestep",
            "status": "not_checked",
        },
    }


def inspect_dataset(
    dataset_path: Path,
    requested_tasks: Sequence[Mapping[str, str]],
    episode_catalog_path: Path | None,
) -> tuple[dict[str, Any], int]:
    manifest = _base_manifest(dataset_path, requested_tasks)
    pickle_paths = _numeric_pickle_paths(dataset_path / "data")
    stats = _load_stats(dataset_path)
    manifest["dataset_summary"] = {
        "pickle_files_discovered": len(pickle_paths),
        "pickle_files_scanned": 0,
        "stats": stats,
    }

    first_data = _load_pickle(pickle_paths[0])
    manifest["dataset_summary"]["pickle_files_scanned"] = 1
    manifest["schema_probe"] = _schema_probe(pickle_paths[0], first_data)

    catalog_auto_discovered = False
    if episode_catalog_path is None:
        default_catalog = dataset_path / "episode_catalog.json"
        if default_catalog.is_file():
            episode_catalog_path = default_catalog
            catalog_auto_discovered = True

    if episode_catalog_path is None:
        manifest["episode_catalog"] = {
            "provided": False,
            "authoritative": False,
        }
        manifest["ambiguities"].extend(
            [
                _catalog_problem(
                    "missing_authoritative_episode_catalog",
                    "official pickle samples have no canonical task, split, "
                    "difficulty, or raw episode identity; task-specific "
                    "selection is not possible",
                ),
                _catalog_problem(
                    "video_task_language_collision",
                    "VideoUnmask and VideoUnmaskSwap prompt/subgoal text are "
                    "not a valid discriminator; no text heuristic was used",
                    affected_tasks=["VideoUnmask", "VideoUnmaskSwap"],
                ),
                _catalog_problem(
                    "keyframe_annotation_absent",
                    "official pickle samples do not retain "
                    "is_subgoal_boundary/keyframe annotations",
                ),
            ]
        )
        manifest["status"] = "failed"
        manifest["no_future_leakage"]["status"] = "not_checked_no_task_mapping"
        return manifest, 2

    (
        catalog,
        out_of_scope_episode_ids,
        catalog_audit,
        catalog_problems,
    ) = _load_episode_catalog(episode_catalog_path)
    manifest["episode_catalog"] = {
        "provided": True,
        "auto_discovered": catalog_auto_discovered,
        **catalog_audit,
    }
    if catalog_problems:
        manifest["ambiguities"].extend(catalog_problems)
        manifest["status"] = "failed"
        manifest["no_future_leakage"]["status"] = (
            "not_checked_non_authoritative_catalog"
        )
        return manifest, 2

    target_names = [item["canonical"] for item in requested_tasks]
    catalog_tasks = {entry["task_name"] for entry in catalog.values()}
    absent_from_catalog = [
        task for task in target_names if task not in catalog_tasks
    ]
    if absent_from_catalog:
        manifest["ambiguities"].append(
            _catalog_problem(
                "requested_task_absent_from_catalog",
                "one or more requested tasks have no catalog episodes",
                tasks=absent_from_catalog,
            )
        )
        manifest["status"] = "failed"
        manifest["no_future_leakage"]["status"] = "not_checked_missing_tasks"
        return manifest, 2

    selected: dict[str, dict[str, Any]] = {}
    unexpected_unmapped_episode_ids: set[int] = set()
    skipped_out_of_scope_episode_ids: set[int] = set()
    out_of_scope_samples_skipped = 0
    first_path = pickle_paths[0]
    for path in pickle_paths:
        if path == first_path:
            data = first_data
        else:
            data = _load_pickle(path)
            manifest["dataset_summary"]["pickle_files_scanned"] += 1
        global_episode_id = _scalar_int(data, "epis_idx")
        catalog_entry = catalog.get(global_episode_id)
        if catalog_entry is None:
            if global_episode_id in out_of_scope_episode_ids:
                skipped_out_of_scope_episode_ids.add(global_episode_id)
                out_of_scope_samples_skipped += 1
                continue
            unexpected_unmapped_episode_ids.add(global_episode_id)
            continue
        task_name = catalog_entry["task_name"]
        if task_name not in target_names or task_name in selected:
            continue
        sample, sample_problems = _inspect_sample(
            path, data, catalog_entry, dataset_path
        )
        selected[task_name] = sample
        manifest["errors"].extend(sample_problems)
        if len(selected) == len(target_names):
            break

    manifest["dataset_summary"]["out_of_scope_samples_skipped"] = (
        out_of_scope_samples_skipped
    )
    manifest["dataset_summary"]["out_of_scope_episode_ids_seen"] = sorted(
        skipped_out_of_scope_episode_ids
    )
    if unexpected_unmapped_episode_ids:
        manifest["ambiguities"].append(
            _catalog_problem(
                "pickle_episode_missing_from_catalog_scope",
                "scanned pickle samples reference episodes that are neither "
                "mapped inside catalog.scope nor explicitly declared in "
                "out_of_scope_unmatched",
                global_epis_idx=sorted(unexpected_unmapped_episode_ids),
            )
        )

    missing_samples = [
        task for task in target_names if task not in selected
    ]
    if missing_samples:
        manifest["errors"].append(
            _catalog_problem(
                "requested_task_sample_not_found",
                "no pickle sample was found for one or more requested tasks",
                tasks=missing_samples,
            )
        )

    manifest["samples"] = [
        selected[task] for task in target_names if task in selected
    ]
    leakage_failures = [
        sample["task_name"]
        for sample in manifest["samples"]
        if not sample["history_strictly_past"]
    ]
    manifest["no_future_leakage"]["status"] = (
        "failed" if leakage_failures else "passed"
    )
    manifest["no_future_leakage"]["failed_tasks"] = leakage_failures

    if manifest["ambiguities"] or manifest["errors"] or missing_samples:
        manifest["status"] = "failed"
        return manifest, 2
    manifest["status"] = "ok"
    return manifest, 0


def _manifest_path(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = _utc_now().strftime("%Y%m%dT%H%M%S.%fZ")
    path = output_root / f"data_inspection_{timestamp}.json"
    if path.exists():
        raise InspectionError(f"refusing to overwrite existing output: {path}")
    return path


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect one preprocessed RoboMME sample per requested task using "
            "a direct batch_size=1, num_workers=0 CPU path."
        )
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        required=True,
        help="Preprocessed root containing data/, features/, and meta/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory for data_inspection_<timestamp>.json.",
    )
    parser.add_argument(
        "--tasks",
        default=DEFAULT_TASKS,
        help=(
            "Comma-separated canonical tasks or explicit aliases "
            f"(default: {DEFAULT_TASKS})."
        ),
    )
    parser.add_argument(
        "--episode-catalog",
        type=Path,
        default=None,
        help=(
            "Optional authoritative robomme_episode_catalog_v1 JSON created "
            "from unique front_rgb/image SHA-256 matches. Without it the "
            "inspector records ambiguity and exits nonzero."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    requested_tasks: list[dict[str, str]]
    try:
        requested_tasks = _parse_tasks(args.tasks)
    except InspectionError as error:
        print(f"[inspect] error: {error}", file=sys.stderr)
        return 1

    output_path: Path | None = None
    try:
        output_path = _manifest_path(args.output_root)
        manifest, exit_code = inspect_dataset(
            args.dataset_path,
            requested_tasks,
            args.episode_catalog,
        )
    except Exception as error:
        manifest = _base_manifest(args.dataset_path, requested_tasks)
        manifest["status"] = "failed"
        manifest["errors"].append(
            _catalog_problem(
                "fatal_inspection_error",
                str(error),
                exception_type=type(error).__name__,
            )
        )
        exit_code = 1
        if output_path is None:
            try:
                output_path = _manifest_path(args.output_root)
            except Exception as output_error:
                print(
                    f"[inspect] fatal: {error}; could not create JSON output: "
                    f"{output_error}",
                    file=sys.stderr,
                )
                return 1

    assert output_path is not None
    manifest["output_path"] = str(output_path.resolve())
    try:
        _write_manifest(output_path, manifest)
    except Exception as error:
        print(
            f"[inspect] failed to write manifest {output_path}: {error}",
            file=sys.stderr,
        )
        return 1

    print(
        f"[inspect] status={manifest['status']} "
        f"samples={len(manifest['samples'])} "
        f"scanned={manifest['dataset_summary'].get('pickle_files_scanned', 0)}"
    )
    for sample in manifest["samples"]:
        print(
            "[inspect] "
            f"task={sample['task_name']} "
            f"episode={sample['episode_id']} "
            f"timestep={sample['timestep']} "
            f"history_tokens={sample['memory_token_count']}"
        )
    print(f"[inspect] manifest={output_path}")
    if manifest["ambiguities"]:
        print(
            "[inspect] ambiguity codes="
            + ",".join(item["code"] for item in manifest["ambiguities"]),
            file=sys.stderr,
        )
    if manifest["errors"]:
        print(
            "[inspect] error codes="
            + ",".join(item["code"] for item in manifest["errors"]),
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
