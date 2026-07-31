#!/usr/bin/env python3
"""Build an authoritative preprocessed-to-raw RoboMME episode catalog.

Episode identity is established only by SHA-256 matches between the current
``image`` stored in preprocessed pickle samples and ``obs/front_rgb`` at the
same timestep in raw HDF5. Filesystem enumeration order and language strings
are never used for identity. Multiple anchors are intersected, every matched
episode's available pickle frames are then verified, and zero/multiple/reused
matches make the output non-authoritative.

The resulting JSON is consumed by ``inspect_robomme_sample.py`` and by the
offline probe runner. It always distinguishes the preprocessed global
``epis_idx`` from the task-local ``raw_episode_id``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import numpy as np


CATALOG_SCHEMA = "robomme_episode_catalog_v1"
MAPPING_METHOD = "front_rgb_sha256"


class CatalogBuildError(RuntimeError):
    """Fatal input/output error."""


@dataclass(frozen=True, order=True)
class RawEpisodeRef:
    h5_path: str
    raw_episode_id: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "h5_path": self.h5_path,
            "raw_episode_id": self.raw_episode_id,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_array(value: Any) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(b"\0")
    digest.update(",".join(str(dim) for dim in array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _scalar_int(data: Mapping[str, Any], key: str) -> int:
    if key not in data:
        raise CatalogBuildError(f"pickle sample is missing {key!r}")
    value = np.asarray(data[key])
    if value.size != 1:
        raise CatalogBuildError(
            f"pickle field {key!r} must be scalar-like, got {value.shape}"
        )
    try:
        return int(value.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError) as error:
        raise CatalogBuildError(f"pickle field {key!r} is not an integer") from error


def _load_pickle(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            data = pickle.load(stream)
    except Exception as error:
        raise CatalogBuildError(f"failed to read pickle {path}: {error}") from error
    if not isinstance(data, dict):
        raise CatalogBuildError(f"pickle {path} does not contain a dict")
    return data


def _pickle_paths(dataset_path: Path) -> list[Path]:
    data_dir = dataset_path / "data"
    if not data_dir.is_dir():
        raise CatalogBuildError(f"pickle data directory does not exist: {data_dir}")
    numeric: list[tuple[int, Path]] = []
    for path in data_dir.glob("*.pkl"):
        try:
            sample_id = int(path.stem)
        except ValueError:
            continue
        numeric.append((sample_id, path))
    if not numeric:
        raise CatalogBuildError(f"no numeric *.pkl files found under {data_dir}")
    numeric.sort(key=lambda item: item[0])
    return [path for _, path in numeric]


def _scan_preprocessed(
    dataset_path: Path,
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    episodes: dict[int, list[dict[str, Any]]] = defaultdict(list)
    ambiguities: list[dict[str, Any]] = []
    seen_steps: dict[int, set[int]] = defaultdict(set)
    paths = _pickle_paths(dataset_path)
    for ordinal, path in enumerate(paths, start=1):
        data = _load_pickle(path)
        global_id = _scalar_int(data, "epis_idx")
        timestep = _scalar_int(data, "step_idx")
        if timestep in seen_steps[global_id]:
            ambiguities.append(
                {
                    "code": "duplicate_pickle_episode_timestep",
                    "global_epis_idx": global_id,
                    "timestep": timestep,
                    "sample_file": str(path),
                }
            )
            continue
        seen_steps[global_id].add(timestep)
        if "image" not in data:
            raise CatalogBuildError(f"pickle {path} has no current image field")
        episodes[global_id].append(
            {
                "sample_id": int(path.stem),
                "sample_file": str(path),
                "timestep": timestep,
                "front_rgb_sha256": _sha256_array(data["image"]),
            }
        )
        if ordinal % 10_000 == 0:
            print(f"[catalog] hashed_pickles={ordinal}/{len(paths)}")
    for records in episodes.values():
        records.sort(key=lambda item: (item["timestep"], item["sample_id"]))
    return dict(episodes), ambiguities


def _select_anchors(
    records: Sequence[Mapping[str, Any]], anchor_count: int
) -> list[dict[str, Any]]:
    count = min(anchor_count, len(records))
    if count == 0:
        return []
    positions = np.linspace(0, len(records) - 1, count, dtype=np.int64)
    unique_positions = list(dict.fromkeys(int(position) for position in positions))
    return [dict(records[position]) for position in unique_positions]


def _h5_paths(raw_data_root: Path) -> list[Path]:
    if not raw_data_root.is_dir():
        raise CatalogBuildError(
            f"raw HDF5 root does not exist: {raw_data_root}"
        )
    paths = sorted(
        {
            *raw_data_root.rglob("*.h5"),
            *raw_data_root.rglob("*.hdf5"),
        },
        key=lambda path: str(path.resolve()),
    )
    if not paths:
        raise CatalogBuildError(f"no *.h5 or *.hdf5 found under {raw_data_root}")
    return paths


def _raw_episode_ids(h5_file: Any) -> list[int]:
    result: list[int] = []
    for key in h5_file.keys():
        if not key.startswith("episode_"):
            continue
        try:
            result.append(int(key.split("_", 1)[1]))
        except ValueError:
            continue
    return sorted(result)


def _import_h5py() -> Any:
    try:
        import h5py
    except ImportError as error:
        raise CatalogBuildError(
            "h5py is required only for build_episode_catalog.py; run it in "
            "the isolated RoboMME CPU/data environment"
        ) from error
    return h5py


def _build_raw_anchor_lookup(
    raw_data_root: Path,
    anchors_by_episode: Mapping[int, Sequence[Mapping[str, Any]]],
    max_raw_episodes_per_file: int,
) -> tuple[
    dict[tuple[int, str], set[RawEpisodeRef]],
    int,
    list[dict[str, Any]],
]:
    h5py = _import_h5py()
    needed_keys = {
        (int(anchor["timestep"]), str(anchor["front_rgb_sha256"]))
        for anchors in anchors_by_episode.values()
        for anchor in anchors
    }
    needed_timesteps = sorted({key[0] for key in needed_keys})
    lookup: dict[tuple[int, str], set[RawEpisodeRef]] = defaultdict(set)
    read_failures: list[dict[str, Any]] = []
    raw_episode_count = 0

    for path in _h5_paths(raw_data_root):
        print(f"[catalog] scan_raw={path}")
        try:
            with h5py.File(path, "r") as h5_file:
                for raw_episode_id in _raw_episode_ids(h5_file)[:max_raw_episodes_per_file]:
                    raw_episode_count += 1
                    episode = h5_file[f"episode_{raw_episode_id}"]
                    ref = RawEpisodeRef(str(path.resolve()), raw_episode_id)
                    for timestep in needed_timesteps:
                        timestep_key = f"timestep_{timestep}"
                        if timestep_key not in episode:
                            continue
                        current = episode[timestep_key]
                        try:
                            image = current["obs"]["front_rgb"][()]
                        except KeyError:
                            read_failures.append(
                                {
                                    "code": "raw_front_rgb_missing",
                                    **ref.as_dict(),
                                    "timestep": timestep,
                                }
                            )
                            continue
                        key = (timestep, _sha256_array(image))
                        if key in needed_keys:
                            lookup[key].add(ref)
        except Exception as error:
            read_failures.append(
                {
                    "code": "raw_h5_read_failed",
                    "h5_path": str(path),
                    "error": str(error),
                }
            )
    return dict(lookup), raw_episode_count, read_failures


def _resolve_candidates(
    anchors_by_episode: Mapping[int, Sequence[Mapping[str, Any]]],
    lookup: Mapping[tuple[int, str], set[RawEpisodeRef]],
) -> tuple[
    dict[int, RawEpisodeRef],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    resolved: dict[int, RawEpisodeRef] = {}
    unmatched: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for global_id, anchors in sorted(anchors_by_episode.items()):
        candidate_sets = [
            lookup.get(
                (int(anchor["timestep"]), str(anchor["front_rgb_sha256"])),
                set(),
            )
            for anchor in anchors
        ]
        candidates = (
            set.intersection(*candidate_sets) if candidate_sets else set()
        )
        if not candidates:
            unmatched.append(
                {
                    "global_epis_idx": global_id,
                    "anchor_count": len(anchors),
                    "reason": "no raw episode matched every anchor",
                }
            )
        elif len(candidates) > 1:
            duplicates.append(
                {
                    "global_epis_idx": global_id,
                    "anchor_count": len(anchors),
                    "reason": "multiple raw episodes matched every anchor",
                    "candidates": [
                        ref.as_dict() for ref in sorted(candidates)
                    ],
                }
            )
        else:
            resolved[global_id] = next(iter(candidates))

    reverse: dict[RawEpisodeRef, list[int]] = defaultdict(list)
    for global_id, ref in resolved.items():
        reverse[ref].append(global_id)
    for ref, global_ids in reverse.items():
        if len(global_ids) <= 1:
            continue
        duplicates.append(
            {
                "reason": "one raw episode matched multiple global episodes",
                **ref.as_dict(),
                "global_epis_idx": sorted(global_ids),
            }
        )
        for global_id in global_ids:
            resolved.pop(global_id, None)
    return resolved, unmatched, duplicates


def _decode_scalar(value: Any) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise CatalogBuildError(f"expected scalar metadata, got {array.shape}")
    scalar = array.reshape(-1)[0]
    if isinstance(scalar, bytes):
        return scalar.decode("utf-8", errors="strict")
    if isinstance(scalar, np.generic):
        return scalar.item()
    return scalar


def _task_from_h5_filename(path: Path) -> str:
    stem = path.stem
    for prefix in ("record_dataset_", "data_"):
        if stem.startswith(prefix) and len(stem) > len(prefix):
            return stem[len(prefix) :]
    raise CatalogBuildError(
        "cannot derive canonical task from HDF5 filename; expected "
        f"record_dataset_<Task>.h5 or data_<Task>.h5, got {path.name}"
    )


def _split_from_path(
    path: Path, raw_data_root: Path, default_split: str | None
) -> str:
    aliases = {
        "train": "train",
        "val": "val",
        "validation": "val",
        "test": "test",
        "eval": "eval",
        "evaluation": "eval",
    }
    try:
        relative = path.resolve().relative_to(raw_data_root.resolve())
    except ValueError:
        relative = path.resolve()
    inferred = {
        aliases[part.lower()]
        for part in relative.parts[:-1]
        if part.lower() in aliases
    }
    if len(inferred) == 1:
        return next(iter(inferred))
    if len(inferred) > 1:
        raise CatalogBuildError(
            f"raw path contains conflicting split components: {relative}"
        )
    if default_split is None:
        raise CatalogBuildError(
            f"cannot infer split from {relative}; pass --default-split only "
            "when the entire raw root is known to be one split"
        )
    return default_split


def _timestep_ids(episode: Any) -> list[int]:
    result: list[int] = []
    for key in episode.keys():
        if not key.startswith("timestep_"):
            continue
        try:
            result.append(int(key.rsplit("_", 1)[1]))
        except ValueError:
            continue
    return sorted(result)


def _raw_metadata(
    path: Path,
    raw_data_root: Path,
    raw_episode_id: int,
    episode: Any,
    default_split: str | None,
) -> dict[str, Any]:
    timestep_ids = _timestep_ids(episode)
    if not timestep_ids:
        raise CatalogBuildError("raw episode has no timestep groups")
    setup = episode.get("setup")
    if setup is None:
        raise CatalogBuildError("raw episode has no setup group")
    if "difficulty" not in setup:
        raise CatalogBuildError("raw episode setup has no difficulty")
    difficulty = str(_decode_scalar(setup["difficulty"][()]))
    seed = _decode_scalar(setup["seed"][()]) if "seed" in setup else None
    keyframes: list[int] = []
    exec_start_idx: int | None = None
    for timestep in timestep_ids:
        info = episode[f"timestep_{timestep}"].get("info")
        if info is None:
            continue
        if "is_subgoal_boundary" in info and bool(
            _decode_scalar(info["is_subgoal_boundary"][()])
        ):
            keyframes.append(timestep)
        if exec_start_idx is None and "is_video_demo" in info and not bool(
            _decode_scalar(info["is_video_demo"][()])
        ):
            exec_start_idx = timestep
    if exec_start_idx is None:
        exec_start_idx = 0
    return {
        "task_name": _task_from_h5_filename(path),
        "task": _task_from_h5_filename(path),
        "raw_episode_id": raw_episode_id,
        "difficulty": difficulty,
        "split": _split_from_path(path, raw_data_root, default_split),
        "seed": seed,
        "num_timesteps": len(timestep_ids),
        "episode_length": len(timestep_ids),
        "max_step": max(timestep_ids),
        "exec_start_idx": exec_start_idx,
        "keyframe_indices": keyframes,
        "source_h5": str(path.resolve()),
    }


def _verify_and_describe(
    raw_data_root: Path,
    preprocessed: Mapping[int, Sequence[Mapping[str, Any]]],
    anchors_by_episode: Mapping[int, Sequence[Mapping[str, Any]]],
    resolved: Mapping[int, RawEpisodeRef],
    default_split: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    h5py = _import_h5py()
    by_path: dict[str, list[tuple[int, RawEpisodeRef]]] = defaultdict(list)
    for global_id, ref in resolved.items():
        by_path[ref.h5_path].append((global_id, ref))
    entries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for raw_path, matches in sorted(by_path.items()):
        path = Path(raw_path)
        try:
            with h5py.File(path, "r") as h5_file:
                for global_id, ref in sorted(matches):
                    episode_key = f"episode_{ref.raw_episode_id}"
                    if episode_key not in h5_file:
                        failures.append(
                            {
                                "code": "resolved_raw_episode_disappeared",
                                "global_epis_idx": global_id,
                                **ref.as_dict(),
                            }
                        )
                        continue
                    episode = h5_file[episode_key]
                    frame_failures: list[dict[str, Any]] = []
                    raw_hashes: dict[int, str] = {}
                    for record in preprocessed[global_id]:
                        timestep = int(record["timestep"])
                        timestep_key = f"timestep_{timestep}"
                        if timestep_key not in episode:
                            frame_failures.append(
                                {
                                    "timestep": timestep,
                                    "reason": "raw timestep missing",
                                }
                            )
                            continue
                        try:
                            raw_image = episode[timestep_key]["obs"]["front_rgb"][()]
                        except KeyError:
                            frame_failures.append(
                                {
                                    "timestep": timestep,
                                    "reason": "raw front_rgb missing",
                                }
                            )
                            continue
                        raw_hash = _sha256_array(raw_image)
                        raw_hashes[timestep] = raw_hash
                        if raw_hash != record["front_rgb_sha256"]:
                            frame_failures.append(
                                {
                                    "timestep": timestep,
                                    "reason": "front_rgb hash mismatch",
                                    "sample_id": record["sample_id"],
                                }
                            )
                    if frame_failures:
                        failures.append(
                            {
                                "code": "resolved_episode_full_verification_failed",
                                "global_epis_idx": global_id,
                                **ref.as_dict(),
                                "frame_failures": frame_failures,
                            }
                        )
                        continue
                    try:
                        metadata = _raw_metadata(
                            path,
                            raw_data_root,
                            ref.raw_episode_id,
                            episode,
                            default_split,
                        )
                    except Exception as error:
                        failures.append(
                            {
                                "code": "raw_episode_metadata_failed",
                                "global_epis_idx": global_id,
                                **ref.as_dict(),
                                "error": str(error),
                            }
                        )
                        continue
                    anchors = anchors_by_episode[global_id]
                    anchor_matches = [
                        {
                            "sample_id": anchor["sample_id"],
                            "timestep": anchor["timestep"],
                            "front_rgb_sha256": anchor["front_rgb_sha256"],
                        }
                        for anchor in anchors
                    ]
                    first_anchor = anchor_matches[0]
                    entry = {
                        "global_epis_idx": global_id,
                        "epis_idx": global_id,
                        "episode_id": global_id,
                        **metadata,
                        "match_count": 1,
                        "verified_frame_count": len(preprocessed[global_id]),
                        "pkl_front_rgb_sha256": first_anchor[
                            "front_rgb_sha256"
                        ],
                        "raw_front_rgb_sha256": raw_hashes[
                            int(first_anchor["timestep"])
                        ],
                        "anchor_matches": anchor_matches,
                    }
                    entries.append(entry)
        except Exception as error:
            failures.append(
                {
                    "code": "raw_h5_verification_read_failed",
                    "h5_path": raw_path,
                    "error": str(error),
                }
            )
    entries.sort(key=lambda entry: int(entry["epis_idx"]))
    return entries, failures


def build_catalog(
    dataset_path: Path,
    raw_data_root: Path,
    *,
    anchors_per_episode: int,
    default_split: str | None,
    max_raw_episodes_per_file: int,
) -> tuple[dict[str, Any], int]:
    if anchors_per_episode <= 0:
        raise CatalogBuildError("anchors_per_episode must be positive")
    if max_raw_episodes_per_file <= 0:
        raise CatalogBuildError("max_raw_episodes_per_file must be positive")
    raw_paths = _h5_paths(raw_data_root)
    scope_tasks = [_task_from_h5_filename(path) for path in raw_paths]
    if len(scope_tasks) != len(set(scope_tasks)):
        raise CatalogBuildError("raw mapping scope contains duplicate task files")
    preprocessed, pickle_ambiguities = _scan_preprocessed(dataset_path)
    anchors = {
        global_id: _select_anchors(records, anchors_per_episode)
        for global_id, records in preprocessed.items()
    }
    lookup, raw_episode_count, raw_read_failures = _build_raw_anchor_lookup(
        raw_data_root, anchors, max_raw_episodes_per_file
    )
    resolved, unmatched, duplicates = _resolve_candidates(anchors, lookup)
    entries, verification_failures = _verify_and_describe(
        raw_data_root,
        preprocessed,
        anchors,
        resolved,
        default_split,
    )
    ambiguities = [*pickle_ambiguities, *raw_read_failures, *verification_failures]
    expected_scope_count = len(scope_tasks) * max_raw_episodes_per_file
    resolved_global_ids = set(resolved)
    catalog_global_ids = {int(entry["epis_idx"]) for entry in entries}
    complete = (
        raw_episode_count == expected_scope_count
        and len(resolved_global_ids) == expected_scope_count
        and catalog_global_ids == resolved_global_ids
    )
    if not complete:
        ambiguities.append(
            {
                "code": "catalog_episode_count_incomplete",
                "preprocessed_episode_count": len(preprocessed),
                "expected_scope_episode_count": expected_scope_count,
                "raw_scope_episode_count": raw_episode_count,
                "resolved_episode_count": len(resolved),
                "catalog_episode_count": len(entries),
            }
        )
    full_hash_verification = all(
        int(entry["match_count"]) == 1
        and int(entry["verified_frame_count"])
        == len(preprocessed[int(entry["epis_idx"])])
        for entry in entries
    )
    if not full_hash_verification:
        ambiguities.append(
            {
                "code": "catalog_full_hash_verification_incomplete",
            }
        )
    authoritative = (
        complete
        and full_hash_verification
        and not ambiguities
        and not duplicates
    )
    catalog = {
        "schema_version": CATALOG_SCHEMA,
        "generated_at_utc": _utc_now(),
        "authoritative": authoritative,
        "status": "ok" if authoritative else "failed",
        "mapping_method": MAPPING_METHOD,
        "dataset_path": str(dataset_path.resolve()),
        "raw_data_root": str(raw_data_root.resolve()),
        "scope": {
            "tasks": sorted(scope_tasks),
            "max_raw_episodes_per_file": max_raw_episodes_per_file,
            "expected_episode_count": expected_scope_count,
            "out_of_scope_preprocessed_episode_count": len(preprocessed) - len(entries),
        },
        "anchors_per_episode": anchors_per_episode,
        "preprocessed_episode_count": len(preprocessed),
        "raw_episode_count": raw_episode_count,
        "catalog_episode_count": len(entries),
        "ambiguities": ambiguities,
        "unmatched": [] if authoritative else unmatched,
        "out_of_scope_unmatched": unmatched if authoritative else [],
        "duplicates": duplicates,
        "episodes": entries,
    }
    return catalog, 0 if authoritative else 2


def _write_json_exclusive(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build dataset/episode_catalog.json by unique current-image "
            "SHA-256 matching against raw RoboMME HDF5."
        )
    )
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--raw-data-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: <dataset-path>/episode_catalog.json; never overwritten.",
    )
    parser.add_argument("--anchors-per-episode", type=int, default=3)
    parser.add_argument(
        "--max-raw-episodes-per-file",
        type=int,
        default=5,
        help=(
            "Restrict each task HDF5 to the first N sorted episode IDs. "
            "The official sample was built with --max_episodes 5."
        ),
    )
    parser.add_argument(
        "--default-split",
        choices=("train", "val", "test", "eval"),
        default=None,
        help=(
            "Use only if every HDF5 under raw-data-root belongs to this split; "
            "otherwise split is inferred from path components."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = args.output or args.dataset_path / "episode_catalog.json"
    if output.exists():
        print(f"[catalog] refusing to overwrite existing output: {output}", file=sys.stderr)
        return 1
    try:
        catalog, exit_code = build_catalog(
            args.dataset_path,
            args.raw_data_root,
            anchors_per_episode=args.anchors_per_episode,
            default_split=args.default_split,
            max_raw_episodes_per_file=args.max_raw_episodes_per_file,
        )
        _write_json_exclusive(output, catalog)
    except Exception as error:
        failure = {
            "schema_version": CATALOG_SCHEMA,
            "generated_at_utc": _utc_now(),
            "authoritative": False,
            "status": "failed",
            "mapping_method": MAPPING_METHOD,
            "dataset_path": str(args.dataset_path.resolve()),
            "raw_data_root": str(args.raw_data_root.resolve()),
            "ambiguities": [
                {
                    "code": "fatal_catalog_build_error",
                    "exception_type": type(error).__name__,
                    "error": str(error),
                }
            ],
            "unmatched": [],
            "duplicates": [],
            "episodes": [],
        }
        try:
            _write_json_exclusive(output, failure)
        except Exception as output_error:
            print(
                f"[catalog] fatal: {error}; could not write {output}: {output_error}",
                file=sys.stderr,
            )
            return 1
        print(f"[catalog] fatal: {error}", file=sys.stderr)
        print(f"[catalog] output={output}")
        return 1

    print(
        f"[catalog] status={catalog['status']} "
        f"episodes={catalog['catalog_episode_count']}/"
        f"{catalog['preprocessed_episode_count']}"
    )
    print(f"[catalog] output={output}")
    if not catalog["authoritative"]:
        print(
            "[catalog] mapping is non-authoritative; inspect unmatched, "
            "duplicates, and ambiguities in JSON",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
