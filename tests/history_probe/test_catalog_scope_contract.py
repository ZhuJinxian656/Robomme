from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import pytest

from research.history_probe import inspect_robomme_sample as inspector
from research.history_probe.run_offline_probe import ProbeError
from research.history_probe.run_offline_probe import _load_catalog
from research.history_probe.run_offline_probe import _scan_samples


def _catalog_document() -> dict[str, Any]:
    digest = "a" * 64
    return {
        "schema_version": "robomme_episode_catalog_v1",
        "generated_at_utc": "2026-07-26T00:00:00+00:00",
        "authoritative": True,
        "status": "ok",
        "mapping_method": "front_rgb_sha256",
        "dataset_path": "/synthetic/dataset",
        "raw_data_root": "/synthetic/raw",
        "scope": {
            "tasks": ["PickXtimes"],
            "max_raw_episodes_per_file": 1,
            "expected_episode_count": 1,
            "out_of_scope_preprocessed_episode_count": 1,
        },
        "anchors_per_episode": 3,
        "preprocessed_episode_count": 2,
        "raw_episode_count": 1,
        "catalog_episode_count": 1,
        "ambiguities": [],
        "unmatched": [],
        "out_of_scope_unmatched": [
            {
                "global_epis_idx": 99,
                "anchor_count": 3,
                "reason": "no raw episode matched every anchor",
            }
        ],
        "duplicates": [],
        "episodes": [
            {
                "global_epis_idx": 10,
                "epis_idx": 10,
                "episode_id": 10,
                "task_name": "PickXtimes",
                "task": "PickXtimes",
                "raw_episode_id": 0,
                "difficulty": "medium",
                "split": "train",
                "num_timesteps": 100,
                "episode_length": 100,
                "max_step": 99,
                "exec_start_idx": 0,
                "keyframe_indices": [50],
                "match_count": 1,
                "verified_frame_count": 100,
                "pkl_front_rgb_sha256": digest,
                "raw_front_rgb_sha256": digest,
                "anchor_matches": [],
            }
        ],
    }


def _write_catalog(path: Path, document: dict[str, Any] | None = None) -> Path:
    path.write_text(
        json.dumps(_catalog_document() if document is None else document),
        encoding="utf-8",
    )
    return path


def _write_pickle(path: Path, epis_idx: int, step_idx: int) -> None:
    with path.open("wb") as stream:
        pickle.dump({"epis_idx": epis_idx, "step_idx": step_idx}, stream)


def test_runner_skips_only_declared_out_of_scope_samples(
    tmp_path: Path,
) -> None:
    catalog = _load_catalog(_write_catalog(tmp_path / "catalog.json"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # The out-of-scope sample is deliberately below min_timestep. Scope
    # classification must happen before the timestep eligibility filter.
    _write_pickle(data_dir / "0.pkl", epis_idx=99, step_idx=0)
    _write_pickle(data_dir / "1.pkl", epis_idx=10, step_idx=32)

    refs, audit = _scan_samples(
        data_dir,
        catalog,
        requested_tasks={"PickXtimes"},
        scan_limit=10,
        min_timestep=32,
    )

    assert [ref.epis_idx for ref in refs] == [10]
    assert audit == {
        "pickle_samples_considered": 2,
        "out_of_scope_samples_skipped": 1,
        "out_of_scope_episode_ids_seen": [99],
    }


def test_runner_fails_closed_for_unknown_episode_before_timestep_filter(
    tmp_path: Path,
) -> None:
    catalog = _load_catalog(_write_catalog(tmp_path / "catalog.json"))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_pickle(data_dir / "0.pkl", epis_idx=98, step_idx=0)

    with pytest.raises(ProbeError, match="neither mapped inside"):
        _scan_samples(
            data_dir,
            catalog,
            requested_tasks={"PickXtimes"},
            scan_limit=10,
            min_timestep=32,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("schema_version", "wrong", "schema_version"),
        ("mapping_method", "heuristic", "mapping_method"),
        ("authoritative", False, "authoritative/status"),
        ("status", "failed", "authoritative/status"),
        ("ambiguities", [{"code": "ambiguous"}], "unresolved ambiguities"),
        ("unmatched", [{"global_epis_idx": 1}], "unresolved unmatched"),
        ("duplicates", [{"global_epis_idx": 1}], "unresolved duplicates"),
    ),
)
def test_runner_rejects_non_authoritative_catalog_contract(
    tmp_path: Path,
    field: str,
    value: Any,
    message: str,
) -> None:
    document = _catalog_document()
    document[field] = value
    catalog_path = _write_catalog(tmp_path / "catalog.json", document)

    with pytest.raises(ProbeError, match=message):
        _load_catalog(catalog_path)


def test_runner_rejects_inconsistent_scope_partition(tmp_path: Path) -> None:
    document = _catalog_document()
    document["scope"]["out_of_scope_preprocessed_episode_count"] = 2

    with pytest.raises(ProbeError, match="out_of_scope_preprocessed_episode_count"):
        _load_catalog(_write_catalog(tmp_path / "catalog.json", document))


def test_runner_rejects_mapped_out_of_scope_overlap(tmp_path: Path) -> None:
    document = _catalog_document()
    document["out_of_scope_unmatched"][0]["global_epis_idx"] = 10

    with pytest.raises(ProbeError, match="overlap"):
        _load_catalog(_write_catalog(tmp_path / "catalog.json", document))


def test_inspector_loader_exposes_authoritative_scope(tmp_path: Path) -> None:
    catalog_path = _write_catalog(tmp_path / "catalog.json")

    mapping, out_of_scope, audit, problems = inspector._load_episode_catalog(
        catalog_path
    )

    assert problems == []
    assert set(mapping) == {10}
    assert out_of_scope == frozenset({99})
    assert audit["scope_tasks"] == ["PickXtimes"]
    assert audit["out_of_scope_episode_count"] == 1
    assert audit["authoritative"] is True


@pytest.mark.parametrize(
    ("field", "value", "expected_code"),
    (
        ("match_count", None, "catalog_episode_fields_missing"),
        ("match_count", 0, "catalog_episode_match_not_unique"),
        (
            "verified_frame_count",
            None,
            "catalog_episode_fields_missing",
        ),
        (
            "verified_frame_count",
            0,
            "catalog_episode_verification_count_invalid",
        ),
        (
            "pkl_front_rgb_sha256",
            None,
            "catalog_episode_fields_missing",
        ),
        (
            "raw_front_rgb_sha256",
            "b" * 64,
            "catalog_episode_hash_invalid",
        ),
        (
            "pkl_front_rgb_sha256",
            "A" * 64,
            "catalog_episode_hash_invalid",
        ),
    ),
)
def test_inspector_rejects_missing_or_corrupt_authority_evidence(
    tmp_path: Path,
    field: str,
    value: Any,
    expected_code: str,
) -> None:
    document = _catalog_document()
    document["episodes"][0][field] = value
    catalog_path = _write_catalog(tmp_path / "catalog.json", document)

    mapping, _, audit, problems = inspector._load_episode_catalog(catalog_path)

    assert mapping == {}
    assert audit["authoritative"] is False
    assert any(problem["code"] == expected_code for problem in problems)


def _inspector_dataset(tmp_path: Path, first_episode: int) -> tuple[Path, Path]:
    dataset = tmp_path / "dataset"
    data_dir = dataset / "data"
    meta_dir = dataset / "meta"
    data_dir.mkdir(parents=True)
    meta_dir.mkdir()
    (meta_dir / "stats.json").write_text("{}", encoding="utf-8")
    _write_pickle(data_dir / "0.pkl", epis_idx=first_episode, step_idx=0)
    _write_pickle(data_dir / "1.pkl", epis_idx=10, step_idx=32)
    catalog_path = _write_catalog(dataset / "episode_catalog.json")
    return dataset, catalog_path


def test_inspector_skips_declared_out_of_scope_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, catalog_path = _inspector_dataset(tmp_path, first_episode=99)

    def inspect_stub(
        path: Path, data: dict[str, Any], entry: dict[str, Any], dataset_path: Path
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        del path, data, dataset_path
        return {
            "task_name": entry["task_name"],
            "history_strictly_past": True,
        }, []

    monkeypatch.setattr(inspector, "_inspect_sample", inspect_stub)
    manifest, status = inspector.inspect_dataset(
        dataset,
        [{"requested": "PickXTimes", "canonical": "PickXtimes"}],
        catalog_path,
    )

    assert status == 0
    assert manifest["status"] == "ok"
    assert manifest["ambiguities"] == []
    assert manifest["dataset_summary"]["out_of_scope_samples_skipped"] == 1
    assert manifest["dataset_summary"]["out_of_scope_episode_ids_seen"] == [99]


def test_inspector_fails_closed_for_episode_not_in_scope_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, catalog_path = _inspector_dataset(tmp_path, first_episode=98)

    monkeypatch.setattr(
        inspector,
        "_inspect_sample",
        lambda path, data, entry, dataset_path: (
            {"task_name": entry["task_name"], "history_strictly_past": True},
            [],
        ),
    )
    manifest, status = inspector.inspect_dataset(
        dataset,
        [{"requested": "PickXTimes", "canonical": "PickXtimes"}],
        catalog_path,
    )

    assert status == 2
    assert manifest["status"] == "failed"
    assert any(
        problem["code"] == "pickle_episode_missing_from_catalog_scope"
        for problem in manifest["ambiguities"]
    )
