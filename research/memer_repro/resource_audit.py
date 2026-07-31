#!/usr/bin/env python3
"""Audit and safely extract the pinned RoboMME MemER reproduction resources."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import UTC
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import shutil
import stat
import tempfile
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = REPO_ROOT.parents[1]
DEFAULT_OUTPUT = WORK_ROOT / "outputs" / "robomme_memer_repro"
QWEN_BASE = WORK_ROOT / "checkpoints" / "Qwen" / "Qwen3-VL-4B-Instruct"
CKPT_ROOT = REPO_ROOT / "runs" / "ckpts"
RESOURCES: dict[str, dict[str, Any]] = {
    "memer": {
        "classification": "lora_adapter",
        "repository": "Yinpei/vlm_subgoal_predictor",
        "revision": "a243356b18a33a8b812be06952e49d239e8e614d",
        "archive": CKPT_ROOT / "vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300.zip",
        "sha256": "8483177bbbbea73359af23dbc2d60cd521b18c69aaeff4c42726bfc8cc0a0cac",
        "archive_bytes": 1_081_882_981,
        "archive_root": "checkpoint-1300",
        "root": "checkpoint-1300",
        "target": CKPT_ROOT / "vlm_subgoal_predictor/memer/grounded_subgoal/checkpoint-1300",
    },
    "qwen_grounded": {
        "classification": "lora_adapter",
        "repository": "Yinpei/vlm_subgoal_predictor",
        "revision": "a243356b18a33a8b812be06952e49d239e8e614d",
        "archive": CKPT_ROOT / "vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200.zip",
        "sha256": "0d6ed2574c88cc503e9f011a84b57530268e50c6d438ab1f6d6f7c511bba72dd",
        "archive_bytes": 1_081_762_320,
        "archive_root": "checkpoint-1200",
        "root": "checkpoint-1200",
        "target": CKPT_ROOT / "vlm_subgoal_predictor/qwenvl/grounded_subgoal/checkpoint-1200",
    },
    "groundsg": {
        "classification": "full_policy_checkpoint",
        "repository": "Yinpei/mme_vla_suite",
        "revision": "5db4d53ddb98c7f80cab08792dd53d985d712ab1",
        "archive": CKPT_ROOT / "mme_vla_suite/symbolic-grounded-subgoal/79999.zip",
        "sha256": "4a9577f5afa8e5225cb2e69e3820d4c7e5c7deb18f2ef00c10b4401eab575f94",
        "archive_bytes": 11_551_449_841,
        "archive_root": ("home/daiyp/MME-VLA-Suite/runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"),
        "root": "79999",
        "history_config": "symbolic-grounded-subgoal.yaml",
        "target": CKPT_ROOT / "mme_vla_suite/symbolic-grounded-subgoal/79999",
    },
}
ADAPTER_FILES = (
    "README.md",
    "adapter_model.safetensors",
    "adapter_config.json",
    "additional_config.json",
    "args.json",
    "trainer_state.json",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
    }
    if path.is_file():
        record["bytes"] = path.stat().st_size
        if include_hash:
            record["sha256"] = sha256_file(path)
    return record


def lora_module_from_key(key: str) -> tuple[str, str]:
    """Map a PEFT LoRA tensor key to its Qwen base module and A/B side."""
    prefix = "base_model.model."
    if not key.startswith(prefix):
        raise ValueError(f"unexpected LoRA tensor prefix: {key}")
    short_key = key[len(prefix) :]
    for suffix, side in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
        if short_key.endswith(suffix):
            return short_key.removesuffix(suffix), side
    raise ValueError(f"unexpected LoRA tensor suffix: {key}")


def lora_shapes_compatible(
    base_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
) -> bool:
    """Return whether B @ A has the exact shape of one base linear weight."""
    return bool(
        len(base_shape) == len(a_shape) == len(b_shape) == 2
        and a_shape[1] == base_shape[1]
        and b_shape[0] == base_shape[0]
        and a_shape[0] == b_shape[1]
    )


def adapter_base_compatibility(adapter_path: Path) -> dict[str, Any]:
    """Validate every adapter module name and shape against the pinned base."""
    from safetensors import safe_open

    index = json.loads((QWEN_BASE / "model.safetensors.index.json").read_text())["weight_map"]
    modules: dict[str, dict[str, tuple[int, ...]]] = {}
    errors: list[str] = []

    with ExitStack() as stack:
        adapter = stack.enter_context(safe_open(adapter_path, framework="pt", device="cpu"))
        shard_readers = {
            name: stack.enter_context(safe_open(QWEN_BASE / name, framework="pt", device="cpu"))
            for name in sorted(set(index.values()))
        }
        adapter_keys = list(adapter.keys())
        for key in adapter_keys:
            try:
                module, side = lora_module_from_key(key)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if side in modules.setdefault(module, {}):
                errors.append(f"duplicate LoRA {side} tensor for {module}")
                continue
            modules[module][side] = tuple(adapter.get_slice(key).get_shape())

        matched = 0
        ranks: set[int] = set()
        for module, sides in modules.items():
            base_key = f"{module}.weight"
            if base_key not in index:
                errors.append(f"missing base weight: {base_key}")
                continue
            if set(sides) != {"A", "B"}:
                errors.append(f"incomplete LoRA pair for {module}: {sorted(sides)}")
                continue
            base_shape = tuple(shard_readers[index[base_key]].get_slice(base_key).get_shape())
            a_shape = sides["A"]
            b_shape = sides["B"]
            ranks.add(a_shape[0])
            if not lora_shapes_compatible(base_shape, a_shape, b_shape):
                errors.append(f"shape mismatch for {module}: base={base_shape}, A={a_shape}, B={b_shape}")
                continue
            matched += 1

    return {
        "base_index_tensors": len(index),
        "adapter_tensors": len(adapter_keys),
        "lora_modules": len(modules),
        "matched_base_modules": matched,
        "rank_values": sorted(ranks),
        "errors": errors,
        "compatible": not errors and matched == len(modules),
    }


def ensure_history_sidecar(checkpoint_target: Path, history_config: str) -> Path:
    """Create the exact no-newline sidecar expected by released policy loading."""
    config_source = REPO_ROOT / "src/mme_vla_suite/models/config/robomme" / history_config
    if not config_source.is_file():
        raise FileNotFoundError(config_source)
    sidecar = checkpoint_target.parent / "history_config.txt"
    if sidecar.exists():
        actual = sidecar.read_text()
        if actual != history_config:
            raise ValueError(f"unexpected history sidecar content at {sidecar}: {actual!r} != {history_config!r}")
        return sidecar
    temporary = sidecar.with_suffix(".tmp")
    temporary.write_text(history_config)
    os.replace(temporary, sidecar)
    return sidecar


def member_relative_path(info: zipfile.ZipInfo, expected_root: str) -> Path:
    """Validate one member and return its path below the exact archive root."""
    archive_path = PurePosixPath(info.filename)
    parts = archive_path.parts
    root_parts = PurePosixPath(expected_root).parts
    if (
        not parts
        or archive_path.is_absolute()
        or parts[: len(root_parts)] != root_parts
        or ".." in parts
        or "\\" in info.filename
        or info.filename.startswith(("/", "\\"))
        or (len(parts) == len(root_parts) and not info.is_dir())
    ):
        raise ValueError(f"unsafe or unexpected ZIP member: {info.filename!r}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"symbolic links are not accepted: {info.filename!r}")
    if mode and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        raise ValueError(f"special file is not accepted: {info.filename!r}")
    return Path(*parts[len(root_parts) :])


def verified_archive(name: str) -> tuple[dict[str, Any], zipfile.ZipFile]:
    resource = RESOURCES[name]
    archive = Path(resource["archive"])
    if not archive.is_file():
        raise FileNotFoundError(archive)
    actual_bytes = archive.stat().st_size
    if actual_bytes != resource["archive_bytes"]:
        raise ValueError(f"{name} archive size mismatch: {actual_bytes} != {resource['archive_bytes']}")
    actual_hash = sha256_file(archive)
    if actual_hash != resource["sha256"]:
        raise ValueError(f"{name} archive SHA-256 mismatch: {actual_hash} != {resource['sha256']}")
    archive_file = zipfile.ZipFile(archive)
    for info in archive_file.infolist():
        member_relative_path(info, resource["archive_root"])
    return resource, archive_file


def extract_resource(name: str) -> Path:
    resource, archive_file = verified_archive(name)
    target = Path(resource["target"])
    if target.exists():
        if name == "groundsg":
            if not (target / "params").is_dir():
                raise FileExistsError(f"incomplete existing target: {target}")
            ensure_history_sidecar(target, resource["history_config"])
        elif not all((target / filename).is_file() for filename in ADAPTER_FILES[:4]):
            raise FileExistsError(f"incomplete existing target: {target}")
        return target

    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.extract-", dir=parent))
    try:
        selected = None
        if resource["classification"] == "lora_adapter":
            selected = {f"{resource['archive_root']}/{filename}" for filename in ADAPTER_FILES}
            names = {info.filename for info in archive_file.infolist()}
            missing = sorted(selected - names)
            if missing:
                raise ValueError(f"adapter archive missing files: {missing}")

        for info in archive_file.infolist():
            if info.is_dir() or (selected is not None and info.filename not in selected):
                continue
            relative = member_relative_path(info, resource["archive_root"])
            destination = (staging / resource["root"] / relative).resolve()
            if not destination.is_relative_to(staging.resolve()):
                raise ValueError(f"member escaped staging directory: {info.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive_file.open(info) as source, destination.open("wb") as sink:
                shutil.copyfileobj(source, sink, length=8 * 1024 * 1024)

        staged_target = staging / resource["root"]
        if name == "groundsg":
            if not (staged_target / "params").is_dir():
                raise ValueError("GroundSG archive did not contain 79999/params")
        elif not all((staged_target / filename).is_file() for filename in ADAPTER_FILES[:4]):
            raise ValueError("adapter inference extraction is incomplete")
        os.replace(staged_target, target)
        if name == "groundsg":
            ensure_history_sidecar(target, resource["history_config"])
    finally:
        archive_file.close()
        shutil.rmtree(staging, ignore_errors=True)
    return target


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def audit(output: Path) -> dict[str, Any]:
    qwen_shards = sorted(QWEN_BASE.glob("model-*.safetensors"))
    qwen = {
        "classification": "full_base_checkpoint",
        "repository": "Qwen/Qwen3-VL-4B-Instruct",
        "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "path": str(QWEN_BASE),
        "exists": QWEN_BASE.is_dir(),
        "bytes": directory_bytes(QWEN_BASE) if QWEN_BASE.is_dir() else None,
        "required_metadata": {
            name: (QWEN_BASE / name).is_file()
            for name in (
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "preprocessor_config.json",
                "tokenizer.json",
            )
        },
        "shards": [file_record(path) for path in qwen_shards],
    }

    audited_resources: dict[str, Any] = {}
    for name, resource in RESOURCES.items():
        archive = Path(resource["archive"])
        target = Path(resource["target"])
        archive_record = file_record(archive)
        archive_record["expected_bytes"] = resource["archive_bytes"]
        archive_record["expected_sha256"] = resource["sha256"]
        archive_record["verified"] = (
            archive_record.get("bytes") == resource["archive_bytes"]
            and archive_record.get("sha256") == resource["sha256"]
        )
        audited_resources[name] = {key: value for key, value in resource.items() if key not in {"archive", "target"}}
        audited_resources[name].update(
            {
                "archive": archive_record,
                "extracted_path": str(target),
                "extracted_exists": target.is_dir(),
                "extracted_bytes": directory_bytes(target) if target.is_dir() else None,
            }
        )
        if resource.get("history_config"):
            sidecar = target.parent / "history_config.txt"
            expected_content = resource["history_config"]
            sidecar_record = file_record(sidecar)
            sidecar_record.update(
                {
                    "expected_content": expected_content,
                    "verified": sidecar.is_file() and sidecar.read_text() == expected_content,
                    "config_source": str(REPO_ROOT / "src/mme_vla_suite/models/config/robomme" / expected_content),
                }
            )
            audited_resources[name]["runtime_sidecar"] = sidecar_record
        if resource["classification"] == "lora_adapter" and target.is_dir():
            audited_resources[name]["adapter_files"] = {
                filename: file_record(target / filename) for filename in ADAPTER_FILES if (target / filename).is_file()
            }
            try:
                audited_resources[name]["base_compatibility"] = adapter_base_compatibility(
                    target / "adapter_model.safetensors"
                )
            except Exception as exc:
                audited_resources[name]["base_compatibility"] = {
                    "compatible": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }

    manifest = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "training_performed": False,
        "pinned_upstream_commit": "ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b",
        "qwen_base": qwen,
        "resources": audited_resources,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    return manifest


def all_ready(manifest: dict[str, Any]) -> bool:
    qwen = manifest["qwen_base"]
    return bool(
        qwen["exists"]
        and len(qwen["shards"]) == 2
        and all(qwen["required_metadata"].values())
        and all(
            resource["archive"]["verified"]
            and resource["extracted_exists"]
            and (
                resource["classification"] != "lora_adapter"
                or resource.get("base_compatibility", {}).get("compatible") is True
            )
            and (not resource.get("history_config") or resource.get("runtime_sidecar", {}).get("verified") is True)
            for resource in manifest["resources"].values()
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT / "resource_manifest.json",
    )
    audit_parser.add_argument("--require-all", action="store_true")
    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument(
        "resource",
        choices=tuple(RESOURCES),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "extract":
        print(extract_resource(args.resource))
        return 0
    manifest = audit(args.output)
    ready = all_ready(manifest)
    print(json.dumps({"manifest": str(args.output), "all_ready": ready}))
    return 0 if ready or not args.require_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
