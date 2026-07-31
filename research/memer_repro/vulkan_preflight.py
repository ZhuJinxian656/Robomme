"""Resolve, verify, and prove Vulkan runtimes before a RoboMME rollout."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import ctypes
from datetime import UTC
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

SYSTEM_ICDS = (
    Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
    Path("/etc/vulkan/icd.d/nvidia_icd.json"),
)
WORKSPACE_DRIVER_ROOTS = (
    Path("/workspace/zhujinxian/envs/nvidia-vulkan/lib64"),
    Path("/workspace/zhujinxian/envs/nvidia-vulkan/lib"),
)
SYSTEM_DRIVER_ROOTS = (
    Path("/usr/lib/x86_64-linux-gnu"),
    Path("/usr/lib64"),
    Path("/usr/lib"),
    Path("/lib/x86_64-linux-gnu"),
    Path("/lib64"),
    Path("/usr/local/nvidia/lib64"),
    Path("/usr/local/nvidia/lib"),
    Path("/run/nvidia/driver/usr/lib/x86_64-linux-gnu"),
    Path("/run/nvidia/driver/usr/lib64"),
)
ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH",
    "NVIDIA_DRIVER_CAPABILITIES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_VULKAN_LIBRARY",
    "SAPIEN_RENDER_DEVICE",
    "SAPIEN_VULKAN_LIBRARY_PATH",
    "VK_ICD_FILENAMES",
    "XDG_RUNTIME_DIR",
    "__EGL_VENDOR_LIBRARY_FILENAMES",
)


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _run(command: list[str]) -> dict[str, object]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception as exc:
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "command": command,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _icd_paths() -> list[Path]:
    paths = [
        Path(value)
        for value in os.environ.get("VK_ICD_FILENAMES", "").split(":")
        if value
    ]
    paths.extend(SYSTEM_ICDS)
    unique: list[Path] = []
    for path in paths:
        if path not in unique:
            unique.append(path)
    return unique


def _read_icd(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    icd = payload.get("ICD")
    if not isinstance(icd, dict):
        return None
    library = icd.get("library_path")
    if not isinstance(library, str) or not library:
        return None
    return payload


def _driver_roots() -> list[Path]:
    roots = list(WORKSPACE_DRIVER_ROOTS)
    roots.extend(
        Path(value)
        for value in os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if value
    )
    roots.extend(SYSTEM_DRIVER_ROOTS)
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def _ldconfig_libraries() -> list[Path]:
    result = _run(["ldconfig", "-p"])
    if result.get("exit_code") != 0:
        return []
    paths: list[Path] = []
    for line in str(result.get("stdout", "")).splitlines():
        if "libGLX_nvidia.so" not in line or "=>" not in line:
            continue
        candidate = Path(line.rsplit("=>", 1)[1].strip())
        if candidate.is_file() and candidate not in paths:
            paths.append(candidate)
    return paths


def _filesystem_libraries() -> list[Path]:
    paths: list[Path] = []
    for root in _driver_roots():
        if not root.is_dir():
            continue
        for candidate in sorted(root.glob("libGLX_nvidia.so*")):
            if candidate.is_file() and candidate not in paths:
                paths.append(candidate)
    return paths


def _library_candidates() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("NVIDIA_VULKAN_LIBRARY", "")
    if override:
        candidates.append(Path(override))
    for path in _ldconfig_libraries() + _filesystem_libraries():
        if path not in candidates:
            candidates.append(path)
    return candidates


def _loadable(library: str) -> tuple[bool, str | None]:
    try:
        ctypes.CDLL(library)
    except OSError as exc:
        return False, str(exc)
    return True, None


def _resolved_icd_library(
    payload: dict[str, object], candidates: Iterable[Path]
) -> Path | str | None:
    library = str(payload["ICD"]["library_path"])  # type: ignore[index]
    library_path = Path(library)
    if library_path.is_absolute() and library_path.is_file():
        return library_path
    loadable, _ = _loadable(library)
    if loadable:
        return library
    for candidate in candidates:
        if candidate.name == library_path.name or candidate.name.startswith(
            library_path.name + "."
        ):
            return candidate.resolve()
    return None


def _write_resolved_icd(run_dir: Path, library: Path | str, api_version: str) -> Path:
    generated = run_dir / "nvidia_icd.resolved.json"
    _write_json(
        generated,
        {
            "file_format_version": "1.0.0",
            "ICD": {
                "library_path": str(library),
                "api_version": api_version,
            },
        },
    )
    return generated


def prepare(run_dir: Path) -> Path:
    output = run_dir / "vulkan_preflight_prepare.json"
    candidates = _library_candidates()
    examined_icds: list[dict[str, object]] = []
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": _timestamp(),
        "status": "failed",
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
        "nvidia_smi": _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
        "candidate_libraries": [str(path) for path in candidates],
        "examined_icds": examined_icds,
    }

    for path in _icd_paths():
        item: dict[str, object] = {"path": str(path), "exists": path.is_file()}
        payload = _read_icd(path)
        if payload is None:
            item["valid_json"] = False
            examined_icds.append(item)
            continue
        item["valid_json"] = True
        library = str(payload["ICD"]["library_path"])  # type: ignore[index]
        item["library_path"] = library
        if "nvidia" not in library.lower() and "nvidia" not in path.name.lower():
            item["selected"] = False
            examined_icds.append(item)
            continue
        resolved = _resolved_icd_library(payload, candidates)
        item["resolved_library"] = str(resolved) if resolved is not None else None
        item["selected"] = resolved is not None
        examined_icds.append(item)
        if resolved is not None:
            api_version = str(payload["ICD"].get("api_version", "1.2.140"))  # type: ignore[index]
            generated = _write_resolved_icd(run_dir, resolved, api_version)
            report["status"] = "ready"
            report["source_icd"] = str(path)
            report["selected_icd"] = str(generated)
            report["selected_library"] = str(resolved)
            _write_json(output, report)
            return generated

    if candidates:
        resolved = candidates[0].resolve()
        generated = _write_resolved_icd(run_dir, resolved, "1.2.140")
        report["status"] = "ready"
        report["selected_icd"] = str(generated)
        report["selected_library"] = str(resolved)
        _write_json(output, report)
        return generated

    loadable, load_error = _loadable("libGLX_nvidia.so.0")
    if loadable:
        generated = _write_resolved_icd(run_dir, "libGLX_nvidia.so.0", "1.2.140")
        report["status"] = "ready"
        report["selected_icd"] = str(generated)
        report["selected_library"] = "libGLX_nvidia.so.0"
        _write_json(output, report)
        return generated

    report["error"] = (
        "No usable NVIDIA Vulkan ICD or libGLX_nvidia library was found. "
        "The GPU task must mount the NVIDIA graphics driver capability before "
        "the shell entrypoint starts; exporting the variable after container "
        "creation cannot add missing driver libraries."
    )
    report["libGLX_nvidia_load_error"] = load_error
    _write_json(output, report)
    raise RuntimeError(str(report["error"]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_swiftshader(
    root: Path,
    output: Path,
    library_sha256: str,
    icd_sha256: str,
) -> None:
    expected = {
        "libvk_swiftshader.so": library_sha256,
        "vk_swiftshader_icd.json": icd_sha256,
    }
    files: dict[str, object] = {}
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": _timestamp(),
        "status": "failed",
        "root": str(root),
        "expected": expected,
        "files": files,
    }
    try:
        for name, expected_hash in expected.items():
            path = root / name
            actual = _sha256(path)
            files[name] = {
                "bytes": path.stat().st_size,
                "sha256": actual,
            }
            if actual != expected_hash:
                raise RuntimeError(f"checksum mismatch for {path}: {actual}")
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        report["source_manifest"] = str(manifest_path)
        report["distribution"] = manifest.get("distribution")
        report["version"] = manifest.get("version")
        icd = json.loads((root / "vk_swiftshader_icd.json").read_text())
        library_path = icd.get("ICD", {}).get("library_path")
        if library_path != "./libvk_swiftshader.so":
            raise RuntimeError(f"unexpected SwiftShader ICD library path: {library_path}")
        report["icd_library_path"] = library_path
        report["status"] = "ready"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        _write_json(output, report)
        raise
    _write_json(output, report)


def verify_sapien_overlay(root: Path, output: Path, manifest_sha256: str) -> None:
    manifest_path = root / "manifest.json"
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": _timestamp(),
        "status": "failed",
        "root": str(root),
        "expected_manifest_sha256": manifest_sha256,
    }
    try:
        actual_manifest_sha256 = _sha256(manifest_path)
        report["manifest_sha256"] = actual_manifest_sha256
        if actual_manifest_sha256 != manifest_sha256:
            raise RuntimeError(
                "SAPIEN overlay manifest checksum mismatch: "
                f"{actual_manifest_sha256}"
            )
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("version") != "3.0.0b1":
            raise RuntimeError(
                f"unexpected SAPIEN overlay version: {manifest.get('version')}"
            )
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise RuntimeError("SAPIEN overlay manifest has no file records")
        verified_bytes = 0
        for relative, expected in files.items():
            path = root / relative
            actual = _sha256(path)
            if actual != expected["sha256"]:
                raise RuntimeError(f"SAPIEN overlay checksum mismatch: {path}")
            if path.stat().st_size != expected["bytes"]:
                raise RuntimeError(f"SAPIEN overlay size mismatch: {path}")
            verified_bytes += expected["bytes"]
        report["version"] = manifest["version"]
        report["file_count"] = len(files)
        report["verified_bytes"] = verified_bytes
        report["source"] = manifest.get("source")
        report["status"] = "ready"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        _write_json(output, report)
        raise
    _write_json(output, report)


def probe(output: Path, device_name: str) -> None:
    report: dict[str, object] = {
        "schema_version": 1,
        "timestamp_utc": _timestamp(),
        "status": "failed",
        "environment": {key: os.environ.get(key) for key in ENV_KEYS},
    }
    try:
        import sapien

        report["sapien_version"] = getattr(sapien, "__version__", version("sapien"))
        report["sapien_module"] = str(Path(sapien.__file__).resolve())
        report["device_summary"] = str(sapien.render.get_device_summary())
        device = sapien.Device(device_name)
        report["requested_device"] = str(device)
        render_system = sapien.render.RenderSystem(device)
        report["render_system"] = str(render_system)
        del render_system
        report["status"] = "ready"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        _write_json(output, report)
        raise
    _write_json(output, report)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--run-dir", type=Path, required=True)
    probe_parser = subparsers.add_parser("probe")
    probe_parser.add_argument("--output", type=Path, required=True)
    probe_parser.add_argument("--device", default="cuda")
    verify_parser = subparsers.add_parser("verify-swiftshader")
    verify_parser.add_argument("--root", type=Path, required=True)
    verify_parser.add_argument("--output", type=Path, required=True)
    verify_parser.add_argument("--library-sha256", required=True)
    verify_parser.add_argument("--icd-sha256", required=True)
    overlay_parser = subparsers.add_parser("verify-sapien-overlay")
    overlay_parser.add_argument("--root", type=Path, required=True)
    overlay_parser.add_argument("--output", type=Path, required=True)
    overlay_parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()

    try:
        if args.command == "prepare":
            icd_path = prepare(args.run_dir)
            report = json.loads(
                (args.run_dir / "vulkan_preflight_prepare.json").read_text()
            )
            selected_library = Path(str(report["selected_library"]))
            print(icd_path)
            print(selected_library.parent if selected_library.is_absolute() else "")
        elif args.command == "probe":
            probe(args.output, args.device)
        elif args.command == "verify-swiftshader":
            verify_swiftshader(
                args.root,
                args.output,
                args.library_sha256,
                args.icd_sha256,
            )
        else:
            verify_sapien_overlay(
                args.root,
                args.output,
                args.manifest_sha256,
            )
    except Exception as exc:
        print(f"VULKAN_PREFLIGHT_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
