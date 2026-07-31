# ruff: noqa: SLF001
import hashlib
import json
from pathlib import Path

from research.memer_repro import vulkan_preflight


def test_resolved_icd_accepts_absolute_existing_library(tmp_path: Path) -> None:
    library = tmp_path / "libGLX_nvidia.so.0"
    library.write_bytes(b"test fixture")
    icd = tmp_path / "nvidia_icd.json"
    payload = {
        "file_format_version": "1.0.0",
        "ICD": {"library_path": str(library), "api_version": "1.2.140"},
    }
    icd.write_text(json.dumps(payload))

    assert vulkan_preflight._read_icd(icd) == payload
    assert vulkan_preflight._resolved_icd_library(payload, []) == library


def test_write_json_is_atomic_and_newline_terminated(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    vulkan_preflight._write_json(output, {"status": "ready"})

    assert json.loads(output.read_text()) == {"status": "ready"}
    assert output.read_bytes().endswith(b"\n")
    assert not output.with_suffix(".json.tmp").exists()


def test_verify_swiftshader_records_hashes_and_provenance(tmp_path: Path) -> None:
    library = tmp_path / "libvk_swiftshader.so"
    library.write_bytes(b"swiftshader fixture")
    icd = tmp_path / "vk_swiftshader_icd.json"
    icd.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {
                    "library_path": "./libvk_swiftshader.so",
                    "api_version": "1.0.5",
                },
            }
        )
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"distribution": "fixture", "version": "1"})
    )
    output = tmp_path / "verified.json"

    vulkan_preflight.verify_swiftshader(
        tmp_path,
        output,
        hashlib.sha256(library.read_bytes()).hexdigest(),
        hashlib.sha256(icd.read_bytes()).hexdigest(),
    )

    report = json.loads(output.read_text())
    assert report["status"] == "ready"
    assert report["distribution"] == "fixture"
    assert report["icd_library_path"] == "./libvk_swiftshader.so"
