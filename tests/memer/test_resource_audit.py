from pathlib import Path
import stat
import zipfile

import pytest

from research.memer_repro.resource_audit import all_ready
from research.memer_repro.resource_audit import ensure_history_sidecar
from research.memer_repro.resource_audit import lora_module_from_key
from research.memer_repro.resource_audit import lora_shapes_compatible
from research.memer_repro.resource_audit import member_relative_path

GROUND_ROOT = "home/daiyp/MME-VLA-Suite/runs/ckpts/mme_vla_suite/symbolic-grounded-subgoal/79999"


def zip_info(name: str, mode: int = stat.S_IFREG | 0o640) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = mode << 16
    return info


def test_official_groundsg_prefix_is_stripped_exactly() -> None:
    info = zip_info(f"{GROUND_ROOT}/params/manifest.ocdbt")

    assert member_relative_path(info, GROUND_ROOT) == Path("params/manifest.ocdbt")


@pytest.mark.parametrize(
    "name",
    [
        f"{GROUND_ROOT}0/params/manifest.ocdbt",
        f"{GROUND_ROOT}/../80000/params/manifest.ocdbt",
        f"/{GROUND_ROOT}/params/manifest.ocdbt",
        f"{GROUND_ROOT}\\params\\manifest.ocdbt",
    ],
)
def test_groundsg_prefix_rejects_lookalikes_and_traversal(name: str) -> None:
    with pytest.raises(ValueError, match="unsafe or unexpected ZIP member"):
        member_relative_path(zip_info(name), GROUND_ROOT)


def test_archive_root_must_be_a_directory() -> None:
    with pytest.raises(ValueError, match="unsafe or unexpected ZIP member"):
        member_relative_path(zip_info(GROUND_ROOT), GROUND_ROOT)


def test_symbolic_link_is_rejected() -> None:
    info = zip_info(f"{GROUND_ROOT}/params/link", stat.S_IFLNK | 0o777)

    with pytest.raises(ValueError, match="symbolic links are not accepted"):
        member_relative_path(info, GROUND_ROOT)


def test_lora_tensor_key_maps_to_exact_base_module() -> None:
    module, side = lora_module_from_key("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight")

    assert module == "model.language_model.layers.0.mlp.down_proj"
    assert side == "A"


@pytest.mark.parametrize(
    ("base_shape", "a_shape", "b_shape", "expected"),
    [
        ((4096, 4096), (16, 4096), (4096, 16), True),
        ((4096, 2048), (16, 4096), (4096, 16), False),
        ((4096, 4096), (8, 4096), (4096, 16), False),
        ((4096,), (16, 4096), (4096, 16), False),
    ],
)
def test_lora_shape_compatibility(
    base_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    *,
    expected: bool,
) -> None:
    assert lora_shapes_compatible(base_shape, a_shape, b_shape) is expected


def test_all_ready_requires_lora_base_compatibility() -> None:
    manifest = {
        "qwen_base": {
            "exists": True,
            "shards": [{}, {}],
            "required_metadata": {"config.json": True},
        },
        "resources": {
            "adapter": {
                "classification": "lora_adapter",
                "archive": {"verified": True},
                "extracted_exists": True,
                "base_compatibility": {"compatible": False},
            },
            "policy": {
                "classification": "full_policy_checkpoint",
                "archive": {"verified": True},
                "extracted_exists": True,
            },
        },
    }

    assert all_ready(manifest) is False
    manifest["resources"]["adapter"]["base_compatibility"]["compatible"] = True
    assert all_ready(manifest) is True

    policy = manifest["resources"]["policy"]
    policy["history_config"] = "symbolic-grounded-subgoal.yaml"
    policy["runtime_sidecar"] = {"verified": False}
    assert all_ready(manifest) is False
    policy["runtime_sidecar"]["verified"] = True
    assert all_ready(manifest) is True


def test_history_sidecar_is_exact_and_has_no_newline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "symbolic-grounded-subgoal" / "79999"
    checkpoint.mkdir(parents=True)
    config_dir = tmp_path / "src/mme_vla_suite/models/config/robomme"
    config_dir.mkdir(parents=True)
    (config_dir / "symbolic-grounded-subgoal.yaml").write_text("integration_type: context\n")
    monkeypatch.setattr("research.memer_repro.resource_audit.REPO_ROOT", tmp_path)

    sidecar = ensure_history_sidecar(checkpoint, "symbolic-grounded-subgoal.yaml")

    assert sidecar == checkpoint.parent / "history_config.txt"
    assert sidecar.read_bytes() == b"symbolic-grounded-subgoal.yaml"


def test_history_sidecar_refuses_mismatched_existing_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "symbolic-grounded-subgoal" / "79999"
    checkpoint.mkdir(parents=True)
    config_dir = tmp_path / "src/mme_vla_suite/models/config/robomme"
    config_dir.mkdir(parents=True)
    (config_dir / "symbolic-grounded-subgoal.yaml").write_text("integration_type: context\n")
    sidecar = checkpoint.parent / "history_config.txt"
    sidecar.write_text("symbolic-grounded-subgoal.yaml\n")
    monkeypatch.setattr("research.memer_repro.resource_audit.REPO_ROOT", tmp_path)

    with pytest.raises(ValueError, match="unexpected history sidecar content"):
        ensure_history_sidecar(checkpoint, "symbolic-grounded-subgoal.yaml")

    assert sidecar.read_text() == "symbolic-grounded-subgoal.yaml\n"
