from pathlib import Path
import stat
import zipfile

import pytest

from research.memer_repro.resource_audit import member_relative_path

GROUND_ROOT = (
    "home/daiyp/MME-VLA-Suite/runs/ckpts/mme_vla_suite/"
    "symbolic-grounded-subgoal/79999"
)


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
