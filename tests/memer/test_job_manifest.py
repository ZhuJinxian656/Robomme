from __future__ import annotations

import json
from pathlib import Path

from research.memer_repro.job_manifest import finish_manifest
from research.memer_repro.job_manifest import start_manifest


def test_job_manifest_success_lifecycle(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    start = start_manifest(
        run_dir,
        stage="offline_smoke",
        source_commit="a" * 40,
        required_gpus=1,
        entrypoint="/path/to/smoke.sh",
    )

    assert start["status"] == "running"
    assert start["training_performed"] is False
    assert start["benchmark_reproduced"] is False

    finish = finish_manifest(run_dir, requested_status="success", exit_code=0)

    assert finish["status"] == "success"
    assert finish["exit_code"] == 0
    assert json.loads((run_dir / "run_manifest.json").read_text()) == finish


def test_nonzero_exit_cannot_be_published_as_success(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    start_manifest(
        run_dir,
        stage="closed_loop_button_unmask_ep0",
        source_commit="b" * 40,
        required_gpus=2,
        entrypoint="/path/to/closed.sh",
    )

    finish = finish_manifest(run_dir, requested_status="success", exit_code=17)

    assert finish["status"] == "failed"
    assert finish["requested_status"] == "success"
    assert finish["exit_code"] == 17
