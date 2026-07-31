#!/usr/bin/env python3
"""One-GPU offline MemER inference smoke using an official RoboMME image."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any
import zipfile

import imageio.v3 as iio

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = REPO_ROOT / "examples" / "robomme"
API_PATH = EXAMPLE_ROOT / "subgoal_prediction/qwenvl/api_memer.py"
SAMPLE_MEMBER = "images/ButtonUnmask_ep0_step0.png"
SAMPLE_BYTES = 104_919
SAMPLE_CRC32 = 0xFD3F1D97
SAMPLE_SHAPE = (256, 256, 3)
TASK_GOAL = "first press the button, then pick up the container hiding the red cube"
COORDINATE = re.compile(r"<(\d+),\s*(\d+)>")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_api() -> Any:
    spec = importlib.util.spec_from_file_location("robomme_api_memer_smoke", API_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {API_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def extract_sample(archive: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zip_file:
        info = zip_file.getinfo(SAMPLE_MEMBER)
        if info.is_dir() or info.file_size != SAMPLE_BYTES or info.CRC != SAMPLE_CRC32:
            raise ValueError(f"invalid official sample metadata: bytes={info.file_size}, crc32={info.CRC:08x}")
        temporary = output.with_suffix(".tmp")
        temporary.write_bytes(zip_file.read(info))
        os.replace(temporary, output)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attn-impl", default="sdpa")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    result_path = output_dir / "offline_smoke_result.json"
    high_level_path = output_dir / "per_high_level_call.jsonl"
    result: dict[str, Any] = {
        "schema_version": 1,
        "started_at_utc": utc_now(),
        "training_performed": False,
        "base_model": str(args.base_model.resolve()),
        "adapter": str(args.adapter.resolve()),
        "sample_archive": str(args.images_zip.resolve()),
        "sample_member": SAMPLE_MEMBER,
        "task_goal": TASK_GOAL,
        "sample_expected_bytes": SAMPLE_BYTES,
        "sample_expected_crc32": f"{SAMPLE_CRC32:08x}",
        "adapter_loaded_over_base": False,
        "inference_completed": False,
        "success": False,
    }
    try:
        for required in (args.base_model, args.adapter, args.images_zip):
            if not required.exists():
                raise FileNotFoundError(required)
        sample_path = output_dir / "input_sample" / "ButtonUnmask_ep0_step0.png"
        extract_sample(args.images_zip, sample_path)
        image = iio.imread(sample_path)
        if image.shape != SAMPLE_SHAPE or image.dtype.name != "uint8":
            raise ValueError(f"unexpected official sample array: shape={image.shape}, dtype={image.dtype}")
        result["sample_shape"] = list(image.shape)
        result["sample_dtype"] = image.dtype.name

        module = load_api()
        model = module.Qwen3VLModelMemER(
            str(args.adapter.resolve()),
            base_model_path=str(args.base_model.resolve()),
            implementation="robomme_exact",
            fail_on_parse_error=True,
            high_level_log_path=str(high_level_path),
            attn_impl=args.attn_impl,
        )
        result["adapter_loaded_over_base"] = True
        episode_dir = output_dir / "episode_state" / "ButtonUnmask" / "ep0"
        model.start_new_episode(str(episode_dir), None, TASK_GOAL)
        model.add_execution_frame(image)
        returned_subgoal = model.call()

        records = [json.loads(line) for line in high_level_path.read_text().splitlines() if line.strip()]
        if len(records) != 1:
            raise ValueError(f"expected one high-level record, found {len(records)}")
        record = records[0]
        result["inference_completed"] = True
        parsed = record.get("parsed_json")
        if not isinstance(parsed, dict):
            raise ValueError("raw model response did not parse as a JSON object")
        if not isinstance(parsed.get("current_subtask"), str):
            raise ValueError("parsed response lacks current_subtask")
        positions = parsed.get("keyframe_positions")
        if not isinstance(positions, list):
            raise ValueError("parsed response lacks keyframe_positions list")
        prompt_audit = record.get("prompt")
        if not isinstance(prompt_audit, dict) or not isinstance(prompt_audit.get("recent_indices"), list):
            raise ValueError("high-level record lacks recent frame indices")
        if not isinstance(record.get("candidate_indices"), list):
            raise ValueError("high-level record lacks candidate indices")
        if not isinstance(record.get("memory_before"), list) or not isinstance(record.get("memory_after"), list):
            raise ValueError("high-level record lacks an inspectable memory transition")
        coordinates = [[int(x), int(y)] for x, y in COORDINATE.findall(returned_subgoal)]
        if not coordinates:
            raise ValueError(f"prediction is not grounded after coordinate scaling: {returned_subgoal!r}")
        if any(not (0 <= x < 256 and 0 <= y < 256) for x, y in coordinates):
            raise ValueError(f"scaled coordinate outside 256x256 frame: {coordinates}")

        result.update(
            {
                "success": True,
                "finished_at_utc": utc_now(),
                "returned_subgoal": returned_subgoal,
                "scaled_coordinates": coordinates,
                "raw_response": record.get("raw_response"),
                "parsed_json": parsed,
                "parse_error": record.get("parse_error"),
                "prompt": prompt_audit,
                "prompt_image_count": prompt_audit.get("image_count"),
                "prompt_image_order": prompt_audit.get("image_order"),
                "recent_indices": prompt_audit.get("recent_indices"),
                "candidate_relative_positions": record.get("candidate_relative_positions"),
                "candidate_indices": record.get("candidate_indices"),
                "invalid_keyframe_positions": record.get("invalid_keyframe_positions"),
                "memory_before": record.get("memory_before"),
                "memory_after": record.get("memory_after"),
                "selected_median_indices": record.get("selected_median_indices"),
            }
        )
        write_json(result_path, result)
        print(json.dumps({"offline_smoke_pass": True, "result": str(result_path)}))
        return 0
    except Exception as exc:
        result.update(
            {
                "finished_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        write_json(result_path, result)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
