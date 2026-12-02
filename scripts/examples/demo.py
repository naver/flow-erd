#!/usr/bin/env python3
# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Render a minimal agent-type-aware control-decoding demonstration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.controls.kinematics import decode_control_sequence  # noqa: E402


NAMES = ("vehicle", "pedestrian", "cyclist")
COLORS = ((31, 119, 180), (44, 160, 44), (214, 39, 40))


def build_controls(steps: int) -> torch.Tensor:
    time = torch.linspace(0.0, 1.0, steps)
    controls = torch.zeros((3, steps, 3), dtype=torch.float32)
    controls[0, :, 0] = 0.75
    controls[0, :, 2] = 0.035
    controls[1, :, 0] = 0.25
    controls[1, :, 1] = 0.12 * torch.sin(time * 4.0 * torch.pi)
    controls[1, :, 2] = 0.05
    controls[2, :, 0] = 0.50
    controls[2, :, 2] = -0.025
    return controls


def render(output: Path, json_output: Path | None, steps: int) -> None:
    controls = build_controls(steps)
    agent_type = torch.tensor([0, 1, 2], dtype=torch.long)
    agent_length = torch.tensor([4.8, 0.8, 1.8], dtype=torch.float32)
    starts = torch.tensor([[0.0, 0.0], [0.0, -4.0], [0.0, 4.0]])
    positions, headings = decode_control_sequence(
        controls,
        agent_type,
        agent_length=agent_length,
        current_pos=starts,
        vehicle_no_slip_point_ratio=0.2289518863,
        cyclist_no_slip_point_ratio=0.0495847873,
    )
    positions_np = positions.detach().cpu().numpy()

    canvas = np.full((640, 1040, 3), 248, dtype=np.uint8)
    cv2.putText(
        canvas,
        "Flow-ERD agent-type-aware control decoding",
        (42, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    all_points = np.concatenate([starts.numpy()[:, None, :], positions_np], axis=1)
    minimum = all_points.min(axis=(0, 1))
    maximum = all_points.max(axis=(0, 1))
    span = np.maximum(maximum - minimum, 1.0)
    scale = min(900.0 / span[0], 470.0 / span[1])

    def project(point: np.ndarray) -> tuple[int, int]:
        centered = (point - minimum) * scale
        return int(70 + centered[0]), int(570 - centered[1])

    for index, (name, color) in enumerate(zip(NAMES, COLORS)):
        path = np.concatenate(
            [starts.numpy()[index : index + 1], positions_np[index]], axis=0
        )
        pixels = np.array([project(point) for point in path], dtype=np.int32)
        cv2.polylines(canvas, [pixels], False, color, 4, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pixels[0]), 7, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pixels[-1]), 9, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            name,
            (tuple(pixels[-1])[0] + 10, tuple(pixels[-1])[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError(f"failed to write image: {output}")

    if json_output is not None:
        payload = {
            name: {
                "positions": positions[index].tolist(),
                "headings": headings[index].tolist(),
            }
            for index, name in enumerate(NAMES)
        }
        json_output.parent.mkdir(parents=True, exist_ok=True)
        json_output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"OK demo={output.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/afm_control_demo.png")
    )
    parser.add_argument(
        "--json-output", type=Path, default=Path("outputs/afm_control_demo.json")
    )
    parser.add_argument("--steps", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    render(args.output, args.json_output, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
