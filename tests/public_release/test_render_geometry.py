# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

import math
from pathlib import Path
from runpy import run_path

GEOMETRY = run_path(Path("src/waymo/render_geometry.py"))
CAR_BODY_BOTTOM_RATIO = GEOMETRY["CAR_BODY_BOTTOM_RATIO"]
ROAD_SURFACE_Z_OFFSET_M = GEOMETRY["ROAD_SURFACE_Z_OFFSET_M"]
car_wheel_center_z = GEOMETRY["car_wheel_center_z"]
car_wheel_radius = GEOMETRY["car_wheel_radius"]
driver_eye_z = GEOMETRY["driver_eye_z"]
road_surface_z = GEOMETRY["road_surface_z"]
vehicle_center_z = GEOMETRY["vehicle_center_z"]


def test_rendered_vehicle_and_wheels_share_the_visible_road_plane() -> None:
    road_z = road_surface_z(ego_center_z=2.0, ego_height=1.6)
    assert math.isclose(road_z, 1.2 + ROAD_SURFACE_Z_OFFSET_M, abs_tol=1e-12)

    for height in (1.2, 1.6, 2.4, 3.5):
        center_z = vehicle_center_z(road_z, height)
        radius = car_wheel_radius(height)
        wheel_z = car_wheel_center_z(road_z, height)
        assert math.isclose(center_z - height / 2.0, road_z, abs_tol=1e-12)
        assert math.isclose(wheel_z - radius, road_z, abs_tol=1e-12)


def test_driver_eye_height_is_ground_relative_and_bounded() -> None:
    road_z = 4.0
    assert math.isclose(driver_eye_z(road_z, 0.5), road_z + 1.3)
    assert math.isclose(driver_eye_z(road_z, 2.0), road_z + 1.8)
    assert math.isclose(driver_eye_z(road_z, 4.0), road_z + 2.2)


def test_vehicle_body_exposes_the_lower_wheel_profile() -> None:
    assert math.isclose(CAR_BODY_BOTTOM_RATIO, 0.30)
