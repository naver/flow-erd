# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Rendering-only vertical geometry for the ego-view video."""

ROAD_SURFACE_Z_OFFSET_M = 0.02
CAR_WHEEL_RADIUS_RATIO = 0.18
CAR_BODY_BOTTOM_RATIO = 0.30
DRIVER_EYE_HEIGHT_RATIO = 0.90
DRIVER_EYE_HEIGHT_MIN_M = 1.30
DRIVER_EYE_HEIGHT_MAX_M = 2.20


def road_surface_z(ego_center_z: float, ego_height: float) -> float:
    """Return the shared visible road plane without changing simulation data."""
    return float(ego_center_z - ego_height / 2.0 + ROAD_SURFACE_Z_OFFSET_M)


def vehicle_center_z(road_z: float, vehicle_height: float) -> float:
    """Place the rendered vehicle box exactly on the visible road plane."""
    return float(road_z + vehicle_height / 2.0)


def car_wheel_radius(vehicle_height: float) -> float:
    return float(CAR_WHEEL_RADIUS_RATIO * vehicle_height)


def car_wheel_center_z(road_z: float, vehicle_height: float) -> float:
    """Place the rendered wheel so its lowest point equals ``road_z``."""
    return float(road_z + car_wheel_radius(vehicle_height))


def driver_eye_z(road_z: float, ego_height: float) -> float:
    """Return a ground-relative driver viewpoint robust to unusual box sizes."""
    eye_height = min(
        max(DRIVER_EYE_HEIGHT_RATIO * ego_height, DRIVER_EYE_HEIGHT_MIN_M),
        DRIVER_EYE_HEIGHT_MAX_M,
    )
    return float(road_z + eye_height)
