# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
# SPDX-License-Identifier: CC-BY-NC-SA-4.0

"""Dark-realistic BEV + ego-view 3D evaluation video renderer.

The public evaluation path produces one video per rollout. The generated BEV
fills the 16:9 frame and the perspective ego camera floats as a small rounded
dashcam card in the bottom-left corner.

Panel contents:
  * ego view : perspective "simulator camera" view from the ego (SDC) agent,
               map polylines and traffic lights drawn in the BEV visual style,
               agents rendered as 3D cuboids (WOMD box sizes incl. height),
               color-coded by object type (vehicle / pedestrian / cyclist).
  * BEV      : the original top-down rendering from VisWaymo, with the ego
               camera field-of-view wedge overlaid so viewers can connect
               the two views.

The WOMD scenario is 10 Hz (11 history + 80 future steps). Frames are
temporally interpolated by ``time_upsample`` (default 2 -> 20 Hz) and saved at
20 fps, so playback is real time: 1.1 s observation + 8.0 s rollout.

Everything is drawn with numpy + OpenCV only (no OpenGL), so it runs headless.
"""

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from waymo_open_dataset.protos import scenario_pb2, sim_agents_submission_pb2

from src.waymo.render_geometry import (
    CAR_BODY_BOTTOM_RATIO,
    car_wheel_center_z,
    car_wheel_radius,
    driver_eye_z,
    road_surface_z,
    vehicle_center_z,
)
from src.waymo.visualization import (
    COLOR_ALUMINIUM_0,
    COLOR_BLACK,
    COLOR_CHAMELEON,
    COLOR_CYAN,
    COLOR_ORANGE,
    COLOR_SKY_BLUE_0,
    VisWaymo,
    _read_single_record_tfrecord,
    get_map_features,
    get_traffic_light_features,
    open_ffmpeg_mp4_writer,
    save_images_to_mp4,
)

# WOMD object_type: VEHICLE=1, PEDESTRIAN=2, CYCLIST=3
AGENT_TYPE_COLOR = {
    1: COLOR_SKY_BLUE_0,  # vehicle
    2: COLOR_CHAMELEON,  # pedestrian
    3: COLOR_ORANGE,  # cyclist
}
AGENT_TYPE_COLOR_DEFAULT = COLOR_ALUMINIUM_0

# ---------------------------------------------------------------------- #
# realistic street palette (default): daylight asphalt world
# ---------------------------------------------------------------------- #
# lane_style indices follow vis_waymo: FREEWAY, SURFACE_STREET, STOP_SIGN,
# BIKE_LANE, ROAD_EDGE_BOUNDARY, ROAD_EDGE_MEDIAN, BROKEN, SOLID_SINGLE,
# DOUBLE, CROSSWALK, SPEED_BUMP, DRIVEWAY
# amber is reserved for the yellow direction-dividing lines (types 12/13);
# everything that used to be yellow-ish now stays in asphalt/concrete tones.
REALISTIC_LANE_STYLE_EGO = [
    ((78, 81, 85), 4),  # freeway centerline: faint worn track on asphalt
    ((78, 81, 85), 4),  # surface street centerline
    ((84, 86, 90), 4),  # stop-sign lane: plain asphalt track
    ((85, 128, 88), 5),  # bike lane: painted green strip
    ((168, 168, 163), 4),  # road edge boundary: concrete curb
    ((150, 148, 140), 4),  # road edge median
    ((228, 231, 234), 2),  # broken line: white paint
    ((228, 231, 234), 2),  # solid single: white paint
    ((232, 235, 238), 3),  # double line (white)
    ((208, 211, 214), 4),  # crosswalk (hidden: drawn as zebra stripes)
    ((152, 144, 130), 4),  # speed bump: worn concrete patch
    ((96, 99, 103), 4),  # driveway: lighter asphalt
    ((236, 168, 44), 3),  # BROKEN_YELLOW: amber center line
    ((236, 168, 44), 3),  # SOLID_YELLOW: amber center line
]
REALISTIC_LANE_STYLE_BEV = [
    ((96, 99, 104), 6),  # freeway centerline (visible on dark asphalt map)
    ((96, 99, 104), 6),  # surface street centerline
    ((100, 103, 108), 6),  # stop-sign lane
    ((88, 132, 90), 6),  # bike lane
    ((172, 172, 166), 4),  # road edge boundary
    ((150, 148, 140), 4),  # road edge median
    ((224, 227, 230), 2),  # broken line
    ((224, 227, 230), 2),  # solid single
    ((228, 231, 234), 2),  # double line (white)
    ((50, 52, 55), 1),  # crosswalk: hidden (canvas color), zebra drawn instead
    ((50, 52, 55), 1),  # speed bump: hidden (canvas color), stripes drawn instead
    ((84, 87, 91), 4),  # driveway
    ((230, 162, 46), 2),  # BROKEN_YELLOW: amber center line
    ((230, 162, 46), 2),  # SOLID_YELLOW: amber center line
]
REALISTIC_TL_STYLE = [
    (150, 152, 154),  # unknown: dead lamp gray
    (226, 62, 52),  # stop: signal red
    (238, 190, 62),  # caution: amber
    (78, 190, 100),  # go: signal green
    (238, 190, 62),  # flashing: amber
]
BEV_CANVAS_COLOR = (50, 52, 55)  # asphalt-toned BEV background
BEV_CANVAS_COLOR_NIGHT = (22, 24, 28)  # darker asphalt for the night theme

# ---------------------------------------------------------------------- #
# roadway vs walkable-ground separation
# ---------------------------------------------------------------------- #
# WOMD has no explicit sidewalk polygons, so the split is: the drivable
# corridor (stroked along lane centerlines) gets the "road" tone and every
# other ground pixel keeps the "sidewalk"/off-road tone. Per style the road
# reads slightly lighter than its surroundings, like a lit roadway at dusk.
# half stroke width in meters per lane type (full lane ~= 2 * half width)
ROAD_SURFACE_HALF_W = {
    0: 2.4,  # freeway
    1: 2.4,  # surface street
    2: 2.4,  # stop-sign lane
    3: 1.6,  # bike lane
    11: 3.0,  # driveway
}
SURFACE_STYLE = {
    # style: {bev_road, bev_sidewalk, ego_road, ego_ground(top, bottom)}
    "dark_realistic": {
        "bev_road": (66, 68, 72),  # lit asphalt
        "bev_sidewalk": (45, 46, 44),  # darker warm concrete surround
        "ego_road": (95, 97, 101),  # daylight asphalt
        "ego_ground": ((168, 165, 154), (104, 102, 95)),  # warm concrete
    },
    "night": {
        "bev_road": (42, 45, 54),  # asphalt under street light
        "bev_sidewalk": (15, 16, 20),  # unlit surround
        "ego_road": (58, 62, 74),  # street-lit roadway, clearly lifted
        "ego_ground": ((34, 37, 46), (13, 14, 18)),  # unlit dark surround
    },
    "dark": {
        "bev_road": (36, 38, 50),  # slate roadway for the neon palette
        "bev_sidewalk": (8, 8, 12),  # near-black surround
        "ego_road": (44, 48, 66),  # glowing slate so the corridor reads
        "ego_ground": ((22, 20, 34), (4, 4, 6)),  # near-black indigo ground
    },
}


def road_corridor_quads(
    mp_xyz: List[np.ndarray],
    mp_type: np.ndarray,
    step_m: float = 8.0,
    overlap_m: float = 0.8,
) -> List[np.ndarray]:
    """World-space ground quads ([4, 3] each) covering the drivable corridor.

    Lane centerlines are resampled to ``step_m`` and stroked into slightly
    overlapping rectangles (``overlap_m`` per end hides the AA seams between
    consecutive quads). Strokes of neighbouring lanes merge into one surface.
    """
    quads: List[np.ndarray] = []
    for i, _type in enumerate(mp_type):
        half_w = ROAD_SURFACE_HALF_W.get(int(_type))
        if half_w is None:
            continue
        pts = mp_xyz[i].astype(np.float64)
        if pts.shape[0] < 2:
            continue
        seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=-1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(arc[-1])
        if total < 1e-3:
            continue
        n_samp = max(2, int(np.ceil(total / step_m)) + 1)
        s = np.linspace(0.0, total, n_samp)
        samp = np.stack([np.interp(s, arc, pts[:, k]) for k in range(3)], axis=-1)
        for j in range(n_samp - 1):
            p0, p1 = samp[j], samp[j + 1]
            d = p1[:2] - p0[:2]
            norm = float(np.linalg.norm(d))
            if norm < 1e-6:
                continue
            fwd = np.array([d[0] / norm, d[1] / norm, 0.0])
            perp = np.array([-fwd[1], fwd[0], 0.0]) * half_w
            a = p0 - fwd * overlap_m
            b = p1 + fwd * overlap_m
            quads.append(np.stack([a - perp, a + perp, b + perp, b - perp]))
    return quads

# real traffic paint mix: mostly white/black/silver/gray plus a few colors
VEHICLE_PAINTS = [
    (232, 232, 230),  # white
    (232, 232, 230),  # white (weighted)
    (38, 40, 43),  # black
    (188, 191, 194),  # silver
    (188, 191, 194),  # silver (weighted)
    (124, 127, 131),  # gray
    (54, 74, 112),  # dark blue
    (126, 42, 40),  # dark red
    (206, 196, 176),  # beige
]
PEDESTRIAN_CLOTHES = [
    (52, 62, 92),  # navy
    (132, 52, 52),  # dark red
    (92, 102, 62),  # olive
    (64, 66, 70),  # charcoal
    (64, 112, 112),  # teal
    (118, 88, 62),  # brown
    (150, 152, 156),  # light gray
]
CYCLIST_CLOTHES = [
    (222, 122, 44),  # hi-vis orange
    (152, 192, 62),  # lime
    (182, 62, 52),  # red
    (72, 112, 190),  # blue
]
SKIN_COLOR = (222, 188, 158)
GLASS_COLOR = (96, 112, 128)  # tinted car glass
INTENT_LINE_COLOR = (245, 190, 216)  # non-ego 2 s intent lines (soft pale pink)


ZEBRA_COLOR = (212, 215, 218)  # crosswalk paint
BUMP_COLOR = (206, 168, 58)  # speed bump: yellow warning paint


def _polygon_features(map_features, kind: str) -> List[np.ndarray]:
    """Polygon features ([n_pts, 3] each) of one kind from the scenario proto."""
    polys = []
    for mf in map_features:
        if mf.WhichOneof("feature_data") == kind:
            pts = np.array([[p.x, p.y, p.z] for p in getattr(mf, kind).polygon])
            if pts.shape[0] >= 3:
                polys.append(pts)
    return polys


def get_crosswalk_polygons(map_features) -> List[np.ndarray]:
    return _polygon_features(map_features, "crosswalk")


def get_speed_bump_polygons(map_features) -> List[np.ndarray]:
    return _polygon_features(map_features, "speed_bump")


def zebra_stripe_quads(
    polygon: np.ndarray, period_m: float = 1.0, duty: float = 0.46
) -> List[np.ndarray]:
    """Split a (roughly rectangular) crosswalk polygon into zebra stripes.

    Bars run parallel to the short axis (the driving direction) and repeat
    along the long axis (the walking span), like real crosswalk paint.
    Returns a list of [4, 3] quads.
    """
    idx = np.linspace(0, polygon.shape[0], 4, endpoint=False, dtype=int)
    q = polygon[idx]
    e1 = q[1] - q[0]
    e2 = q[3] - q[0]
    if np.linalg.norm(e1[:2]) >= np.linalg.norm(e2[:2]):
        axis_a, axis_b = e1, e2
    else:
        axis_a, axis_b = e2, e1
    span = float(np.linalg.norm(axis_a[:2]))
    n = max(2, int(round(span / period_m)))
    pad = (1.0 - duty) / 2.0
    quads = []
    for i in range(n):
        t0 = (i + pad) / n
        t1 = (i + pad + duty) / n
        quads.append(
            np.stack(
                [
                    q[0] + axis_a * t0,
                    q[0] + axis_a * t0 + axis_b,
                    q[0] + axis_a * t1 + axis_b,
                    q[0] + axis_a * t1,
                ]
            )
        )
    return quads


def _pick(palette: List[Tuple[int, int, int]], agent_id: int) -> Tuple[int, int, int]:
    return palette[(int(agent_id) * 2654435761) % len(palette)]


def agent_render_colors(
    ag_id: np.ndarray, ag_type: np.ndarray, realistic: bool = True
) -> np.ndarray:
    """Per-agent body colors: realistic per-id paint/clothes, or type colors."""
    colors = []
    for aid, t in zip(ag_id, ag_type):
        t = int(t)
        if not realistic:
            colors.append(AGENT_TYPE_COLOR.get(t, AGENT_TYPE_COLOR_DEFAULT))
        elif t == 1:
            colors.append(_pick(VEHICLE_PAINTS, aid))
        elif t == 2:
            colors.append(_pick(PEDESTRIAN_CLOTHES, aid))
        elif t == 3:
            colors.append(_pick(CYCLIST_CLOTHES, aid))
        else:
            colors.append(AGENT_TYPE_COLOR_DEFAULT)
    return np.array(colors, dtype=np.uint8)

# Directional shading shared by every 3D piece: faces pointing up are
# brightest, forward-facing ones slightly lit, rear faces darkest. The
# brighter front doubles as a heading cue.
def _shade_from_normal(normal: np.ndarray, fwd: np.ndarray, up: np.ndarray) -> float:
    n = normal / max(float(np.linalg.norm(normal)), 1e-9)
    nx = float(np.dot(n, fwd))
    nz = float(np.dot(n, up))
    return float(np.clip(0.72 + 0.23 * nx + 0.28 * max(nz, 0.0), 0.45, 1.0))


# Low-poly car mesh in unit space (x: length, y: width, z: height fractions,
# z=0 bottom .. z=1 roof). One consistent design for every vehicle; only the
# WOMD box size scales it. Pieces: 4 wheels + raised body slab + tapered cabin.
_CAR_BODY_UNIT = [
    # bottom quad (fl, fr, br, bl), then top quad
    (0.50, 0.50, CAR_BODY_BOTTOM_RATIO),
    (0.50, -0.50, CAR_BODY_BOTTOM_RATIO),
    (-0.50, -0.50, CAR_BODY_BOTTOM_RATIO),
    (-0.50, 0.50, CAR_BODY_BOTTOM_RATIO),
    (0.50, 0.50, 0.58), (0.50, -0.50, 0.58), (-0.50, -0.50, 0.58), (-0.50, 0.50, 0.58),
]
_CAR_CABIN_UNIT = [
    (0.30, 0.44, 0.58), (0.30, -0.44, 0.58), (-0.34, -0.44, 0.58), (-0.34, 0.44, 0.58),
    (0.10, 0.38, 1.00), (0.10, -0.38, 1.00), (-0.28, -0.38, 1.00), (-0.28, 0.38, 1.00),
]
# wheel placement (fractions): centres at +-x, +-y, radius/half-width, all
# shared by every vehicle so the design stays consistent.
_CAR_WHEEL_X = 0.30  # of length
_CAR_WHEEL_Y = 0.46  # of width
_CAR_WHEEL_HALF_WIDTH = 0.06  # of width
TIRE_COLOR = (42, 42, 48)


def get_agent_features_3d(
    scenario: scenario_pb2.Scenario, step_current: int
) -> Dict[str, np.ndarray]:
    """Like vis_waymo.get_agent_features, but keeps z and object_type.

    Only tracks valid at ``step_current`` are returned -- exactly the agent
    set the closed-loop rollout simulates (WOSAC convention).

    Returns dict with:
        valid: [n_ag, n_step] bool
        xyz:   [n_ag, n_step, 3]
        yaw:   [n_ag, n_step]
        size:  [n_ag, 3] (length, width, height)
        role:  [n_ag, 3] one-hot [sdc, interest, predict]
        type:  [n_ag] int (1=vehicle, 2=pedestrian, 3=cyclist)
        id:    [n_ag] int
    """
    sdc_track_index = scenario.sdc_track_index
    track_index_predict = [i.track_index for i in scenario.tracks_to_predict]
    object_id_interest = [i for i in scenario.objects_of_interest]

    valid, xyz, yaw, size, role, ag_type, ag_id = [], [], [], [], [], [], []
    for i, _track in enumerate(scenario.tracks):
        if not _track.states[step_current].valid:
            continue
        ag_id.append(_track.id)
        ag_type.append(int(_track.object_type))
        valid.append([s.valid for s in _track.states])
        xyz.append([[s.center_x, s.center_y, s.center_z] for s in _track.states])
        yaw.append([s.heading for s in _track.states])
        size.append(
            [
                _track.states[step_current].length,
                _track.states[step_current].width,
                _track.states[step_current].height,
            ]
        )
        role.append(
            [
                i == sdc_track_index,
                _track.id in object_id_interest,
                i in track_index_predict,
            ]
        )

    return {
        "valid": np.array(valid, dtype=bool),
        "xyz": np.array(xyz, dtype=np.float64),
        "yaw": np.array(yaw, dtype=np.float64),
        "size": np.array(size, dtype=np.float64),
        "role": np.array(role, dtype=bool),
        "type": np.array(ag_type, dtype=np.int64),
        "id": np.array(ag_id, dtype=np.int64),
    }


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 with edge padding (pure numpy)."""
    if window <= 1:
        return values
    squeeze = values.ndim == 1
    arr = values[:, None] if squeeze else values
    pad_lo = window // 2
    pad_hi = window - 1 - pad_lo
    padded = np.concatenate(
        [np.repeat(arr[:1], pad_lo, axis=0), arr, np.repeat(arr[-1:], pad_hi, axis=0)],
        axis=0,
    )
    kernel = np.ones(window) / window
    out = np.stack(
        [np.convolve(padded[:, c], kernel, mode="valid") for c in range(arr.shape[1])],
        axis=-1,
    )
    return out[:, 0] if squeeze else out


def _fill_invalid_steps(
    valid: np.ndarray, xyz: np.ndarray, yaw: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fill invalid steps of a single-agent track with the nearest valid pose.

    Keeps the ego camera from jumping to the origin if the SDC track has a
    (rare) invalid history step.
    """
    if valid.all():
        return xyz, yaw
    xyz = xyz.copy()
    yaw = yaw.copy()
    valid_idx = np.where(valid)[0]
    for t in np.where(~valid)[0]:
        nearest = valid_idx[np.argmin(np.abs(valid_idx - t))]
        xyz[t] = xyz[nearest]
        yaw[t] = yaw[nearest]
    return xyz, yaw


def _upsample_sequence(
    valid: np.ndarray,  # [n_ag, n_step]
    xyz: np.ndarray,  # [n_ag, n_step, 3]
    yaw: np.ndarray,  # [n_ag, n_step]
    factor: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear pose interpolation to ``factor`` x frame rate (yaw shortest-arc)."""
    if factor <= 1:
        return valid, xyz, yaw
    n_ag, n_step = valid.shape
    n_out = (n_step - 1) * factor + 1
    v_out = np.zeros((n_ag, n_out), dtype=bool)
    x_out = np.zeros((n_ag, n_out, 3), dtype=xyz.dtype)
    y_out = np.zeros((n_ag, n_out), dtype=yaw.dtype)
    for k in range(n_out):
        s0, r = divmod(k, factor)
        if r == 0:
            v_out[:, k] = valid[:, s0]
            x_out[:, k] = xyz[:, s0]
            y_out[:, k] = yaw[:, s0]
        else:
            a = r / factor
            s1 = s0 + 1
            both = valid[:, s0] & valid[:, s1]
            v_out[:, k] = both
            x_out[:, k] = xyz[:, s0] * (1.0 - a) + xyz[:, s1] * a
            dyaw = np.arctan2(
                np.sin(yaw[:, s1] - yaw[:, s0]), np.cos(yaw[:, s1] - yaw[:, s0])
            )
            y_out[:, k] = yaw[:, s0] + a * dyaw
    return v_out, x_out, y_out


class EgoPerspectiveRenderer:
    """Pinhole-camera painter's-algorithm renderer for the ego front view."""

    def __init__(
        self,
        mp_xyz: List[np.ndarray],
        mp_type: np.ndarray,
        mp_id: np.ndarray,
        lane_style: List[Tuple[Tuple[int, int, int], int]],
        tl_style: List[Tuple[int, int, int]],
        width: int = 960,
        height: int = 1080,
        hfov_deg: float = 88.0,
        pitch_deg: float = 6.0,
        near_m: float = 0.35,
        far_m: float = 160.0,
        fog_length_m: float = 110.0,
        realistic: bool = True,
        night: bool = False,
        zebra_polys: List[np.ndarray] | None = None,
        bump_polys: List[np.ndarray] | None = None,
        flatten_ground: bool = True,
        road_quads: List[np.ndarray] | None = None,
        road_color: Tuple[int, int, int] | None = None,
        ground_gradient: Tuple[Tuple[int, int, int], Tuple[int, int, int]] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        self.fy = self.fx
        self.pitch = np.deg2rad(pitch_deg)
        self.near = near_m
        self.far = far_m
        self.fog_length = fog_length_m
        self.hfov = np.deg2rad(hfov_deg)

        self.mp_xyz = [arr.astype(np.float64) for arr in mp_xyz]
        self.mp_type = mp_type
        self.mp_id = mp_id
        self.lane_style = lane_style
        self.tl_style = tl_style
        self.realistic = realistic
        self.night = night  # dark-sky variant of the realistic look
        # Render the whole world on the ego's ground plane. The backdrop is a
        # flat-world horizon, so using raw map z paints crests/overpasses and
        # z-noise as streaks floating in the sky; flattening (like the BEV
        # does) keeps every road glued to the visible ground.
        self.flatten_ground = flatten_ground
        self._road_z = 0.0  # shared visible road plane, set per frame
        # Drivable corridor surface painted under all lane markings; the
        # background gradient then reads as sidewalk or off-road ground.
        self.road_quads = road_quads or []
        self.road_color = road_color
        self.ground_gradient = ground_gradient
        self._road_centers = (
            np.stack([q.mean(axis=0) for q in self.road_quads])
            if self.road_quads
            else None
        )
        # pre-built stripe quads: white zebra crosswalks, yellow speed bumps
        self.zebra_quads: List[np.ndarray] = []
        self.bump_quads: List[np.ndarray] = []
        if realistic and zebra_polys:
            for poly in zebra_polys:
                self.zebra_quads.extend(zebra_stripe_quads(poly))
        if realistic and bump_polys:
            for poly in bump_polys:
                self.bump_quads.extend(
                    zebra_stripe_quads(poly, period_m=0.7, duty=0.5)
                )

        # sky / ground gradient backdrop (computed once)
        self.background = self._build_background()
        self.vignette = self._build_vignette()

    # ------------------------------------------------------------------ #
    # backdrop
    # ------------------------------------------------------------------ #
    def _horizon_row(self) -> int:
        return int(round(self.cy - self.fy * np.tan(self.pitch)))

    def _build_background(self) -> np.ndarray:
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        horizon = np.clip(self._horizon_row(), 1, self.height - 1)
        if self.realistic and self.night:
            # night: deep navy sky, dark asphalt kept above pure black so the
            # white/yellow paint and lit signals pop against it
            top = np.array([9, 11, 22], dtype=np.float64)
            low = np.array([30, 35, 52], dtype=np.float64)
            g_top = np.array([40, 42, 47], dtype=np.float64)
            g_bot = np.array([15, 16, 19], dtype=np.float64)
        elif self.realistic:
            # daylight: soft blue sky hazing out at the horizon,
            # asphalt ground fading light (far) -> dark (near)
            top = np.array([108, 148, 196], dtype=np.float64)
            low = np.array([206, 216, 226], dtype=np.float64)
            g_top = np.array([150, 153, 157], dtype=np.float64)
            g_bot = np.array([80, 82, 86], dtype=np.float64)
        else:
            # stylized dusk: deep navy sky over a near-black ground
            top = np.array([10, 12, 24], dtype=np.float64)
            low = np.array([46, 52, 74], dtype=np.float64)
            g_top = np.array([26, 27, 30], dtype=np.float64)
            g_bot = np.array([4, 4, 5], dtype=np.float64)
        if self.ground_gradient is not None:
            # ground reads as sidewalk/off-road; the roadway is painted on top
            g_top = np.asarray(self.ground_gradient[0], dtype=np.float64)
            g_bot = np.asarray(self.ground_gradient[1], dtype=np.float64)
        t = (np.arange(horizon) / max(1, horizon - 1))[:, None]
        img[:horizon] = np.clip(top[None] * (1 - t) + low[None] * t, 0, 255).astype(
            np.uint8
        )[:, None, :]
        n_g = self.height - horizon
        t = (np.arange(n_g) / max(1, n_g - 1))[:, None]
        img[horizon:] = np.clip(g_top[None] * (1 - t) + g_bot[None] * t, 0, 255).astype(
            np.uint8
        )[:, None, :]
        if self.realistic:
            # subtle static grain so the asphalt reads as a surface
            rng = np.random.default_rng(7)
            noise = rng.normal(0.0, 2.6, size=(n_g, self.width, 1))
            ground = img[horizon:].astype(np.float64) + noise
            img[horizon:] = np.clip(ground, 0, 255).astype(np.uint8)
        return img

    def _build_vignette(self) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        r = np.sqrt(
            ((xx - self.cx) / self.width) ** 2 + ((yy - self.cy) / self.height) ** 2
        )
        return np.clip(1.05 - 0.35 * r**2, 0.8, 1.0)[..., None]

    # ------------------------------------------------------------------ #
    # camera math
    # ------------------------------------------------------------------ #
    def _world_to_cam(
        self, points: np.ndarray, cam_pos: np.ndarray, cam_yaw: float
    ) -> np.ndarray:
        """points [..., 3] world -> [..., 3] camera (x=right, y=down, z=depth)."""
        rel = points - cam_pos
        c, s = np.cos(cam_yaw), np.sin(cam_yaw)
        x1 = rel[..., 0] * c + rel[..., 1] * s  # forward
        y1 = -rel[..., 0] * s + rel[..., 1] * c  # left
        z1 = rel[..., 2]  # up
        ct, st = np.cos(self.pitch), np.sin(self.pitch)
        depth = x1 * ct - z1 * st
        down = -(x1 * st + z1 * ct)
        right = -y1
        return np.stack([right, down, depth], axis=-1)

    def _project(self, cam_pts: np.ndarray) -> np.ndarray:
        z = np.maximum(cam_pts[..., 2], 1e-6)
        u = self.cx + self.fx * cam_pts[..., 0] / z
        v = self.cy + self.fy * cam_pts[..., 1] / z
        return np.stack([u, v], axis=-1)

    def _fog(self, color: Sequence[int], depth: float, bg: np.ndarray) -> Tuple[int, ...]:
        f = float(np.exp(-max(depth, 0.0) / self.fog_length))
        c = np.asarray(color, dtype=np.float64) * f + bg * (1.0 - f)
        return tuple(int(v) for v in np.clip(c, 0, 255))

    def _ground_bg(self) -> np.ndarray:
        # representative ground color used as fog target
        row = min(self.height - 1, self._horizon_row() + 40)
        return self.background[max(row, 0), self.width // 2].astype(np.float64)

    def _flat(self, pts_world: np.ndarray, z_offset: float = 0.0) -> np.ndarray:
        """Project points onto the ego ground plane when flattening is on."""
        if not self.flatten_ground:
            return pts_world
        out = pts_world.copy()
        out[..., 2] = self._road_z + z_offset
        return out

    def _clip_runs_near(self, cam: np.ndarray) -> List[np.ndarray]:
        """Split a camera-space polyline into runs in front of the near plane.

        Segments crossing the plane are interpolated at z == near, so lines
        extend all the way to the frame edge instead of vanishing early.
        """
        runs: List[np.ndarray] = []
        cur: List[np.ndarray] = []
        near = self.near
        n = cam.shape[0]
        for i in range(n - 1):
            p0, p1 = cam[i], cam[i + 1]
            in0, in1 = p0[2] > near, p1[2] > near
            if in0 and not cur:
                cur.append(p0)
            if in0 and in1:
                cur.append(p1)
            elif in0 and not in1:
                t = (near - p0[2]) / (p1[2] - p0[2])
                cur.append(p0 + t * (p1 - p0))
                runs.append(np.array(cur))
                cur = []
            elif not in0 and in1:
                t = (near - p0[2]) / (p1[2] - p0[2])
                cur = [p0 + t * (p1 - p0), p1]
        if len(cur) >= 2:
            runs.append(np.array(cur))
        return runs

    def _clip_poly_near(self, poly: np.ndarray) -> np.ndarray | None:
        """Sutherland-Hodgman clip of a planar polygon against z > near."""
        out: List[np.ndarray] = []
        m = poly.shape[0]
        for i in range(m):
            cur, nxt = poly[i], poly[(i + 1) % m]
            cin, nin = cur[2] > self.near, nxt[2] > self.near
            if cin:
                out.append(cur)
            if cin != nin:
                t = (self.near - cur[2]) / (nxt[2] - cur[2])
                out.append(cur + t * (nxt - cur))
        if len(out) < 3:
            return None
        return np.array(out)

    # ------------------------------------------------------------------ #
    # polylines
    # ------------------------------------------------------------------ #
    def _draw_polyline_3d(
        self,
        img: np.ndarray,
        pts_world: np.ndarray,
        color: Sequence[int],
        bev_thickness_px: float,
        bg: np.ndarray,
        chunk: int = 6,
        thickness_scale: float = 0.05,
        max_thickness: int = 10,
    ) -> None:
        pts_world = self._flat(pts_world)
        cam = self._world_to_cam(pts_world, self._cam_pos, self._cam_yaw)
        if cam.shape[0] < 2 or not (cam[:, 2] > self.near).any():
            return
        if (cam[:, 2] > self.far).all():
            return  # entirely beyond the fog wall
        # carry world z through clipping so overpass segments can be culled
        cam_aug = np.concatenate([cam, pts_world[:, 2:3]], axis=-1)
        for run in self._clip_runs_near(cam_aug):
            # sub-chunk the run so distance fade / thickness stay local
            for c0 in range(0, run.shape[0] - 1, chunk):
                seg = run[c0 : c0 + chunk + 1]
                if seg.shape[0] < 2:
                    continue
                depth = float(seg[:, 2].mean())
                if depth > self.far:
                    continue
                # roads on an overpass well above the ego's plane would render
                # as floating streaks across the sky; skip them. The allowance
                # grows with distance so genuine uphill grades stay visible.
                dz = float(seg[:, 3].mean()) - float(self._cam_pos[2])
                if dz > 1.2 + 0.04 * depth:
                    continue
                px = self._project(seg[:, :3])
                if (
                    (px[:, 0] < -200).all()
                    or (px[:, 0] > self.width + 200).all()
                    or (px[:, 1] < -200).all()
                    or (px[:, 1] > self.height + 200).all()
                ):
                    continue
                # BEV thickness is px at 10 px/m -> metres = px/10
                thick_m = bev_thickness_px / 10.0
                t_px = int(
                    np.clip(
                        self.fx * thick_m / max(depth, 1.0)
                        + thickness_scale * bev_thickness_px,
                        1,
                        max_thickness,
                    )
                )
                cv2.polylines(
                    img,
                    [np.round(px).astype(np.int32)],
                    isClosed=False,
                    color=self._fog(color, depth, bg),
                    thickness=t_px,
                    lineType=cv2.LINE_AA,
                )

    # ------------------------------------------------------------------ #
    # cuboids
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cuboid_corners(
        pos: np.ndarray, yaw: float, size: np.ndarray
    ) -> np.ndarray:
        """8 corners [8, 3]; order: bottom 4 (fl, fr, br, bl), then top 4."""
        length, width, height = size
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        hl, hw, hh = length / 2.0, width / 2.0, height / 2.0
        base = []
        for dz in (-hh, hh):
            base.append(pos + fwd * hl + left * hw + up * dz)  # front-left
            base.append(pos + fwd * hl - left * hw + up * dz)  # front-right
            base.append(pos - fwd * hl - left * hw + up * dz)  # back-right
            base.append(pos - fwd * hl + left * hw + up * dz)  # back-left
        return np.array(base)

    # faces as corner indices (bottom: 0..3, top: 4..7)
    _FACES = {
        "top": [4, 5, 6, 7],
        "bottom": [0, 1, 2, 3],
        "front": [0, 1, 5, 4],
        "back": [3, 2, 6, 7],
        "left": [0, 3, 7, 4],
        "right": [1, 2, 6, 5],
    }

    def _draw_piece(
        self,
        img: np.ndarray,
        verts: np.ndarray,  # [n, 3] world vertices of ONE convex piece
        faces: List[List[int]],
        color: Sequence[int],
        bg: np.ndarray,
        fwd: np.ndarray,
        up: np.ndarray,
        face_tints: List[float] | None = None,
        face_colors: List[Sequence[int] | None] | None = None,
    ) -> None:
        """Draw one convex piece with back-face culling + near-plane clip."""
        cam = self._world_to_cam(verts, self._cam_pos, self._cam_yaw)
        if not (cam[:, 2] > self.near).any():
            return  # fully behind the camera
        depth = float(np.clip(cam[:, 2].mean(), self.near, None))
        if float(cam[:, 2].min()) > self.far:
            return
        px_all = self._project(np.clip(cam, [-1e9, -1e9, self.near], None))
        if (
            (px_all[:, 0] < -300).all()
            or (px_all[:, 0] > self.width + 300).all()
            or (px_all[:, 1] < -300).all()
            or (px_all[:, 1] > self.height + 300).all()
        ):
            return
        # tiny on screen -> skip the (relatively heavy) per-face edge lines
        span = max(float(np.ptp(px_all[:, 0])), float(np.ptp(px_all[:, 1])))
        draw_edges = span > 7.0

        cam_pos_world = np.asarray(self._cam_pos, dtype=np.float64)
        centroid = verts.mean(axis=0)

        # back-face culling keeps only visible faces of the convex piece;
        # those never overlap each other, and near-plane clipping handles
        # agents passing right beside the camera.
        visible = []
        for f_idx, idxs in enumerate(faces):
            face_pts = verts[idxs]
            v1 = face_pts[1] - face_pts[0]
            v2 = face_pts[-1] - face_pts[0]
            normal = np.cross(v1, v2)
            centre = face_pts.mean(axis=0)
            if np.dot(normal, centre - centroid) < 0:  # make normal outward
                normal = -normal
            if np.dot(normal, centre - cam_pos_world) >= 0:
                continue  # facing away
            face_cam = cam[idxs]
            visible.append((f_idx, face_cam, float(face_cam[:, 2].mean()), normal))

        visible.sort(key=lambda item: -item[2])  # far faces first
        base = np.asarray(color, dtype=np.float64)
        for f_idx, face_cam, _face_depth, normal in visible:
            clipped = self._clip_poly_near(face_cam)
            if clipped is None:
                continue
            poly = np.round(self._project(clipped)).astype(np.int32)
            shade = _shade_from_normal(normal, fwd, up)
            if face_tints is not None:
                shade *= face_tints[f_idx]
            face_base = base
            if face_colors is not None and face_colors[f_idx] is not None:
                face_base = np.asarray(face_colors[f_idx], dtype=np.float64)
            fill = self._fog(np.clip(face_base * shade, 0, 255), depth, bg)
            cv2.fillConvexPoly(img, poly, fill, lineType=cv2.LINE_AA)
            if draw_edges:
                edge = self._fog(np.clip(base * 0.28, 0, 255), depth, bg)
                cv2.polylines(
                    img,
                    [poly],
                    isClosed=True,
                    color=edge,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

    def _draw_prism(
        self,
        img: np.ndarray,
        verts: np.ndarray,  # [8, 3] world, bottom quad (fl,fr,br,bl) then top
        color: Sequence[int],
        bg: np.ndarray,
        fwd: np.ndarray,
        up: np.ndarray,
        face_tint: Dict[str, float] | None = None,
        face_color: Dict[str, Sequence[int]] | None = None,
        skip_faces: Tuple[str, ...] = (),
    ) -> None:
        faces, tints, overrides = [], [], []
        for name, idxs in self._FACES.items():
            if name in skip_faces:
                continue
            faces.append(idxs)
            tints.append(face_tint.get(name, 1.0) if face_tint is not None else 1.0)
            overrides.append(face_color.get(name) if face_color is not None else None)
        self._draw_piece(
            img, verts, faces, color, bg, fwd, up, face_tints=tints, face_colors=overrides
        )

    @staticmethod
    def _beam_mesh(
        p0: np.ndarray,
        p1: np.ndarray,
        lateral: np.ndarray,
        half_lat: float,
        half_perp: float,
    ) -> np.ndarray:
        """Slanted box ("beam") between two points -- limbs, forks, tubes.

        Vertex order matches ``_FACES`` (bottom quad fl,fr,br,bl then top),
        with ``p1`` as the front end.
        """
        axis = p1 - p0
        axis_n = axis / max(float(np.linalg.norm(axis)), 1e-9)
        lat = lateral / max(float(np.linalg.norm(lateral)), 1e-9)
        perp = np.cross(axis_n, lat)
        perp /= max(float(np.linalg.norm(perp)), 1e-9)
        l_vec = lat * half_lat
        q_vec = perp * half_perp
        return np.stack(
            [
                p1 + l_vec - q_vec, p1 - l_vec - q_vec, p0 - l_vec - q_vec, p0 + l_vec - q_vec,
                p1 + l_vec + q_vec, p1 - l_vec + q_vec, p0 - l_vec + q_vec, p0 + l_vec + q_vec,
            ]
        )

    @staticmethod
    def _wheel_mesh(
        centre: np.ndarray,
        fwd: np.ndarray,
        left: np.ndarray,
        up: np.ndarray,
        radius: float,
        half_width: float,
        n_side: int = 8,
    ) -> Tuple[np.ndarray, List[List[int]]]:
        """Low-poly wheel: n-gon cylinder with its axis along ``left``."""
        angles = np.linspace(0.0, 2.0 * np.pi, n_side, endpoint=False)
        ring = [fwd * np.cos(a) * radius + up * np.sin(a) * radius for a in angles]
        verts = np.stack(
            [centre + left * half_width + d for d in ring]
            + [centre - left * half_width + d for d in ring]
        )
        faces: List[List[int]] = [
            [i, (i + 1) % n_side, n_side + (i + 1) % n_side, n_side + i]
            for i in range(n_side)
        ]
        faces.append(list(range(n_side)))  # left cap
        faces.append(list(range(n_side, 2 * n_side))[::-1])  # right cap
        return verts, faces

    def _draw_agent_car(
        self,
        img: np.ndarray,
        pos: np.ndarray,
        yaw: float,
        size: np.ndarray,
        color: Sequence[int],
        bg: np.ndarray,
    ) -> None:
        """Low-poly car: 4 wheels + raised body slab + tapered glass cabin."""
        length, width, height = size
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        bottom = pos - up * (height / 2.0)

        def _mesh(unit: List[Tuple[float, float, float]]) -> np.ndarray:
            return np.stack(
                [
                    bottom + fwd * (fx * length) + left * (fy * width) + up * (fz * height)
                    for fx, fy, fz in unit
                ]
            )

        wheel_radius = car_wheel_radius(float(height))
        wheel_z = car_wheel_center_z(self._road_z, float(height))

        # wheels first, then the body that partially covers them, cabin last
        for wx in (_CAR_WHEEL_X, -_CAR_WHEEL_X):
            for wy in (_CAR_WHEEL_Y, -_CAR_WHEEL_Y):
                centre = bottom + fwd * (wx * length) + left * (wy * width)
                centre[2] = wheel_z
                w_verts, w_faces = self._wheel_mesh(
                    centre,
                    fwd,
                    left,
                    up,
                    radius=wheel_radius,
                    half_width=_CAR_WHEEL_HALF_WIDTH * width,
                )
                self._draw_piece(img, w_verts, w_faces, TIRE_COLOR, bg, fwd, up)

        self._draw_prism(img, _mesh(_CAR_BODY_UNIT), color, bg, fwd, up)
        glass = {name: GLASS_COLOR for name in ("front", "back", "left", "right")}
        self._draw_prism(
            img,
            _mesh(_CAR_CABIN_UNIT),
            color,
            bg,
            fwd,
            up,
            face_color=glass,
            skip_faces=("bottom",),
        )

    def _draw_agent_cyclist(
        self,
        img: np.ndarray,
        pos: np.ndarray,
        yaw: float,
        size: np.ndarray,
        color: Sequence[int],
        bg: np.ndarray,
    ) -> None:
        """Low-poly cyclist: 2 thin wheels, frame, handlebar and a rider."""
        length, width, height = size
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        bottom = pos - up * (height / 2.0)

        def _box(x0, x1, y0, y1, z0, z1) -> np.ndarray:
            pts = []
            for fz in (z0, z1):
                pts.extend(
                    [
                        bottom + fwd * (x1 * length) + left * (y1 * width) + up * (fz * height),
                        bottom + fwd * (x1 * length) + left * (y0 * width) + up * (fz * height),
                        bottom + fwd * (x0 * length) + left * (y0 * width) + up * (fz * height),
                        bottom + fwd * (x0 * length) + left * (y1 * width) + up * (fz * height),
                    ]
                )
            return np.stack(pts)

        def P(fx: float, fy: float, fz: float) -> np.ndarray:
            return bottom + fwd * (fx * length) + left * (fy * width) + up * (fz * height)

        def _beam(a, b, half_lat, half_perp, piece_color):
            self._draw_prism(
                img,
                self._beam_mesh(P(*a), P(*b), left, half_lat * width, half_perp * length),
                piece_color,
                bg,
                fwd,
                up,
            )

        # two thin wheels along the heading
        for wx in (0.30, -0.30):
            centre = bottom + fwd * (wx * length) + up * (0.20 * height)
            w_verts, w_faces = self._wheel_mesh(
                centre,
                fwd,
                left,
                up,
                radius=0.20 * height,
                half_width=0.04 * width,
            )
            self._draw_piece(img, w_verts, w_faces, TIRE_COLOR, bg, fwd, up)

        # bike frame: down tube, fork to the handlebar, seat post + saddle
        self._draw_prism(img, _box(-0.30, 0.30, -0.04, 0.04, 0.28, 0.36), TIRE_COLOR, bg, fwd, up)
        _beam((0.30, 0.0, 0.20), (0.24, 0.0, 0.52), 0.035, 0.02, TIRE_COLOR)  # fork
        self._draw_prism(img, _box(0.21, 0.27, -0.30, 0.30, 0.52, 0.57), TIRE_COLOR, bg, fwd, up)
        _beam((-0.13, 0.0, 0.32), (-0.18, 0.0, 0.50), 0.03, 0.02, TIRE_COLOR)  # seat post
        self._draw_prism(img, _box(-0.24, -0.13, -0.07, 0.07, 0.50, 0.54), TIRE_COLOR, bg, fwd, up)

        # rider: pedalling legs, forward-leaning torso, arms to the bar, head
        for sy in (1.0, -1.0):
            _beam((-0.16, 0.09 * sy, 0.44), (-0.02, 0.09 * sy, 0.22), 0.035, 0.03, color)
        _beam((-0.18, 0.0, 0.44), (0.02, 0.0, 0.78), 0.16, 0.05, color)  # torso
        for sy in (1.0, -1.0):
            _beam((0.0, 0.15 * sy, 0.74), (0.22, 0.24 * sy, 0.545), 0.03, 0.025, color)
        self._draw_prism(
            img, _box(0.0, 0.13, -0.09, 0.09, 0.80, 0.97), SKIN_COLOR, bg, fwd, up
        )

    def _draw_agent_pedestrian(
        self,
        img: np.ndarray,
        pos: np.ndarray,
        yaw: float,
        size: np.ndarray,
        color: Sequence[int],
        bg: np.ndarray,
        anim: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Low-poly person: swinging legs/arms, pelvis, tapered torso, neck,
        head and a heading 'nose'. ``anim`` is (gait phase, amplitude 0..1) so
        moving pedestrians visibly walk while standing ones rest in A-pose.
        """
        length, width, height = size
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        bottom = pos - up * (height / 2.0)
        phase, amp = float(anim[0]), float(anim[1])
        swing = np.sin(phase) * amp

        def P(fx: float, fy: float, fz: float) -> np.ndarray:
            return bottom + fwd * (fx * length) + left * (fy * width) + up * (fz * height)

        def _box(x0, x1, y0, y1, z0, z1) -> np.ndarray:
            pts = []
            for fz in (z0, z1):
                pts.extend([P(x1, y1, fz), P(x1, y0, fz), P(x0, y0, fz), P(x0, y1, fz)])
            return np.stack(pts)

        def _beam(a, b, half_lat, half_perp):
            self._draw_prism(
                img,
                self._beam_mesh(P(*a), P(*b), left, half_lat * width, half_perp * length),
                color,
                bg,
                fwd,
                up,
            )

        # legs swing fore/aft in opposite phase; feet slide with the gait
        for sy, sw in ((1.0, swing), (-1.0, -swing)):
            _beam((0.0, 0.10 * sy, 0.48), (0.16 * sw, 0.10 * sy, 0.02), 0.05, 0.05)
        # pelvis
        self._draw_prism(img, _box(-0.11, 0.11, -0.15, 0.15, 0.44, 0.52), color, bg, fwd, up)
        # tapered torso: narrow waist, wider shoulders
        torso = np.stack(
            [
                P(0.10, 0.16, 0.52), P(0.10, -0.16, 0.52), P(-0.10, -0.16, 0.52), P(-0.10, 0.16, 0.52),
                P(0.09, 0.21, 0.82), P(0.09, -0.21, 0.82), P(-0.09, -0.21, 0.82), P(-0.09, 0.21, 0.82),
            ]
        )
        self._draw_prism(img, torso, color, bg, fwd, up)
        # arms swing opposite to the same-side leg
        for sy, sw in ((1.0, -swing), (-1.0, swing)):
            _beam((0.0, 0.24 * sy, 0.78), (0.14 * sw, 0.26 * sy, 0.48), 0.04, 0.04)
        # neck + head + heading nose in skin tone
        self._draw_prism(img, _box(-0.05, 0.05, -0.05, 0.05, 0.82, 0.87), SKIN_COLOR, bg, fwd, up)
        self._draw_prism(img, _box(-0.08, 0.08, -0.08, 0.08, 0.87, 1.0), SKIN_COLOR, bg, fwd, up)
        self._draw_prism(img, _box(0.08, 0.14, -0.03, 0.03, 0.91, 0.97), SKIN_COLOR, bg, fwd, up)

    def _draw_agent_cuboid(
        self,
        img: np.ndarray,
        pos: np.ndarray,
        yaw: float,
        size: np.ndarray,
        color: Sequence[int],
        bg: np.ndarray,
    ) -> None:
        corners = self._cuboid_corners(pos, yaw, size)
        c, s = np.cos(yaw), np.sin(yaw)
        fwd = np.array([c, s, 0.0])
        left = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        self._draw_prism(img, corners, color, bg, fwd, up)

        # heading cue: sleek chevron on the top face in a darker body tint
        cam = self._world_to_cam(corners, self._cam_pos, self._cam_yaw)
        if not (cam[:, 2] > self.near).any():
            return
        depth = float(np.clip(cam[:, 2].mean(), self.near, None))
        base = np.asarray(color, dtype=np.float64)
        top_c = corners[4:].mean(axis=0)
        chevron = np.stack(
            [
                top_c + fwd * 0.36 * size[0],  # tip
                top_c - fwd * 0.12 * size[0] + left * 0.26 * size[1],
                top_c - fwd * 0.02 * size[0],  # notch
                top_c - fwd * 0.12 * size[0] - left * 0.26 * size[1],
            ]
        )
        chev_cam = self._world_to_cam(chevron, self._cam_pos, self._cam_yaw)
        if (chev_cam[:, 2] > self.near).all():
            chev_px = np.round(self._project(chev_cam)).astype(np.int32)
            chev_fill = self._fog(np.clip(base * 0.42, 0, 255), depth, bg)
            cv2.fillPoly(img, [chev_px], chev_fill, lineType=cv2.LINE_AA)

    def _draw_ground_quads_3d(
        self, img: np.ndarray, quads: List[np.ndarray], color: Sequence[int], bg: np.ndarray
    ) -> None:
        """Filled painted quads (zebra stripes, bump stripes) on the road."""
        for quad in quads:
            quad = self._flat(quad)
            cam = self._world_to_cam(quad, self._cam_pos, self._cam_yaw)
            if not (cam[:, 2] > self.near).any():
                continue
            # clip at the near plane instead of dropping the whole stripe, so
            # crosswalks stay visible while the ego drives up to / over them
            clipped = self._clip_poly_near(cam)
            if clipped is None:
                continue
            depth = float(np.clip(clipped[:, 2], self.near, None).mean())
            if depth > self.far:
                continue
            # skip paint that belongs to an overpass above the ego's plane
            dz = float(quad[:, 2].mean()) - float(self._cam_pos[2])
            if dz > 1.2 + 0.04 * depth:
                continue
            px = np.round(self._project(clipped)).astype(np.int32)
            if (
                (px[:, 0] < -100).all()
                or (px[:, 0] > self.width + 100).all()
                or (px[:, 1] < -100).all()
                or (px[:, 1] > self.height + 100).all()
            ):
                continue
            cv2.fillConvexPoly(
                img, px, self._fog(color, depth, bg), lineType=cv2.LINE_AA
            )

    # unlit / lit lamp colors for the 3-lamp signal head (red, amber, green)
    _LAMP_OFF = [(72, 48, 46), (74, 66, 44), (46, 66, 52)]
    _LAMP_ON = [(238, 66, 54), (244, 196, 66), (86, 224, 118)]

    def _draw_traffic_signal_3d(
        self, img: np.ndarray, lane_pts: np.ndarray, state: int, bg: np.ndarray
    ) -> None:
        """Overhead 3-lamp signal head hanging above the stop point."""
        if lane_pts.shape[0] < 2:
            return
        end = self._flat(lane_pts[-1].astype(np.float64))
        prev = self._flat(lane_pts[-2].astype(np.float64))
        d2 = end[:2] - prev[:2]
        norm = float(np.linalg.norm(d2))
        if norm < 1e-6:
            return
        fwd = np.array([d2[0] / norm, d2[1] / norm, 0.0])
        left = np.array([-fwd[1], fwd[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])

        # painted stop bar across the lane at the stop point (near-clipped)
        bar = np.stack(
            [end + left * 1.7 + up * 0.03, end - left * 1.7 + up * 0.03]
        )
        cam_bar = self._world_to_cam(bar, self._cam_pos, self._cam_yaw)
        for run in self._clip_runs_near(cam_bar):
            depth_bar = float(run[:, 2].mean())
            if depth_bar > self.far:
                continue
            px_bar = np.round(self._project(run)).astype(np.int32)
            t_px = int(np.clip(self.fx * 0.045 / max(depth_bar / 10.0, 1.0), 1, 8))
            cv2.line(
                img,
                tuple(px_bar[0]),
                tuple(px_bar[-1]),
                self._fog((226, 229, 232), depth_bar, bg),
                thickness=t_px,
                lineType=cv2.LINE_AA,
            )

        # dark housing hanging at ~4.8 m, facing oncoming traffic
        head_c = end + up * 4.8
        half_h = up * 0.55
        half_w = left * 0.22
        half_d = fwd * 0.14
        housing = np.stack(
            [
                head_c + half_d + half_w - half_h, head_c + half_d - half_w - half_h,
                head_c - half_d - half_w - half_h, head_c - half_d + half_w - half_h,
                head_c + half_d + half_w + half_h, head_c + half_d - half_w + half_h,
                head_c - half_d - half_w + half_h, head_c - half_d + half_w + half_h,
            ]
        )
        cam_h = self._world_to_cam(housing, self._cam_pos, self._cam_yaw)
        if not (cam_h[:, 2] > self.near).all():
            return
        depth = float(cam_h[:, 2].mean())
        if depth > self.far:
            return
        px_h = self._project(cam_h)
        if (
            (px_h[:, 0] < -100).all()
            or (px_h[:, 0] > self.width + 100).all()
        ):
            return
        self._draw_prism(img, housing, (46, 48, 51), bg, fwd, up)

        # lamps: red top, amber middle, green bottom on the near face
        lamp_face = head_c - fwd * 0.16
        active = {1: 0, 2: 1, 3: 2, 4: 1}.get(int(state))  # STOP/CAUTION/GO/FLASH
        for lamp_i, dz in enumerate((0.34, 0.0, -0.34)):
            centre = lamp_face + up * dz
            cam_c = self._world_to_cam(centre[None], self._cam_pos, self._cam_yaw)[0]
            if cam_c[2] <= self.near or cam_c[2] > self.far:
                continue
            px_c = np.round(self._project(cam_c[None])[0]).astype(np.int32)
            radius = int(np.clip(self.fx * 0.13 / cam_c[2], 1, 14))
            if lamp_i == active:
                on_color = self._LAMP_ON[lamp_i]
                halo = tuple(
                    int(v * 0.5 + b * 0.5) for v, b in zip(on_color, self._fog(on_color, cam_c[2], bg))
                )
                cv2.circle(img, tuple(px_c), int(radius * 1.8) + 1, halo, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(px_c), radius, on_color, -1, cv2.LINE_AA)
            else:
                cv2.circle(
                    img,
                    tuple(px_c),
                    radius,
                    self._fog(self._LAMP_OFF[lamp_i], cam_c[2], bg),
                    -1,
                    cv2.LINE_AA,
                )

    def _draw_flow_preview_3d(
        self,
        img: np.ndarray,
        pts3d: np.ndarray,  # [n_ag, n_pts, 3] world
        valid: np.ndarray,  # [n_ag] bool
        colors: np.ndarray,  # [n_ag, 3] uint8
        bg: np.ndarray,
    ) -> None:
        """Translucent 2 s intent polylines: thin type-tinted line + end dot."""
        overlay = img.copy()
        drew = False
        for i in range(pts3d.shape[0]):
            if not valid[i]:
                continue
            cam = self._world_to_cam(
                self._flat(pts3d[i], z_offset=0.15), self._cam_pos, self._cam_yaw
            )
            if not (cam[:, 2] > self.near).any() or (cam[:, 2] > self.far).all():
                continue
            color = tuple(int(v) for v in colors[i])
            for run in self._clip_runs_near(cam):
                depth = float(run[:, 2].mean())
                if depth > self.far:
                    continue
                px = np.round(self._project(run)).astype(np.int32)
                t_px = int(np.clip(self.fx * 0.03 / max(depth / 10.0, 1.0), 1, 4))
                cv2.polylines(
                    img=overlay,
                    pts=[px],
                    isClosed=False,
                    color=self._fog(color, depth, bg),
                    thickness=t_px,
                    lineType=cv2.LINE_AA,
                )
                drew = True
            # dot at the 2 s target point
            end = cam[-1]
            if end[2] > self.near and end[2] < self.far:
                end_px = np.round(self._project(end[None])[0]).astype(np.int32)
                radius = int(np.clip(self.fx * 0.12 / end[2], 2, 6))
                cv2.circle(
                    overlay,
                    tuple(end_px),
                    radius,
                    self._fog(color, float(end[2]), bg),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                drew = True
        if drew:
            cv2.addWeighted(overlay, 0.55, img, 0.45, 0.0, dst=img)

    # ------------------------------------------------------------------ #
    # frame
    # ------------------------------------------------------------------ #
    def render_frame(
        self,
        ego_pos: np.ndarray,  # [3] smoothed ego box centre
        ego_yaw: float,
        ego_size: np.ndarray,  # [3]
        ag_valid: np.ndarray,  # [n_ag] bool
        ag_xyz: np.ndarray,  # [n_ag, 3]
        ag_yaw: np.ndarray,  # [n_ag]
        ag_size: np.ndarray,  # [n_ag, 3]
        ag_color: np.ndarray,  # [n_ag, 3] uint8 RGB
        ag_type: np.ndarray,  # [n_ag] int WOMD object_type (1=vehicle)
        ego_index: int,
        tl_state: np.ndarray | None,
        tl_lane_id: np.ndarray | None,
        ag_anim: np.ndarray | None = None,  # [n_ag, 2] gait (phase, amplitude)
        preview_pts: np.ndarray | None = None,  # [n_ag, n_pts, 3] world
        preview_valid: np.ndarray | None = None,  # [n_ag] bool
        preview_color: np.ndarray | None = None,  # [n_ag, 3] uint8
    ) -> np.ndarray:
        self._road_z = road_surface_z(float(ego_pos[2]), float(ego_size[2]))
        cam_pos = ego_pos.copy()
        cam_pos[2] = driver_eye_z(self._road_z, float(ego_size[2]))
        self._cam_pos = cam_pos
        self._cam_yaw = float(ego_yaw)

        img = self.background.copy()
        bg = self._ground_bg()

        # Draw the drivable corridor first, under every marking. Quads are
        # culled vectorized on their centers so only the visible stretch of
        # road costs draw calls.
        if self.road_quads and self.road_color is not None:
            centers = self._flat(self._road_centers)
            cam_c = self._world_to_cam(centers, cam_pos, self._cam_yaw)
            keep = (
                (cam_c[:, 2] > self.near - 10.0)
                & (cam_c[:, 2] < self.far + 10.0)
                & (np.abs(cam_c[:, 0]) < cam_c[:, 2] * 1.15 + 14.0)
            )
            visible = [self.road_quads[k] for k in np.flatnonzero(keep)]
            self._draw_ground_quads_3d(img, visible, self.road_color, bg)

        # painted road surfaces (under the lane markings): zebra crosswalks
        # and yellow speed-bump stripes
        if self.zebra_quads:
            self._draw_ground_quads_3d(img, self.zebra_quads, ZEBRA_COLOR, bg)
        if self.bump_quads:
            self._draw_ground_quads_3d(img, self.bump_quads, BUMP_COLOR, bg)

        # map polylines in the palette colors
        skip_types = set()
        if self.zebra_quads:
            skip_types.add(9)  # crosswalk outlines -> zebra stripes
        if self.bump_quads:
            skip_types.add(10)  # speed bump outlines -> yellow stripes
        for i, _type in enumerate(self.mp_type):
            if _type in skip_types:
                continue
            color, thickness = self.lane_style[_type]
            self._draw_polyline_3d(img, self.mp_xyz[i], color, thickness, bg)

        # traffic lights on their lanes
        if tl_state is not None and tl_lane_id is not None:
            for i_tl, state in enumerate(tl_state):
                match = np.argwhere(self.mp_id == tl_lane_id[i_tl])
                if match.size == 0:
                    continue
                lane_idx = int(match.reshape(-1)[0])
                if self.realistic:
                    # subtle state tint on the lane + physical signal head
                    tint = tuple(
                        int(0.45 * c + 0.55 * g)
                        for c, g in zip(self.tl_style[int(state)], (96, 99, 104))
                    )
                    self._draw_polyline_3d(
                        img, self.mp_xyz[lane_idx], tint, 4, bg, max_thickness=6
                    )
                    self._draw_traffic_signal_3d(
                        img, self.mp_xyz[lane_idx], int(state), bg
                    )
                else:
                    self._draw_polyline_3d(
                        img,
                        self.mp_xyz[lane_idx],
                        self.tl_style[int(state)],
                        8,
                        bg,
                        max_thickness=14,
                    )

        # translucent per-agent 2 s intent lines, occluded by the boxes above
        if preview_pts is not None and preview_valid is not None:
            self._draw_flow_preview_3d(
                img,
                preview_pts,
                preview_valid,
                preview_color if preview_color is not None else ag_color,
                bg,
            )

        # agents far -> near. Painter-sort by the NEAREST box corner (not the
        # centre): with overlapping footprints -- long vehicles, diagonal
        # crossers, queued traffic seen at an angle -- centre depth can invert
        # the occlusion order and let a far car paint over a near one. The
        # corners are built from the same (flattened) position used for
        # drawing so the sort matches what actually gets rendered.
        order = []
        for i_ag in range(ag_xyz.shape[0]):
            if not ag_valid[i_ag] or i_ag == ego_index:
                continue
            pos = ag_xyz[i_ag]
            if self.flatten_ground:  # keep agents glued to the flattened road
                pos = pos.copy()
                pos[2] = vehicle_center_z(self._road_z, float(ag_size[i_ag, 2]))
            corners = self._cuboid_corners(pos, float(ag_yaw[i_ag]), ag_size[i_ag])
            cam_z = self._world_to_cam(corners, cam_pos, self._cam_yaw)[:, 2]
            z_min, z_max = float(cam_z.min()), float(cam_z.max())
            if z_max <= self.near or z_min > self.far:
                continue  # fully behind the camera / beyond the fog wall
            order.append((z_min, i_ag, pos))
        order.sort(key=lambda item: -item[0])
        for _z_min, i_ag, pos in order:
            kind = int(ag_type[i_ag])
            extra = {}
            if kind == 1:
                draw = self._draw_agent_car
            elif kind == 2:
                draw = self._draw_agent_pedestrian
                if ag_anim is not None:
                    extra = {"anim": (float(ag_anim[i_ag, 0]), float(ag_anim[i_ag, 1]))}
            elif kind == 3:
                draw = self._draw_agent_cyclist
            else:
                draw = self._draw_agent_cuboid
            draw(
                img,
                pos,
                float(ag_yaw[i_ag]),
                ag_size[i_ag],
                ag_color[i_ag],
                bg,
                **extra,
            )

        img = np.clip(img.astype(np.float64) * self.vignette, 0, 255).astype(np.uint8)
        return img


def _compute_bev_roi(
    px_pts: np.ndarray,  # [n, 2] pixel coords of every agent position
    img_w: int,
    img_h: int,
    aspect: float,  # target width / height
    margin_px: float,
    min_size_px: float,
) -> Tuple[int, int, int, int]:
    """Static crop (x0, x1, y0, y1) covering all motion, panel-shaped."""

    def _fit(lo: float, hi: float, size: float, limit: int) -> Tuple[float, float]:
        centre = (lo + hi) / 2.0
        lo, hi = centre - size / 2.0, centre + size / 2.0
        if size >= limit:  # ROI larger than the map -> full extent
            return 0.0, float(limit)
        if lo < 0:  # shift back inside the image
            hi -= lo
            lo = 0.0
        if hi > limit:
            lo -= hi - limit
            hi = float(limit)
        return max(lo, 0.0), min(hi, float(limit))

    x0 = float(px_pts[:, 0].min()) - margin_px
    x1 = float(px_pts[:, 0].max()) + margin_px
    y0 = float(px_pts[:, 1].min()) - margin_px
    y1 = float(px_pts[:, 1].max()) + margin_px
    w = max(x1 - x0, min_size_px * aspect if aspect < 1.0 else min_size_px)
    h = max(y1 - y0, min_size_px if aspect < 1.0 else min_size_px / aspect)
    # grow the smaller dimension to match the panel aspect
    if w / h > aspect:
        h = w / aspect
    else:
        w = h * aspect
    x0, x1 = _fit(x0, x1, w, img_w)
    y0, y1 = _fit(y0, y1, h, img_h)
    return int(round(x0)), int(round(x1)), int(round(y0)), int(round(y1))


def _resize_letterbox(
    img: np.ndarray,
    width: int,
    height: int,
    fill: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    scale = min(width / img.shape[1], height / img.shape[0])
    new_w = max(1, int(round(img.shape[1] * scale)))
    new_h = max(1, int(round(img.shape[0] * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    y0 = (height - new_h) // 2
    x0 = (width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def merge_videos_crossfade(
    video_paths: Sequence[str],
    out_path: str,
    speedup: float = 1.5,
    fade_s: float = 0.6,
) -> str:
    """Concatenate clips into a single highlight video.

    Playback is sped up ``speedup``x by re-timing the unchanged frames at a
    higher fps, and consecutive clips overlap in a ``fade_s``-second crossfade
    (same semantics as ffmpeg's ``xfade=fade``). Frames are streamed, so memory
    stays at O(fade window) regardless of clip count.
    """
    from collections import deque
    from itertools import chain, islice

    if not video_paths:
        raise ValueError("merge_videos_crossfade received no videos")

    def _frames(path: str):
        cap = cv2.VideoCapture(path)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    probe = cv2.VideoCapture(video_paths[0])
    fps_in = probe.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probe.release()
    fps_out = fps_in * float(speedup)
    n_fade = max(1, int(round(fade_s * fps_out)))

    # libx264 pipe when available (no mp4v GOP pumping); cv2 fallback
    proc = open_ffmpeg_mp4_writer(out_path, width, height, fps_out, pix_fmt="bgr24")
    if proc is not None:
        class _PipeWriter:
            def write(self, frame: np.ndarray) -> None:
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())

            def release(self) -> None:
                proc.stdin.close()
                proc.wait()
                if proc.returncode != 0:
                    raise RuntimeError(f"ffmpeg writer failed for {out_path}")

        writer = _PipeWriter()
    else:
        writer = cv2.VideoWriter(
            out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (width, height)
        )
    tail: List[np.ndarray] = []  # last n_fade frames of the previous clip
    for i, path in enumerate(video_paths):
        frames = _frames(path)
        pending: List[np.ndarray] = []
        if i > 0:
            head = list(islice(frames, n_fade))
            k = min(len(tail), len(head))
            for frame in tail[: len(tail) - k]:
                writer.write(frame)
            for j in range(k):
                alpha = (j + 1.0) / (k + 1.0)
                writer.write(
                    cv2.addWeighted(
                        tail[len(tail) - k + j], 1.0 - alpha, head[j], alpha, 0.0
                    )
                )
            pending = head[k:]
        buf: deque = deque()
        for frame in chain(pending, frames):
            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height))
            buf.append(frame)
            if len(buf) > n_fade:
                writer.write(buf.popleft())
        tail = list(buf)
    for frame in tail:
        writer.write(frame)
    writer.release()
    return out_path


def _draw_speedo(
    frame: np.ndarray,
    center: Tuple[int, int],
    kmh: float,
    color: Tuple[int, int, int] = (240, 243, 247),
    size: float = 1.0,
) -> None:
    """Live ego speed readout: translucent dark box + outlined text."""
    txt = f"{int(round(kmh)):d} km/h"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale, th = 1.05 * size, max(2, int(round(2 * size)))
    pad_x, pad_y = int(round(16 * size)), int(round(12 * size))
    (tw, thh), _ = cv2.getTextSize(txt, font, scale, th)
    x0 = int(center[0] - tw / 2) - pad_x
    y0 = int(center[1] - thh / 2) - pad_y
    x1, y1 = x0 + tw + 2 * pad_x, y0 + thh + 2 * pad_y
    ov = frame.copy()
    cv2.rectangle(ov, (x0, y0), (x1, y1), (12, 14, 16), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (210, 214, 220), max(1, int(round(size))), cv2.LINE_AA)
    cv2.putText(frame, txt, (x0 + pad_x, y1 - pad_y), font, scale, (14, 15, 17), th + 2, cv2.LINE_AA)
    cv2.putText(frame, txt, (x0 + pad_x, y1 - pad_y), font, scale, color, th, cv2.LINE_AA)


def _rounded_rect_mask(width: int, height: int, radius: int) -> np.ndarray:
    """Anti-aliased uint8 mask (255 inside) of a rounded rectangle."""
    r = int(max(1, min(radius, width // 2 - 1, height // 2 - 1)))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (width - 1 - r, height - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (width - 1, height - 1 - r), 255, -1)
    for cx in (r, width - 1 - r):
        for cy in (r, height - 1 - r):
            cv2.circle(mask, (cx, cy), r, 255, -1, lineType=cv2.LINE_AA)
    return mask


def _overlay_pip_inset(
    frame: np.ndarray,
    inset: np.ndarray,
    margin: int = 28,
    radius: int = 16,
    border_color: Tuple[int, int, int] = (238, 238, 242),
    shadow_alpha: float = 0.42,
) -> None:
    """Composite ``inset`` onto ``frame``'s bottom-left corner in place, as a
    floating card: rounded corners, a soft drop shadow and a thin light
    border."""
    ih, iw = inset.shape[:2]
    fh, fw = frame.shape[:2]
    x0, y0 = margin, fh - margin - ih
    mask = _rounded_rect_mask(iw, ih, radius).astype(np.float32) / 255.0

    # soft shadow slightly offset down-right so the card floats over the map
    pad = 24
    shadow = np.zeros((ih + 2 * pad, iw + 2 * pad), dtype=np.float32)
    shadow[pad : pad + ih, pad : pad + iw] = mask
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=8.0)
    sx, sy = x0 - pad + 6, y0 - pad + 8
    fx0, fy0 = max(sx, 0), max(sy, 0)
    fx1, fy1 = min(sx + shadow.shape[1], fw), min(sy + shadow.shape[0], fh)
    if fx1 > fx0 and fy1 > fy0:
        sub = shadow[fy0 - sy : fy1 - sy, fx0 - sx : fx1 - sx, None]
        region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
        frame[fy0:fy1, fx0:fx1] = (region * (1.0 - shadow_alpha * sub)).astype(
            np.uint8
        )

    # rounded-corner blend of the inset itself
    m3 = mask[:, :, None]
    roi = frame[y0 : y0 + ih, x0 : x0 + iw].astype(np.float32)
    frame[y0 : y0 + ih, x0 : x0 + iw] = (
        roi * (1.0 - m3) + inset.astype(np.float32) * m3
    ).astype(np.uint8)

    # thin light border hugging the rounded outline
    edge = (
        cv2.morphologyEx(
            (mask * 255.0).astype(np.uint8),
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        ).astype(np.float32)
        / 255.0
    )
    e3 = (edge * 0.85)[:, :, None]
    roi = frame[y0 : y0 + ih, x0 : x0 + iw].astype(np.float32)
    frame[y0 : y0 + ih, x0 : x0 + iw] = (
        roi * (1.0 - e3) + np.asarray(border_color, dtype=np.float32) * e3
    ).astype(np.uint8)


def _draw_fov_wedge(
    image: np.ndarray,
    vis: VisWaymo,
    ego_xy: np.ndarray,
    ego_yaw: float,
    hfov_rad: float,
    radius_m: float = 28.0,
    color: Tuple[int, int, int] = COLOR_CYAN,
    alpha: float = 0.18,
) -> None:
    angles = ego_yaw + np.linspace(-hfov_rad / 2.0, hfov_rad / 2.0, 24)
    arc = ego_xy[None, :] + radius_m * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    wedge_world = np.concatenate([ego_xy[None, :], arc], axis=0)
    wedge_px = vis._to_pixel(wedge_world)
    overlay = image.copy()
    cv2.fillConvexPoly(overlay, wedge_px, color=color, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0, dst=image)
    cv2.polylines(
        image,
        [wedge_px],
        isClosed=True,
        color=color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )


def _draw_dashed_polyline(
    image: np.ndarray,
    points: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 3,
    dash_px: float = 14.0,
    gap_px: float = 10.0,
) -> None:
    """Draw a stable dashed route without depending on OpenCV line styles."""
    if points.shape[0] < 2:
        return
    phase = 0.0
    period = dash_px + gap_px
    for start, end in zip(points[:-1], points[1:]):
        delta = end.astype(np.float64) - start.astype(np.float64)
        length = float(np.linalg.norm(delta))
        if length < 1.0e-6:
            continue
        direction = delta / length
        cursor = 0.0
        while cursor < length:
            cycle = (phase + cursor) % period
            if cycle < dash_px:
                run = min(dash_px - cycle, length - cursor)
                p0 = np.rint(start + direction * cursor).astype(np.int32)
                p1 = np.rint(start + direction * (cursor + run)).astype(np.int32)
                cv2.line(
                    image,
                    tuple(p0),
                    tuple(p1),
                    color=color,
                    thickness=thickness,
                    lineType=cv2.LINE_AA,
                )
            else:
                run = min(period - cycle, length - cursor)
            cursor += max(run, 1.0e-6)
        phase = (phase + length) % period


def _draw_bev_agents(
    image: np.ndarray,
    vis: VisWaymo,
    valid: np.ndarray,  # [n_ag] bool
    xy: np.ndarray,  # [n_ag, 2]
    yaw: np.ndarray,  # [n_ag]
    size: np.ndarray,  # [n_ag, 3]
    colors: np.ndarray,  # [n_ag, 3] uint8
    ego_row: int,
    ego_color: Tuple[int, int, int] = COLOR_CYAN,
) -> None:
    """BEV agent layer with per-agent body colors (ego stays cyan)."""
    if not valid.any():
        return
    bbox_px = vis._to_pixel(VisWaymo._get_agent_bbox(valid, xy, yaw[:, None], size))
    start = vis._to_pixel(xy[valid])
    yaw_v = yaw[valid]
    end = vis._to_pixel(
        xy[valid] + 1.5 * np.stack([np.cos(yaw_v), np.sin(yaw_v)], axis=-1)
    )
    for j, i_ag in enumerate(np.where(valid)[0]):
        fill = ego_color if int(i_ag) == ego_row else tuple(int(c) for c in colors[i_ag])
        cv2.fillConvexPoly(image, bbox_px[j], color=fill)
        cv2.arrowedLine(
            image,
            start[j],
            end[j],
            color=COLOR_BLACK,
            thickness=4,
            line_type=cv2.LINE_AA,
            tipLength=0.6,
        )


def _draw_bev_flow_preview(
    image: np.ndarray,
    vis: VisWaymo,
    preview_points: np.ndarray | None,
    preview_valid: np.ndarray | None,
    ego_row: int,
    ego_color: Tuple[int, int, int],
) -> None:
    """Draw the current two-second model prediction on the BEV frame."""
    if preview_points is None or preview_valid is None:
        return
    rows = [
        row
        for row in range(preview_points.shape[0])
        if preview_valid[row]
        and np.linalg.norm(
            preview_points[row, -1, :2] - preview_points[row, 0, :2]
        )
        > 0.6
    ]
    if not rows:
        return

    pixel_lines = [vis._to_pixel(preview_points[row, :, :2]) for row in rows]
    all_pixels = np.concatenate(pixel_lines, axis=0)
    x0 = max(int(all_pixels[:, 0].min()) - 6, 0)
    x1 = min(int(all_pixels[:, 0].max()) + 6, image.shape[1])
    y0 = max(int(all_pixels[:, 1].min()) - 6, 0)
    y1 = min(int(all_pixels[:, 1].max()) + 6, image.shape[0])
    if x1 <= x0 or y1 <= y0:
        return

    region = image[y0:y1, x0:x1]
    overlay = region.copy()
    for row, pixels in zip(rows, pixel_lines):
        shifted = pixels - np.array([x0, y0])
        color = ego_color if row == ego_row else INTENT_LINE_COLOR
        thickness = 4 if row == ego_row else 2
        cv2.polylines(
            overlay,
            [shifted],
            isClosed=False,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, 0.5, region, 0.5, 0, dst=region)


def _tl_at(tl_list, t10: int, freeze_last: bool):
    """Traffic-light frame for step t10. With ``freeze_last``, steps past the
    recorded window (and empty in-window steps, e.g. observation dropout at
    the end of the recording) reuse the last step that has signal records."""
    if len(tl_list) == 0:
        return None
    if t10 < len(tl_list) and (not freeze_last or len(tl_list[t10]) > 0):
        return tl_list[t10]
    if not freeze_last:
        return None
    for i in range(min(t10, len(tl_list) - 1), -1, -1):
        if len(tl_list[i]) > 0:
            return tl_list[i]
    return None


def _render_combined_ego3d_video(
    scenario_path: str,
    scenario_rollout: sim_agents_submission_pb2.ScenarioRollouts,
    save_dir: Path,
    n_vis_rollout: int = 1,
    rollout_indices: List[int] | None = None,
    step_current: int = 10,
    n_step: int | None = None,
    panel_width: int = 960,
    panel_height: int = 1080,
    hfov_deg: float = 88.0,
    pitch_deg: float = 6.0,
    fps: int = 20,
    time_upsample: int = 2,
    vis_ghost_gt: bool = False,
    highlight_agent_roles: bool = False,
    flow_preview: Dict[str, np.ndarray] | None = None,
    flow_preview_commit_steps: int = 5,
    draw_flow_preview: bool = True,
    draw_ego_flow_preview: bool = True,
    realistic_colors: bool = True,
    night_mode: bool = False,
    classic_road: bool = False,
    flatten_ground: bool = True,
    bev_auto_zoom: bool = True,
    bev_zoom_margin_m: float = 15.0,
    bev_zoom_min_view_m: float = 70.0,
    bev_zoom_ego_only: bool = False,
    bev_zoom_window_s: Tuple[float, float] | None = None,
    bev_px_per_m: float = 10.0,
    bev_zoom_reference_route: bool = False,
    visible_ego_corridor_m: float | None = None,
    side_by_side: bool = False,
    pip_inset_frac: float = 0.30,
    pip_margin_px: int = 28,
    ego_accent: Tuple[int, int, int] | None = None,
    draw_flow_preview_bev: bool = False,
    agent_accents: Dict[int, Tuple[int, int, int]] | None = None,
    ego_halo: bool = False,
    draw_ego_trail: bool = False,
    draw_fov_wedge: bool = True,
    draw_ego_reference_route: bool = False,
    planner_diagnostics: List[Dict[str, object]] | None = None,
    draw_conflict_overlays: bool = False,
    fan_samples: int = 0,
    fan_at_s: float = 1.0,
    fan_grow_s: float = 0.9,
    fan_hold_s: float = 1.9,
    fan_fade_s: float = 0.5,
    fan_horizon_s: float = 3.0,
    speedo_px: Tuple[int, int] | None = None,
    speedo_scale: float = 1.0,
) -> List[str]:
    """Render combined [ego 3D + BEV] videos for the given rollouts.

    Layout is controlled by ``side_by_side``:
      * ``False`` (default): picture-in-picture -- the BEV fills the whole
        ``panel_width * 2 x panel_height`` frame and the ego view floats as a
        small 16:9 card (``pip_inset_frac`` of the frame width) in the
        bottom-left corner.
      * ``True``: the classic wide [ego 3D | BEV] side-by-side layout.

    With the default ``time_upsample=2`` the 10 Hz scenario is interpolated to
    20 Hz and saved at ``fps=20``: real-time playback of the observation
    followed by the closed-loop rollout. ``n_step`` is derived from the rollout
    length when left as ``None``, so longer-than-8 s rollouts just work.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # output frame is always panel_width*2 x panel_height; the two layouts
    # only differ in how the ego view and the BEV share it
    main_w, main_h = panel_width * 2, panel_height
    if side_by_side:
        ego_w, ego_h = panel_width, panel_height
        bev_aspect = panel_width / panel_height
    else:
        # pip_inset_frac <= 0 disables the dashcam card (BEV-only frame)
        inset_w = 2 * int(round(main_w * max(pip_inset_frac, 0.0) / 2.0))
        inset_h = 2 * int(round(inset_w * 9.0 / 16.0 / 2.0))  # 16:9 card
        ego_w, ego_h = max(inset_w * 2, 16), max(inset_h * 2, 10)
        bev_aspect = main_w / main_h

    scenario = scenario_pb2.Scenario()
    scenario.ParseFromString(_read_single_record_tfrecord(scenario_path))

    # derive the video length from the predicted rollout horizon
    rollout_future_len = max(
        (len(t.center_x) for js in scenario_rollout.joint_scenes for t in js.simulated_trajectories),
        default=0,
    )
    if n_step is None:
        n_step = step_current + 1 + rollout_future_len
    # freeze traffic lights past the recorded scenario window (extended rollout)
    tl_freeze_last = n_step > 91

    gt = get_agent_features_3d(scenario, step_current=step_current)
    mp_xyz, mp_id, mp_type = get_map_features(scenario.map_features)
    tl_lane_state, tl_lane_id = get_traffic_light_features(scenario.dynamic_map_states)

    id2row = {int(a): i for i, a in enumerate(gt["id"])}
    sdc_rows = np.where(gt["role"][:, 0])[0]
    if sdc_rows.size == 0:
        raise RuntimeError(f"No SDC track found in scenario {scenario_path}")
    ego_row = int(sdc_rows[0])
    ego_route_mask = gt["valid"][ego_row, step_current:]
    ego_reference_route_xy = gt["xyz"][ego_row, step_current:, :2][ego_route_mask]

    # per-agent body colors: realistic paints/clothes by default
    ag_color = agent_render_colors(gt["id"], gt["type"], realistic=realistic_colors)
    # highlighted background agents (promo "worlds" panels): body color takes
    # the accent so both the BEV box and the 3D cuboid read in that color
    accent_rows: Dict[int, Tuple[int, int, int]] = {}
    if agent_accents:
        for oid, col in agent_accents.items():
            row = id2row.get(int(oid))
            if row is not None:
                col = tuple(int(c) for c in col)
                accent_rows[row] = col
                ag_color[row] = np.array(col, dtype=ag_color.dtype)

    # BEV panel machinery. The faint ghost-GT trail is optional; the
    # interest/predict role colors are hidden so only the ego stays cyan.
    role_style = None
    if not highlight_agent_roles:
        role_style = [COLOR_CYAN, COLOR_ALUMINIUM_0, COLOR_ALUMINIUM_0]
    # per-panel identity color for the ego: box, FOV wedge, intent line and
    # driven-path trail (used by multi-future side-by-side promo videos)
    ego_color = tuple(int(c) for c in ego_accent) if ego_accent is not None else COLOR_CYAN
    if role_style is not None:
        role_style[0] = ego_color
    night = bool(realistic_colors and night_mode)
    # classic_road keeps the realistic 3D world (night sky, dark asphalt, 3D
    # agents/signals, zebra) but paints the lane markings with the old classic
    # neon palette instead of the muted white/yellow realistic paint.
    use_classic_road = bool(realistic_colors and classic_road)
    # Roadway and sidewalk surface tones for this style.
    style_key = (
        "dark" if not realistic_colors else ("night" if night else "dark_realistic")
    )
    surface = SURFACE_STYLE[style_key]
    bev_canvas = surface["bev_sidewalk"]
    # None -> VisWaymo's default classic (neon) lane palette
    bev_lane_style = None if use_classic_road else (
        REALISTIC_LANE_STYLE_BEV if realistic_colors else None
    )
    vis = VisWaymo(
        scenario_path=scenario_path,
        save_dir=save_dir,
        px_per_m=bev_px_per_m,
        n_step=n_step,
        step_current=step_current,
        vis_ghost_gt=vis_ghost_gt,
        agent_role_style=role_style,
        lane_style=bev_lane_style,
        tl_style=REALISTIC_TL_STYLE if realistic_colors else None,
        canvas_color=bev_canvas,
        road_fill=(surface["bev_road"], ROAD_SURFACE_HALF_W),
        store_map_frames=True,
        tl_realistic=realistic_colors,
        tl_freeze_last=tl_freeze_last,
    )

    zebra_polys = get_crosswalk_polygons(scenario.map_features) if realistic_colors else []
    bump_polys = get_speed_bump_polygons(scenario.map_features) if realistic_colors else []
    if realistic_colors and (zebra_polys or bump_polys):
        # paint the crosswalk/speed-bump stripes onto every BEV map frame once
        painted = [
            (vis._to_pixel(quad[:, :2]), ZEBRA_COLOR)
            for poly in zebra_polys
            for quad in zebra_stripe_quads(poly)
        ] + [
            (vis._to_pixel(quad[:, :2]), BUMP_COLOR)
            for poly in bump_polys
            for quad in zebra_stripe_quads(poly, period_m=0.7, duty=0.5)
        ]
        for frame_img in vis.im_map_frames:
            for quad_px, quad_color in painted:
                cv2.fillConvexPoly(frame_img, quad_px, quad_color, lineType=cv2.LINE_AA)

    renderer = EgoPerspectiveRenderer(
        mp_xyz=mp_xyz,
        mp_type=mp_type,
        mp_id=mp_id,
        lane_style=(
            REALISTIC_LANE_STYLE_EGO
            if (realistic_colors and not use_classic_road)
            else vis.lane_style
        ),
        tl_style=vis.tl_style,
        width=ego_w,
        height=ego_h,
        hfov_deg=hfov_deg,
        pitch_deg=pitch_deg,
        realistic=realistic_colors,
        night=night,
        zebra_polys=zebra_polys,
        bump_polys=bump_polys,
        flatten_ground=flatten_ground,
        road_quads=road_corridor_quads(mp_xyz, mp_type),
        road_color=surface["ego_road"],
        ground_gradient=surface["ego_ground"],
    )

    n_ag = gt["id"].shape[0]
    factor = max(1, int(time_upsample))

    # trajectory-fan overlay data: the first fan_samples rollouts' futures
    fan_xy = None
    if fan_samples > 0:
        S_fan = min(int(fan_samples), len(scenario_rollout.joint_scenes))
        T_fan = int(fan_horizon_s * 10.0)
        T_full = rollout_future_len
        fan_xy = np.full((n_ag, S_fan, T_full, 2), np.nan)
        for s_i in range(S_fan):
            for traj in scenario_rollout.joint_scenes[s_i].simulated_trajectories:
                row = id2row.get(int(traj.object_id))
                if row is None:
                    continue
                m = min(len(traj.center_x), T_full)
                fan_xy[row, s_i, :m, 0] = np.asarray(traj.center_x)[:m]
                fan_xy[row, s_i, :m, 1] = np.asarray(traj.center_y)[:m]
    video_paths: List[str] = []
    # Which rollout samples to render: an explicit list (e.g. [2] to render
    # only rollout_02) or the first n_vis_rollout.
    n_available = len(scenario_rollout.joint_scenes)
    if rollout_indices is not None:
        render_indices = [i for i in rollout_indices if 0 <= i < n_available]
    else:
        render_indices = list(range(min(n_vis_rollout, n_available)))

    for i_rollout in render_indices:
        trajs = scenario_rollout.joint_scenes[i_rollout].simulated_trajectories
        rollout_conflicts: Dict[int, Dict[str, object]] = {}
        if draw_conflict_overlays and planner_diagnostics:
            rollout_conflicts = {
                int(row["step_2hz"]): row
                for row in planner_diagnostics
                if int(row.get("rollout_group", -1)) == i_rollout
                and row.get("leader_kind") == "crossing"
                and row.get("conflict_point_xy") is not None
            }

        # -------- full [n_ag, n_step] sequences: GT history + predicted future
        seq_valid = np.zeros((n_ag, n_step), dtype=bool)
        seq_xyz = np.zeros((n_ag, n_step, 3), dtype=np.float64)
        seq_yaw = np.zeros((n_ag, n_step), dtype=np.float64)
        hist = slice(0, step_current + 1)
        seq_valid[:, hist] = gt["valid"][:, hist]
        seq_xyz[:, hist] = gt["xyz"][:, hist]
        seq_yaw[:, hist] = gt["yaw"][:, hist]
        for traj in trajs:
            row = id2row.get(int(traj.object_id))
            if row is None:
                continue
            fut_xyz = np.stack(
                [
                    np.asarray(traj.center_x),
                    np.asarray(traj.center_y),
                    np.asarray(traj.center_z),
                ],
                axis=-1,
            )
            n_fut = min(fut_xyz.shape[0], n_step - (step_current + 1))
            seq_valid[row, step_current + 1 : step_current + 1 + n_fut] = True
            seq_xyz[row, step_current + 1 : step_current + 1 + n_fut] = fut_xyz[:n_fut]
            seq_yaw[row, step_current + 1 : step_current + 1 + n_fut] = np.asarray(
                traj.heading
            )[:n_fut]

        # -------- de-jitter the observed history. WOMD GT tracks carry
        # perception noise, short in-track dropouts and mid-window track
        # starts, which plays back as a stuttering, flickering first second
        # next to the smooth model rollout. Per agent: fill interior gaps by
        # interpolation, hold late-appearing tracks at their first observed
        # pose from t=0 (no pop-in), and lightly smooth the observed window
        # with a small look-ahead into the rollout so the track stays
        # continuous across the handover step.
        hist_end = step_current + 1
        for row in range(n_ag):
            v = seq_valid[row]
            if not v[:hist_end].any():
                continue
            idx = np.flatnonzero(v)
            first, last = int(idx[0]), int(idx[-1])
            gaps = np.flatnonzero(~v)
            gaps = gaps[(gaps > first) & (gaps < last)]
            if gaps.size:
                yaw_ref = np.unwrap(seq_yaw[row, idx])
                for k in range(3):
                    seq_xyz[row, gaps, k] = np.interp(gaps, idx, seq_xyz[row, idx, k])
                seq_yaw[row, gaps] = np.interp(gaps, idx, yaw_ref)
                seq_valid[row, gaps] = True
            if 0 < first <= step_current:
                seq_xyz[row, :first] = seq_xyz[row, first]
                seq_yaw[row, :first] = seq_yaw[row, first]
                seq_valid[row, :first] = True
                first = 0
            lo, hi = first, min(hist_end + 4, last + 1)
            if hi - lo >= 3:
                stop = min(hist_end, hi)
                xy_s = _smooth_series(seq_xyz[row, lo:hi, :2], window=5)
                yaw_s = _smooth_series(np.unwrap(seq_yaw[row, lo:hi]), window=5)
                seq_xyz[row, lo:stop, :2] = xy_s[: stop - lo]
                seq_yaw[row, lo:stop] = yaw_s[: stop - lo]

        # Promo crops can focus on the interaction corridor around the ego
        # route. Apply the same spatial support used by the collision audit so
        # rendered agents and audited agents are exactly aligned.
        if visible_ego_corridor_m is not None:
            ego_path = seq_xyz[ego_row, seq_valid[ego_row], :2]
            if ego_path.size:
                for row in range(n_ag):
                    if row == ego_row:
                        continue
                    valid_steps = np.flatnonzero(seq_valid[row])
                    if valid_steps.size == 0:
                        continue
                    distance = np.linalg.norm(
                        seq_xyz[row, valid_steps, None, :2]
                        - ego_path[None, :, :],
                        axis=-1,
                    ).min()
                    if distance > visible_ego_corridor_m:
                        seq_valid[row] = False

        # -------- smooth ego camera trajectory (10 Hz), then upsample
        ego_xyz, ego_yaw_seq = _fill_invalid_steps(
            seq_valid[ego_row], seq_xyz[ego_row], seq_yaw[ego_row]
        )
        ego_yaw_seq = np.unwrap(ego_yaw_seq)
        cam_xy = _smooth_series(ego_xyz[:, :2], window=5)
        cam_z = _smooth_series(ego_xyz[:, 2:3], window=15)
        cam_yaw10 = _smooth_series(ego_yaw_seq, window=7)
        cam_xyz10 = np.concatenate([cam_xy, cam_z], axis=-1)
        _, cam_xyz_up, cam_yaw_up = _upsample_sequence(
            np.ones((1, n_step), dtype=bool),
            cam_xyz10[None],
            cam_yaw10[None],
            factor,
        )
        cam_xyz_up = cam_xyz_up[0]
        cam_yaw_up = cam_yaw_up[0]

        # -------- upsampled agent sequences for both panels
        up_valid, up_xyz, up_yaw = _upsample_sequence(seq_valid, seq_xyz, seq_yaw, factor)
        n_frame = up_valid.shape[1]

        # -------- static BEV crop covering all motion in this rollout, so the
        # right panel zooms onto the action instead of showing the whole map
        bev_roi = None
        # ego_only frames tightly on the ego's own path so its maneuver reads
        # big, instead of shrinking inside a whole-intersection view.
        if bev_zoom_reference_route and ego_reference_route_xy.size:
            zoom_points = ego_reference_route_xy
        elif bev_zoom_ego_only:
            zoom_pts_mask = np.zeros_like(seq_valid)
            zoom_pts_mask[ego_row] = seq_valid[ego_row]
            if bev_zoom_window_s is not None:
                # frame the camera on the ego's path inside [t0, t1] only,
                # so a replay excerpt renders natively tight instead of
                # being crop-upscaled in post
                k0 = max(0, int(round(bev_zoom_window_s[0] * 10.0)))
                k1 = min(seq_valid.shape[1], int(round(bev_zoom_window_s[1] * 10.0)) + 1)
                win = np.zeros(seq_valid.shape[1], dtype=bool)
                win[k0:k1] = True
                zoom_pts_mask &= win[None, :]
            zoom_points = seq_xyz[zoom_pts_mask][:, :2]
        else:
            zoom_pts_mask = seq_valid
            zoom_points = seq_xyz[zoom_pts_mask][:, :2]
        if bev_auto_zoom and zoom_points.size:
            all_px = vis._to_pixel(zoom_points)
            map_h, map_w = vis.im_gt_blended[0].shape[:2]
            bev_roi = _compute_bev_roi(
                all_px,
                img_w=map_w,
                img_h=map_h,
                aspect=bev_aspect,
                margin_px=bev_zoom_margin_m * vis.px_per_m,
                min_size_px=bev_zoom_min_view_m * vis.px_per_m,
            )

        # -------- pedestrian gait: phase from distance walked, amplitude
        # from speed so standing agents rest in A-pose
        frame_dt = 1.0 / (10.0 * factor)
        disp = np.linalg.norm(np.diff(up_xyz[:, :, :2], axis=1), axis=-1)
        disp = disp * (up_valid[:, 1:] & up_valid[:, :-1])
        disp = np.concatenate([disp[:, :1], disp], axis=1)  # [n_ag, n_frame]
        gait_amp = np.clip((disp / frame_dt) / 1.5, 0.0, 1.0)
        gait_amp = _smooth_series(gait_amp.T, window=9).T
        gait_phase = np.cumsum(disp / 0.55 * np.pi, axis=1)
        ag_anim = np.stack([gait_phase, gait_amp], axis=-1)  # [n_ag, n_frame, 2]

        # -------- per-agent 2 s flow preview mapped to renderer rows
        prev_traj = prev_valid = preview_color = None
        if draw_flow_preview and flow_preview is not None:
            n_block = flow_preview["traj"].shape[2]
            n_pts = flow_preview["traj"].shape[3]
            prev_traj = np.zeros((n_ag, n_block, n_pts, 2), dtype=np.float64)
            prev_valid = np.zeros((n_ag, n_block), dtype=bool)
            for j, oid in enumerate(flow_preview["object_id"]):
                row = id2row.get(int(oid))
                if row is None:
                    continue
                prev_traj[row] = flow_preview["traj"][j, i_rollout]
                prev_valid[row] = flow_preview["valid"][j, i_rollout]
            if realistic_colors:
                # uniform HUD-ish light line; the ego intent line stays cyan
                preview_color = np.tile(
                    np.array(INTENT_LINE_COLOR, dtype=np.uint8), (n_ag, 1)
                )
            else:
                preview_color = np.clip(
                    ag_color.astype(np.float64) * 0.55 + 255.0 * 0.45, 0, 255
                ).astype(np.uint8)
            preview_color[ego_row] = ego_color
            if not draw_ego_flow_preview:
                prev_valid[ego_row] = False

        # -------- compose combined frames
        frames: List[np.ndarray] = []
        for k in range(n_frame):
            t10 = k // factor  # 10 Hz step this frame belongs to
            future10 = t10 - (step_current + 1)
            conflict_event = None
            conflict_row = None
            conflict_color = None
            if future10 >= 0:
                planner_step = future10 // max(1, int(flow_preview_commit_steps))
                conflict_event = rollout_conflicts.get(planner_step)
            if conflict_event is not None:
                blocker_id = conflict_event.get("blocker_id")
                conflict_row = id2row.get(int(blocker_id)) if blocker_id is not None else None
                conflict_color = {
                    0: (72, 166, 244),
                    1: (190, 102, 238),
                    2: (105, 205, 118),
                }.get(int(conflict_event.get("blocker_type", -1)), (96, 196, 242))
            frame_ag_color = ag_color.copy()
            if conflict_row is not None and conflict_color is not None:
                frame_ag_color[conflict_row] = np.asarray(
                    conflict_color, dtype=frame_ag_color.dtype
                )

            # current committed 2 s preview block for this frame. Points the
            # agent has already traversed within the block are trimmed and the
            # line is anchored at the agent's live position, so the intent
            # always extends forward instead of trailing one step behind.
            k_preview_pts = k_preview_valid = None
            if prev_traj is not None and t10 > step_current:
                commit = max(1, int(flow_preview_commit_steps))
                fut10 = t10 - (step_current + 1)
                block = min(fut10 // commit, prev_traj.shape[1] - 1)
                n_pts = prev_traj.shape[2]
                pos_in_block = k / factor - (step_current + 1) - block * commit
                start = int(np.clip(np.floor(pos_in_block) + 1, 0, n_pts - 1))
                k_preview_valid = prev_valid[:, block] & up_valid[:, k]
                line_xy = np.concatenate(
                    [up_xyz[:, k, :2][:, None], prev_traj[:, block, start:]], axis=1
                )
                z_line = up_xyz[:, k, 2] - gt["size"][:, 2] / 2.0 + 0.15
                k_preview_pts = np.concatenate(
                    [
                        line_xy,
                        np.repeat(z_line[:, None, None], line_xy.shape[1], axis=1),
                    ],
                    axis=-1,
                )

            ego_view = renderer.render_frame(
                ego_pos=cam_xyz_up[k],
                ego_yaw=float(cam_yaw_up[k]),
                ego_size=gt["size"][ego_row],
                ag_valid=up_valid[:, k],
                ag_xyz=up_xyz[:, k],
                ag_yaw=up_yaw[:, k],
                ag_size=gt["size"],
                ag_color=frame_ag_color,
                ag_type=gt["type"],
                ego_index=ego_row,
                tl_state=_tl_at(tl_lane_state, t10, tl_freeze_last),
                tl_lane_id=_tl_at(tl_lane_id, t10, tl_freeze_last),
                ag_anim=ag_anim[:, k],
                preview_pts=k_preview_pts,
                preview_valid=k_preview_valid,
                preview_color=preview_color,
            )

            # BEV: map (+ optional ghost-GT) background of the floor step, with
            # the agent layer (GT history, then simulation) at the de-jittered
            # interpolated pose every frame -- in both palettes. Baking the raw
            # 10 Hz GT boxes into the background (old classic path) made the
            # observed first second jump every other frame.
            if not vis_ghost_gt:
                bev = vis.im_map_frames[t10].copy()
                if draw_ego_reference_route and ego_reference_route_xy.shape[0] >= 2:
                    route_layer = bev.copy()
                    _draw_dashed_polyline(
                        route_layer,
                        vis._to_pixel(ego_reference_route_xy),
                        color=tuple(int(c * 0.82) for c in ego_color),
                        thickness=3,
                    )
                    cv2.addWeighted(route_layer, 0.72, bev, 0.28, 0, dst=bev)
                if conflict_event is not None and conflict_color is not None:
                    conflict_xy = np.asarray(
                        conflict_event["conflict_point_xy"], dtype=np.float64
                    )
                    center_px = tuple(vis._to_pixel(conflict_xy[None])[0])
                    zone_layer = bev.copy()
                    radius_px = max(8, int(round(2.3 * vis.px_per_m)))
                    cv2.circle(
                        zone_layer,
                        center_px,
                        radius_px,
                        conflict_color,
                        thickness=-1,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.addWeighted(zone_layer, 0.22, bev, 0.78, 0, dst=bev)
                    cv2.circle(
                        bev,
                        center_px,
                        radius_px,
                        conflict_color,
                        thickness=3,
                        lineType=cv2.LINE_AA,
                    )
                    if (
                        conflict_row is not None
                        and k_preview_pts is not None
                        and bool(k_preview_valid[conflict_row])
                    ):
                        cv2.polylines(
                            bev,
                            [vis._to_pixel(k_preview_pts[conflict_row, :, :2])],
                            isClosed=False,
                            color=conflict_color,
                            thickness=4,
                            lineType=cv2.LINE_AA,
                        )
                if (ego_accent is not None or draw_ego_trail) and k > 0:
                    # driven-path trail in the panel's accent color
                    tv = up_valid[ego_row, : k + 1]
                    trail = up_xyz[ego_row, : k + 1, :2][tv]
                    if trail.shape[0] >= 2:
                        cv2.polylines(
                            bev,
                            [vis._to_pixel(trail)],
                            isClosed=False,
                            color=tuple(int(c * 0.92) for c in ego_color),
                            thickness=5,
                            lineType=cv2.LINE_AA,
                        )
                if accent_rows and k > 0:
                    for a_row, a_col in accent_rows.items():
                        tv = up_valid[a_row, : k + 1]
                        trail = up_xyz[a_row, : k + 1, :2][tv]
                        if trail.shape[0] >= 2:
                            cv2.polylines(
                                bev,
                                [vis._to_pixel(trail)],
                                isClosed=False,
                                color=tuple(int(c * 0.92) for c in a_col),
                                thickness=5,
                                lineType=cv2.LINE_AA,
                            )
                if realistic_colors:
                    _draw_bev_agents(
                        bev,
                        vis,
                        up_valid[:, k],
                        up_xyz[:, k, :2],
                        up_yaw[:, k],
                        gt["size"],
                        frame_ag_color,
                        ego_row,
                        ego_color=ego_color,
                    )
                else:
                    vis._draw_agents(
                        [bev],
                        up_valid[:, k : k + 1],
                        up_xyz[:, k : k + 1, :2],
                        up_yaw[:, k : k + 1, None],
                        gt["size"],
                        gt["role"],
                    )
            else:
                bev = vis.im_gt_blended[t10].copy()
                if k > step_current * factor:
                    vis._draw_agents(
                        [bev],
                        up_valid[:, k : k + 1],
                        up_xyz[:, k : k + 1, :2],
                        up_yaw[:, k : k + 1, None],
                        gt["size"],
                        gt["role"],
                    )
            if draw_flow_preview_bev:
                _draw_bev_flow_preview(
                    image=bev,
                    vis=vis,
                    preview_points=k_preview_pts,
                    preview_valid=k_preview_valid,
                    ego_row=ego_row,
                    ego_color=ego_color,
                )
            if ego_halo:
                # "AV under test" marker: double ring around the ego
                c_px = tuple(vis._to_pixel(cam_xyz_up[k, :2][None])[0])
                r_px = int(3.4 * vis.px_per_m)
                cv2.circle(bev, c_px, r_px, ego_color, 3, cv2.LINE_AA)
                cv2.circle(bev, c_px, r_px + 8, tuple(int(c * 0.55) for c in ego_color), 2, cv2.LINE_AA)
            if draw_fov_wedge:
                _draw_fov_wedge(
                    bev,
                    vis,
                    ego_xy=cam_xyz_up[k, :2],
                    ego_yaw=float(cam_yaw_up[k]),
                    hfov_rad=renderer.hfov,
                    color=ego_color,
                )
            fan_now = (
                fan_xy is not None
                and k == int(round(fan_at_s * 10.0)) * factor
            )
            bev_full_for_fan = bev.copy() if fan_now else None
            if bev_roi is not None:
                rx0, rx1, ry0, ry1 = bev_roi
                bev = bev[ry0:ry1, rx0:rx1]

            if side_by_side:
                bev_panel = _resize_letterbox(bev, panel_width, panel_height)
                frame = np.zeros((main_h, main_w, 3), dtype=np.uint8)
                frame[:, :panel_width] = ego_view
                frame[:, panel_width:] = bev_panel
                frame[:, panel_width - 2 : panel_width + 2] = (
                    (18, 19, 22) if night else (40, 40, 44)
                )
            else:
                # BEV fills the frame; the ego view floats as a dashcam card.
                # When the motion crop is narrower than 16:9 (e.g. a straight
                # highway) the margins continue in the asphalt canvas color
                # instead of black pillarbox bars.
                frame = _resize_letterbox(
                    bev, main_w, main_h, fill=bev_canvas or (0, 0, 0)
                )
                if inset_w > 0:
                    inset = cv2.resize(
                        ego_view, (inset_w, inset_h), interpolation=cv2.INTER_AREA
                    )
                    _overlay_pip_inset(frame, inset, margin=pip_margin_px)
            if speedo_px is not None:
                kmh = 0.0
                if k > 0:
                    kmh = float(
                        np.linalg.norm(cam_xyz_up[k, :2] - cam_xyz_up[k - 1, :2])
                        * 10.0
                        * factor
                        * 3.6
                    )
                _draw_speedo(frame, speedo_px, kmh, size=speedo_scale)
            frames.append(frame)

            # freeze time at fan_at_s and grow a per-agent future-trajectory
            # fan (the sampled distribution), hold, then fade before resuming
            if fan_now:
                n_grow = int(round(fan_grow_s * fps))
                n_hold = int(round(fan_hold_s * fps))
                n_fade = int(round(fan_fade_s * fps))
                i0 = max(0, int(round((fan_at_s - 1.1) * 10.0)))
                fan_win = fan_xy[:, :, i0 : i0 + int(fan_horizon_s * 10.0)]
                T_fan = fan_win.shape[2]
                fan_rows = [
                    r
                    for r in range(n_ag)
                    if up_valid[r, k]
                    and np.isfinite(fan_win[r, :, 0, 0]).any()
                    and np.nanmax(
                        np.linalg.norm(fan_win[r] - fan_win[r, :, :1], axis=-1)
                    )
                    > 1.5
                ]
                for e in range(n_grow + n_hold + n_fade):
                    if e < n_grow:
                        reveal = max(2, int(np.ceil((e + 1) / n_grow * T_fan)))
                        alpha = 0.72 * (e + 1) / n_grow
                    elif e < n_grow + n_hold:
                        reveal, alpha = T_fan, 0.72
                    else:
                        reveal = T_fan
                        alpha = 0.72 * (1.0 - (e + 1 - n_grow - n_hold) / max(1, n_fade))
                    lay = bev_full_for_fan.copy()
                    for r in fan_rows:
                        col = (
                            ego_color
                            if r == ego_row
                            else accent_rows.get(r, (208, 218, 232))
                        )
                        anchor = up_xyz[r, k, :2]
                        for s_i in range(fan_win.shape[1]):
                            pts = fan_win[r, s_i, :reveal]
                            pts = pts[np.isfinite(pts[:, 0])]
                            if pts.shape[0] < 2:
                                continue
                            line = np.concatenate([anchor[None], pts], axis=0)
                            cv2.polylines(
                                lay,
                                [vis._to_pixel(line)],
                                isClosed=False,
                                color=col,
                                thickness=3,
                                lineType=cv2.LINE_AA,
                            )
                    mix = cv2.addWeighted(
                        lay,
                        float(np.clip(alpha, 0, 1)),
                        bev_full_for_fan,
                        float(np.clip(1 - alpha, 0, 1)),
                        0,
                    )
                    if bev_roi is not None:
                        rx0, rx1, ry0, ry1 = bev_roi
                        mix = mix[ry0:ry1, rx0:rx1]
                    if side_by_side:
                        f2 = np.zeros((main_h, main_w, 3), dtype=np.uint8)
                        f2[:, :panel_width] = ego_view
                        f2[:, panel_width:] = _resize_letterbox(mix, panel_width, panel_height)
                        f2[:, panel_width - 2 : panel_width + 2] = (
                            (18, 19, 22) if night else (40, 40, 44)
                        )
                    else:
                        f2 = _resize_letterbox(mix, main_w, main_h, fill=bev_canvas or (0, 0, 0))
                        if inset_w > 0:
                            _overlay_pip_inset(f2, inset, margin=pip_margin_px)
                    if speedo_px is not None:
                        kmh = float(
                            np.linalg.norm(cam_xyz_up[k, :2] - cam_xyz_up[k - 1, :2])
                            * 10.0 * factor * 3.6
                        ) if k > 0 else 0.0
                        _draw_speedo(f2, speedo_px, kmh, size=speedo_scale)
                    frames.append(f2)

        out_path = (save_dir / f"rollout_{i_rollout:02d}.mp4").as_posix()
        save_images_to_mp4(frames, out_path, fps=fps)
        video_paths.append(out_path)

    return video_paths


def render_evaluation_video(
    scenario_path: str,
    scenario_rollout: sim_agents_submission_pb2.ScenarioRollouts,
    save_dir: Path,
    n_vis_rollout: int,
    vis_ghost_gt: bool,
    flow_preview: Dict[str, np.ndarray],
    flow_preview_commit_steps: int,
) -> List[str]:
    """Render the canonical dark-realistic evaluation videos.

    Each output is a single BEV-first MP4 with an ego-view 3D inset. The
    model's current two-second prediction is always shown in both views.
    ``vis_ghost_gt`` controls only the optional translucent GT overlay.
    """
    if flow_preview is None:
        raise ValueError("Evaluation video rendering requires the 2s Flow preview.")
    return _render_combined_ego3d_video(
        scenario_path=scenario_path,
        scenario_rollout=scenario_rollout,
        save_dir=save_dir,
        n_vis_rollout=n_vis_rollout,
        vis_ghost_gt=vis_ghost_gt,
        flow_preview=flow_preview,
        flow_preview_commit_steps=flow_preview_commit_steps,
        draw_flow_preview=True,
        draw_ego_flow_preview=True,
        realistic_colors=True,
        night_mode=False,
        classic_road=False,
        flatten_ground=True,
        bev_auto_zoom=True,
        side_by_side=False,
        draw_flow_preview_bev=True,
    )
