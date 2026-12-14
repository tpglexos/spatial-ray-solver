"""
spatial_ray_solver.solver — Multi-Sensor 3D Geometric & Kinematic Ray-Solver.

Fuses monocular optical rays (from Optic Nerve) with secondary physical sensors:
  - Mode A (optical_fresnel_doppler):
      Optical Ray ∩ Wi-Fi CSI Fresnel Ellipsoids + Cross-Doppler + optical angular rate.
      Resolves complete visual occlusion ("entropy_spike") without losing tracks or swapping IDs.
  - Mode B (multi_camera_triangulation):
      Multi-Camera Ray ∩ Ray 3D closest-midpoint triangulation with kinematic association.
  - Mode C (optical_tof_range):
      Optical Ray ∩ ToF Range Sphere analytical intersection.

100% pure CPU / NumPy, zero GPU dependencies.
"""
from __future__ import annotations

import base64
import ctypes
import itertools
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import (
    CameraNode,
    FresnelLinkNode,
    ToFNode,
    intersect_ray_with_fresnel,
    intersect_ray_with_tof,
    triangulate_rays,
)

GEO60_DESC_BYTES: int = 128
STRUCTURAL_DIST_DEGRADED: int = 280

# Physical radius-of-gyration / apparent half-height priors (meters) by ray_traffic class_id:
#   1: pedestrian, 2: vehicle_sedan, 3: cyclist_moto
CLASS_RG_METERS: Dict[int, float] = {
    1: 0.44,
    2: 1.05,
    3: 0.62,
}
CLASS_NAME_TO_ID: Dict[str, int] = {
    "pedestrian": 1,
    "person": 1,
    "vehicle": 2,
    "car": 2,
    "sedan": 2,
    "vehicle_sedan": 2,
    "cyclist": 3,
    "bike": 3,
    "motorcycle": 3,
    "cyclist_moto": 3,
}

_LIBGEO60_CACHE: Dict[str, Optional[ctypes.CDLL]] = {}


def _get_optional_libgeo60(lib_path: Optional[str | Path] = None) -> Optional[ctypes.CDLL]:
    resolved = str(lib_path) if lib_path is not None else os.environ.get("GEO60_LIB_PATH", "").strip()
    if not resolved:
        return None
    if resolved in _LIBGEO60_CACHE:
        return _LIBGEO60_CACHE[resolved]
    p = Path(resolved)
    if not p.is_file():
        _LIBGEO60_CACHE[resolved] = None
        return None
    try:
        lib = ctypes.CDLL(str(p))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        fn = getattr(lib, "geo60_distance_128", None)
        if fn is None:
            _LIBGEO60_CACHE[resolved] = None
            return None
        fn.argtypes = [u8p, u8p, ctypes.c_uint8]
        fn.restype = ctypes.c_uint32
        _LIBGEO60_CACHE[resolved] = lib
        return lib
    except OSError:
        _LIBGEO60_CACHE[resolved] = None
        return None


def decode_shape_descriptor_128(
    shape_desc: Optional[np.ndarray | bytes | bytearray | Sequence[int]] = None,
    shape_desc_b64: Optional[str] = None,
) -> Optional[np.ndarray]:
    """Decode a 128-byte uint8 shape descriptor from raw array/bytes or base64 string."""
    if shape_desc is not None:
        if isinstance(shape_desc, (bytes, bytearray, memoryview)):
            raw = np.frombuffer(shape_desc, dtype=np.uint8)
        else:
            raw = np.asarray(shape_desc, dtype=np.uint8)
        if raw.shape == (GEO60_DESC_BYTES,):
            return np.ascontiguousarray(raw, dtype=np.uint8)
        raise ValueError(f"Expected 128-byte shape descriptor, got shape {raw.shape}")

    if shape_desc_b64:
        decoded = base64.b64decode(shape_desc_b64.strip())
        if len(decoded) != GEO60_DESC_BYTES:
            raise ValueError(f"Expected 128 decoded bytes for shape_desc_b64, got {len(decoded)}")
        return np.ascontiguousarray(np.frombuffer(decoded, dtype=np.uint8), dtype=np.uint8)

    return None


def descriptor_l1_distance(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    lib_path: Optional[str | Path] = None,
) -> int:
    """
    Compute Geo60 128-byte descriptor distance (`Slot-0` weighted integer L1 when headers
    carry `OP_UNIFIED_V4_128 = 0x01`, falling back to flat uint8 L1 otherwise).
    Uses `libgeo60.so` via `GEO60_LIB_PATH`/`lib_path` if available, else pure NumPy.
    """
    a = np.ascontiguousarray(desc_a, dtype=np.uint8)
    b = np.ascontiguousarray(desc_b, dtype=np.uint8)
    if a.shape != (GEO60_DESC_BYTES,) or b.shape != (GEO60_DESC_BYTES,):
        raise ValueError("Descriptors must have shape (128,)")

    lib = _get_optional_libgeo60(lib_path)
    if lib is not None and int(a[0]) == 1 and int(b[0]) == 1:
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(lib.geo60_distance_128(a.ctypes.data_as(u8p), b.ctypes.data_as(u8p), 0))

    if int(a[0]) == 1 and int(b[0]) == 1 and (int(a[1]) + int(a[2]) + int(a[3])) == 16:
        diff = np.abs(a.astype(np.int32) - b.astype(np.int32))
        d1 = int(diff[8:40].sum())
        d2 = int(diff[40:56].sum())
        d3 = int(diff[56:64].sum())
        d_fine = int(diff[64:96].sum())
        d_tail = int(diff[96:128].sum())

        w1 = (int(a[1]) + int(b[1])) >> 1
        w2 = (int(a[2]) + int(b[2])) >> 1
        w3 = (int(a[3]) + int(b[3])) >> 1
        w_sum = w1 + w2 + w3
        if w_sum < 16:
            w1 += 16 - w_sum
        elif w_sum > 16:
            w1 = max(0, w1 - (w_sum - 16))
        return ((w1 * d1 + w2 * d2 + w3 * d3) >> 4) + ((d_fine * 56) >> 8) + ((d_tail * 44) >> 8)

    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).sum())


def _min_cost_assignment(cost_mat: np.ndarray) -> Tuple[int, ...]:
    """
    Exact O(N^2 * M) Hungarian shortest-augmenting-path bipartite assignment
    for N <= M rectangular cost matrices (zero external dependencies, order-invariant).
    """
    n_rows, n_cols = cost_mat.shape
    if n_rows == 0:
        return ()
    if n_rows > n_cols:
        return tuple(int(np.argmin(cost_mat[r])) for r in range(n_rows))

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, 1e18, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        row_i = cost_mat[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = 1e18
            j1 = 0
            cur_row = cost_mat[i0 - 1] if i0 != i else row_i
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    ans = [0] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            ans[int(p[j]) - 1] = j - 1
    return tuple(ans)


# ---------------------------------------------------------------------------
# Input Observations & Global Track State
# ---------------------------------------------------------------------------

@dataclass
class OpticalRayObservation:
    """Single optical ray measurement emitted by an Optic Nerve camera node."""

    camera_id: str
    ray_azimuth_deg: float
    ray_elevation_deg: float = 0.0
    angular_vel_deg_s: Optional[float] = None
    entropy_spike: bool = False
    local_track_id: Optional[int] = None
    label: Optional[str] = None
    confidence: Optional[float] = None
    timestamp_ms: int = 0
    angular_vel_el_deg_s: Optional[float] = None
    shape_desc_b64: Optional[str] = None
    shape_desc: Optional[np.ndarray] = None
    proto_class_id: Optional[int] = None
    orientation_sector: Optional[int] = None
    structural_dist: Optional[int] = None
    raw_area: Optional[int] = None
    raw_rg_q8: Optional[int] = None
    bbox_height_norm: Optional[float] = None

    def __post_init__(self) -> None:
        if self.shape_desc is not None or self.shape_desc_b64 is not None:
            self.shape_desc = decode_shape_descriptor_128(self.shape_desc, self.shape_desc_b64)
        if self.orientation_sector is not None:
            self.orientation_sector = int(self.orientation_sector) % 16
        if self.proto_class_id is None and self.label:
            self.proto_class_id = CLASS_NAME_TO_ID.get(str(self.label).strip().lower())


@dataclass
class FresnelObservation:
    """Single bistatic Wi-Fi CSI Fresnel path-length + Doppler peak measurement."""

    link_id: str
    path_length_m: float
    doppler_hz: Optional[float] = None
    timestamp_ms: int = 0


@dataclass
class ToFObservation:
    """Single range measurement from a ToF / UWB / Radar node."""

    sensor_id: str
    range_m: float
    radial_vel_m_s: Optional[float] = None
    timestamp_ms: int = 0


@dataclass
class GlobalTrack:
    """World-coordinate 3D kinematic track maintained by SpatialRaySolver."""

    global_track_id: str
    pos: np.ndarray  # shape (3,) [x, y, z] in meters
    vel: np.ndarray  # shape (3,) [vx, vy, vz] in m/s
    label: Optional[str] = None
    confidence: float = 0.0
    fusion_mode: str = "init"
    occluded: bool = False
    residual_m: float = 0.0
    last_update_ms: int = 0
    age_frames: int = 1
    missed_frames: int = 0
    shape_desc: Optional[np.ndarray] = None
    proto_class_id: Optional[int] = None
    orientation_sector: Optional[int] = None
    structural_dist: Optional[int] = None
    ema_rg_q8: Optional[float] = None

    def predict(self, dt_s: float) -> np.ndarray:
        return self.pos + self.vel * float(dt_s)

    def update(
        self,
        meas_pos: np.ndarray,
        dt_s: float,
        alpha: float = 0.58,
        beta: float = 0.24,
        label: Optional[str] = None,
        confidence: Optional[float] = None,
        fusion_mode: str = "",
        occluded: bool = False,
        residual_m: float = 0.0,
        timestamp_ms: int = 0,
        shape_desc: Optional[np.ndarray] = None,
        proto_class_id: Optional[int] = None,
        orientation_sector: Optional[int] = None,
        structural_dist: Optional[int] = None,
        raw_rg_q8: Optional[int] = None,
    ) -> None:
        dt = max(float(dt_s), 1e-4)
        pred = self.predict(dt)
        innov = np.asarray(meas_pos, dtype=np.float64) - pred
        self.pos = pred + alpha * innov
        dv = (beta / dt) * innov
        if self.age_frames >= 3:
            max_dv = 6.0 * dt
            dv_norm = float(np.linalg.norm(dv))
            if dv_norm > max_dv > 0.0:
                dv = dv * (max_dv / dv_norm)
        self.vel = self.vel + dv
        if label:
            self.label = label
        if confidence is not None:
            self.confidence = float(confidence)
        if fusion_mode:
            self.fusion_mode = fusion_mode
        self.occluded = bool(occluded)
        self.residual_m = float(residual_m)
        self.last_update_ms = int(timestamp_ms)
        self.age_frames += 1
        self.missed_frames = 0

        if structural_dist is not None:
            self.structural_dist = int(structural_dist)
        degraded = (structural_dist is not None) and (int(structural_dist) > STRUCTURAL_DIST_DEGRADED)
        if not degraded and not occluded:
            if shape_desc is not None:
                self.shape_desc = np.ascontiguousarray(shape_desc, dtype=np.uint8)
            if proto_class_id is not None:
                self.proto_class_id = int(proto_class_id)
            if orientation_sector is not None:
                self.orientation_sector = int(orientation_sector) % 16
            if raw_rg_q8 is not None and raw_rg_q8 > 0:
                if self.ema_rg_q8 is None:
                    self.ema_rg_q8 = float(raw_rg_q8)
                else:
                    self.ema_rg_q8 = 0.7 * self.ema_rg_q8 + 0.3 * float(raw_rg_q8)

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "global_track_id": self.global_track_id,
            "x": round(float(self.pos[0]), 4),
            "y": round(float(self.pos[1]), 4),
            "z": round(float(self.pos[2]), 4),
            "vx": round(float(self.vel[0]), 4),
            "vy": round(float(self.vel[1]), 4),
            "vz": round(float(self.vel[2]), 4),
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "fusion_mode": self.fusion_mode,
            "occluded": self.occluded,
            "residual_m": round(float(self.residual_m), 4),
            "age_frames": self.age_frames,
            "timestamp_ms": self.last_update_ms,
        }
        if self.proto_class_id is not None:
            out["proto_class_id"] = int(self.proto_class_id)
        if self.orientation_sector is not None:
            out["orientation_sector"] = int(self.orientation_sector)
        if self.structural_dist is not None:
            out["structural_dist"] = int(self.structural_dist)
        return out


@dataclass
class FrameSolution:
    """Result of a single SpatialRaySolver.solve_frame() call."""

    tracks: List[GlobalTrack]
    fusion_mode: str
    occluded: bool
    latency_us: float
    frame_idx: int = 0


# ---------------------------------------------------------------------------
# SpatialRaySolver
# ---------------------------------------------------------------------------

class SpatialRaySolver:
    """
    Pure-CPU multi-sensor geometric & kinematic solver.

    Maintains global 3D tracks (x, y, z, vx, vy, vz) and fuses incoming optical rays
    with Wi-Fi CSI Fresnel links, secondary cameras, or ToF range sensors.
    """

    def __init__(
        self,
        cameras: Sequence[CameraNode] = (),
        fresnel_links: Sequence[FresnelLinkNode] = (),
        tof_sensors: Sequence[ToFNode] = (),
        r_min_m: float = 0.5,
        r_max_m: float = 12.0,
        r_step_m: float = 0.05,
        sigma_fresnel_m: float = 0.25,
        sigma_doppler_hz: float = 3.6,
        sigma_ang_vel_deg_s: float = 6.0,
        sigma_kin_m: float = 0.35,
        sigma_shape_l1: float = 420.0,
        sigma_sector: float = 1.5,
        max_missed_frames: int = 15,
        geo60_lib_path: Optional[str | Path] = None,
    ) -> None:
        self.cameras: Dict[str, CameraNode] = {c.camera_id: c for c in cameras}
        self.fresnel_links: Dict[str, FresnelLinkNode] = {l.link_id: l for l in fresnel_links}
        self.tof_sensors: Dict[str, ToFNode] = {t.sensor_id: t for t in tof_sensors}

        n_steps = max(2, int(round((r_max_m - r_min_m) / r_step_m)) + 1)
        self.r_grid: np.ndarray = np.linspace(r_min_m, r_max_m, n_steps, dtype=np.float64)

        self.sigma_fresnel_m = float(sigma_fresnel_m)
        self.sigma_doppler_hz = float(sigma_doppler_hz)
        self.sigma_ang_vel_deg_s = float(sigma_ang_vel_deg_s)
        self.sigma_kin_m = float(sigma_kin_m)
        self.sigma_shape_l1 = float(sigma_shape_l1)
        self.sigma_sector = float(sigma_sector)
        self.max_missed_frames = int(max_missed_frames)
        self.geo60_lib_path = geo60_lib_path

        self.tracks: Dict[str, GlobalTrack] = {}
        self._next_track_num: int = 1
        self._frame_count: int = 0

    def _estimate_range_prior_m(
        self,
        cam: CameraNode,
        o_obs: OpticalRayObservation,
    ) -> Optional[float]:
        """Estimate coarse physical range (meters) from visual scale + class prior."""
        cls_id = o_obs.proto_class_id
        if cls_id is None and o_obs.label:
            cls_id = CLASS_NAME_TO_ID.get(str(o_obs.label).strip().lower())
        if cls_id is None:
            return None
        rg_phys = CLASS_RG_METERS.get(cls_id)
        if rg_phys is None:
            return None
        f_px = cam.focal_length_px
        if o_obs.raw_rg_q8 is not None and o_obs.raw_rg_q8 > 0:
            rg_px = float(o_obs.raw_rg_q8) / 256.0
            return (rg_phys * f_px) / max(rg_px, 1.0)
        if o_obs.bbox_height_norm is not None and o_obs.bbox_height_norm > 1e-4:
            # Nominal full height ~ 3.5 * Rg for upright/compact urban silhouettes
            h_px = float(o_obs.bbox_height_norm) * float(cam.image_height_px)
            return ((rg_phys * 3.5) * f_px) / max(h_px, 2.0)
        return None

    def _slice_r_grid_by_prior(
        self,
        cam: CameraNode,
        o_obs: OpticalRayObservation,
    ) -> np.ndarray:
        """
        Narrow `r_grid` using explicit `raw_rg_q8` + class prior when available.
        Leaves `self.r_grid` untouched when only uncalibrated `bbox` is provided.
        """
        if o_obs.raw_rg_q8 is None or o_obs.raw_rg_q8 <= 0:
            return self.r_grid
        r_est = self._estimate_range_prior_m(cam, o_obs)
        if r_est is None or o_obs.entropy_spike or (
            o_obs.structural_dist is not None and o_obs.structural_dist > STRUCTURAL_DIST_DEGRADED
        ):
            return self.r_grid
        r_lo = max(float(self.r_grid[0]), 0.35 * r_est)
        r_hi = min(float(self.r_grid[-1]), 2.20 * r_est)
        sub = self.r_grid[(self.r_grid >= r_lo) & (self.r_grid <= r_hi)]
        return sub if sub.size >= 3 else self.r_grid

    def _silhouette_quality_factor(self, o_obs: OpticalRayObservation) -> float:
        """Downweight kinematic update when silhouette is structurally truncated (> 280)."""
        if o_obs.structural_dist is None or o_obs.structural_dist <= STRUCTURAL_DIST_DEGRADED:
            return 1.0
        return max(0.25, float(STRUCTURAL_DIST_DEGRADED) / float(max(1, o_obs.structural_dist)))

    def _geometric_pair_cost(
        self,
        tr: GlobalTrack,
        cam: CameraNode,
        o_obs: OpticalRayObservation,
        occluded: bool = False,
    ) -> float:
        """
        Compute shape descriptor L1 + class + `orientation_sector % 8` alignment penalty
        between `GlobalTrack` and `OpticalRayObservation`.
        """
        if occluded or o_obs.entropy_spike:
            return 0.0
        degraded = (
            o_obs.structural_dist is not None
            and o_obs.structural_dist > STRUCTURAL_DIST_DEGRADED
        )
        cost = 0.0
        if (tr.shape_desc is not None) and (o_obs.shape_desc is not None) and (not degraded):
            d_l1 = descriptor_l1_distance(tr.shape_desc, o_obs.shape_desc, lib_path=self.geo60_lib_path)
            cost += (float(d_l1) / self.sigma_shape_l1) ** 2

        if (
            (tr.proto_class_id is not None)
            and (o_obs.proto_class_id is not None)
            and (tr.proto_class_id != o_obs.proto_class_id)
            and (not degraded)
        ):
            cost += 12.0

        if o_obs.orientation_sector is not None and (not degraded):
            obs_sec = int(o_obs.orientation_sector) % 16
            speed_xy = math.hypot(float(tr.vel[0]), float(tr.vel[1]))
            if speed_xy >= 0.25:
                vel_c = cam._rotation_cam_to_world().T @ tr.vel
                ang = math.atan2(float(vel_c[1]), float(vel_c[0])) % (2.0 * math.pi)
                pred_sec16 = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
                # 180-deg axial match modulo 8
                d_mod8 = abs((obs_sec % 8) - (pred_sec16 % 8))
                d_mod8 = min(d_mod8, 8 - d_mod8)
                cost += (float(d_mod8) / self.sigma_sector) ** 2
                # Temporal tie-break on full 16 sectors when previous sector exists
                if tr.orientation_sector is not None:
                    d_sec16 = abs(obs_sec - int(tr.orientation_sector))
                    d_sec16 = min(d_sec16, 16 - d_sec16)
                    if d_sec16 > 5:
                        cost += 0.5 * ((float(d_sec16 - 5) / self.sigma_sector) ** 2)
            elif tr.orientation_sector is not None:
                d_mod8 = abs((obs_sec % 8) - (int(tr.orientation_sector) % 8))
                d_mod8 = min(d_mod8, 8 - d_mod8)
                cost += 0.5 * ((float(d_mod8) / self.sigma_sector) ** 2)

        return cost

    # --- Node & Track Registration -----------------------------------------

    def add_camera(self, node: CameraNode) -> None:
        self.cameras[node.camera_id] = node

    def add_fresnel_link(self, node: FresnelLinkNode) -> None:
        self.fresnel_links[node.link_id] = node

    def add_tof_sensor(self, node: ToFNode) -> None:
        self.tof_sensors[node.sensor_id] = node

    def seed_track(
        self,
        pos_xyz: Sequence[float],
        vel_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        global_track_id: Optional[str] = None,
        label: Optional[str] = None,
        confidence: float = 1.0,
        timestamp_ms: int = 0,
        shape_desc: Optional[np.ndarray] = None,
        proto_class_id: Optional[int] = None,
        orientation_sector: Optional[int] = None,
        structural_dist: Optional[int] = None,
        raw_rg_q8: Optional[int] = None,
    ) -> GlobalTrack:
        tid = global_track_id or f"G{self._next_track_num:03d}"
        self._next_track_num += 1
        p = np.asarray(pos_xyz, dtype=np.float64)
        v = np.asarray(vel_xyz, dtype=np.float64)
        if p.shape == (2,):
            p = np.array([p[0], p[1], 0.0], dtype=np.float64)
        if v.shape == (2,):
            v = np.array([v[0], v[1], 0.0], dtype=np.float64)
        cls_id = proto_class_id
        if cls_id is None and label:
            cls_id = CLASS_NAME_TO_ID.get(str(label).strip().lower())
        tr = GlobalTrack(
            global_track_id=tid,
            pos=p.copy(),
            vel=v.copy(),
            label=label,
            confidence=confidence,
            last_update_ms=timestamp_ms,
            shape_desc=decode_shape_descriptor_128(shape_desc),
            proto_class_id=cls_id,
            orientation_sector=(int(orientation_sector) % 16) if orientation_sector is not None else None,
            structural_dist=int(structural_dist) if structural_dist is not None else None,
            ema_rg_q8=float(raw_rg_q8) if (raw_rg_q8 is not None and raw_rg_q8 > 0) else None,
        )
        self.tracks[tid] = tr
        return tr

    # --- Main Dispatch -----------------------------------------------------

    def solve_frame(
        self,
        optical_obs: Sequence[OpticalRayObservation] = (),
        fresnel_obs: Sequence[FresnelObservation] = (),
        tof_obs: Sequence[ToFObservation] = (),
        dt_s: float = 0.05,
        timestamp_ms: int = 0,
        mode: Optional[str] = None,
    ) -> FrameSolution:
        """
        Fuse one synchronized frame of observations into global 3D tracks.
        Automatically selects Mode A (Fresnel+Doppler), Mode B (Multi-Camera),
        or Mode C (ToF) based on available inputs unless `mode` is specified.
        """
        t0 = time.perf_counter_ns()
        self._frame_count += 1

        distinct_cams = {o.camera_id for o in optical_obs if o.camera_id in self.cameras}
        if mode is None:
            if optical_obs and fresnel_obs:
                selected_mode = "optical_fresnel_doppler"
            elif len(distinct_cams) >= 2:
                selected_mode = "multi_camera_triangulation"
            elif optical_obs and tof_obs:
                selected_mode = "optical_tof_range"
            else:
                selected_mode = "kinematic_coast"
        else:
            selected_mode = mode

        occluded = any(o.entropy_spike for o in optical_obs)

        if selected_mode == "optical_fresnel_doppler":
            self._solve_mode_a_fresnel(optical_obs, fresnel_obs, dt_s, timestamp_ms, occluded)
        elif selected_mode == "multi_camera_triangulation":
            self._solve_mode_b_multicam(optical_obs, dt_s, timestamp_ms)
        elif selected_mode == "optical_tof_range":
            self._solve_mode_c_tof(optical_obs, tof_obs, dt_s, timestamp_ms)
        else:
            self._coast_tracks(dt_s)

        self._prune_stale_tracks()
        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return FrameSolution(
            tracks=list(self.tracks.values()),
            fusion_mode=selected_mode,
            occluded=occluded,
            latency_us=dt_us,
            frame_idx=self._frame_count,
        )

    # --- Mode A: Optical Ray ∩ Fresnel Ellipsoids + Cross-Doppler ----------

    def _solve_mode_a_fresnel(
        self,
        optical_obs: Sequence[OpticalRayObservation],
        fresnel_obs: Sequence[FresnelObservation],
        dt_s: float,
        timestamp_ms: int,
        occluded: bool,
    ) -> None:
        valid_opt = [o for o in optical_obs if o.camera_id in self.cameras]
        if not valid_opt:
            self._coast_tracks(dt_s)
            return

        # Group Fresnel observations by link_id
        by_link: Dict[str, List[FresnelObservation]] = {}
        for fo in fresnel_obs:
            if fo.link_id in self.fresnel_links:
                by_link.setdefault(fo.link_id, []).append(fo)
        link_ids = sorted(by_link.keys())
        if not link_ids:
            self._coast_tracks(dt_s)
            return

        # Precompute world ray (origin, dir) per optical observation
        opt_rays: List[Tuple[OpticalRayObservation, CameraNode, np.ndarray, np.ndarray]] = []
        for o in valid_opt:
            cam = self.cameras[o.camera_id]
            opt_rays.append((o, cam, cam.origin, cam.ray_direction(o.ray_azimuth_deg, o.ray_elevation_deg)))

        # Bootstrap tracks if none exist yet
        if not self.tracks:
            self._bootstrap_mode_a_tracks(opt_rays, link_ids, by_link, timestamp_ms)
            return

        track_list = list(self.tracks.values())
        n_tr = len(track_list)

        # In ENTROPY_SPIKE (or when fewer rays than tracks), share the merged optical ray
        # across occluded tracks so Fresnel + Cross-Doppler can separate their depths.
        if occluded or len(opt_rays) < n_tr:
            if len(opt_rays) == 1:
                ray_assignments: List[Tuple[int, ...]] = [tuple([0] * n_tr)]
            elif n_tr <= 4 and len(opt_rays) <= 4:
                ray_assignments = list(itertools.product(range(len(opt_rays)), repeat=n_tr))
            else:
                ray_assignments = [self._greedy_ray_assignment(track_list, opt_rays, dt_s, allow_reuse=True)]
        elif n_tr <= 4 and len(opt_rays) <= 4:
            ray_assignments = list(itertools.permutations(range(len(opt_rays)), n_tr))
        else:
            ray_assignments = [self._greedy_ray_assignment(track_list, opt_rays, dt_s, allow_reuse=False)]

        # Build per-link observation permutations (exact for <= 4 tracks, Hungarian + 2-opt otherwise)
        link_perms: List[List[Tuple[int, ...]]] = []
        ray_hint = ray_assignments[0] if len(ray_assignments) == 1 else None
        for lid in link_ids:
            obs_l = by_link[lid]
            if len(obs_l) >= n_tr and n_tr <= 4 and len(obs_l) <= 4:
                link_perms.append(list(itertools.permutations(range(len(obs_l)), n_tr)))
            elif len(obs_l) == 1:
                link_perms.append([tuple([0] * n_tr)])
            else:
                link_perms.append([
                    self._greedy_link_assignment(
                        track_list, lid, obs_l, dt_s, ray_assign=ray_hint, opt_rays=opt_rays
                    )
                ])

        # Precompute per-ray narrowed r_grid using visual scale + class prior
        ray_grids: List[np.ndarray] = [
            self._slice_r_grid_by_prior(cam, o_obs) for o_obs, cam, _, _ in opt_rays
        ]

        # Cache ray-Fresnel intersections keyed by (ray_idx, link_obs_indices_tuple)
        intersect_cache: Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, float]] = {}

        def _eval_track_fresnel(
            ti: int,
            r_idx: int,
            l_indices: Tuple[int, ...],
        ) -> Tuple[float, np.ndarray, float, OpticalRayObservation]:
            tr = track_list[ti]
            o_obs, cam, o_orig, o_dir = opt_rays[r_idx]
            cache_key = (r_idx, l_indices)
            if cache_key not in intersect_cache:
                lm = [
                    (self.fresnel_links[link_ids[li]], by_link[link_ids[li]][l_indices[li]].path_length_m)
                    for li in range(len(link_ids))
                ]
                intersect_cache[cache_key] = intersect_ray_with_fresnel(
                    o_orig, o_dir, lm, r_grid=ray_grids[r_idx]
                )
            pos_est, f_res = intersect_cache[cache_key]
            pred_p = tr.predict(dt_s)
            kin_err = float(np.linalg.norm(pos_est - pred_p))

            dop_err2 = 0.0
            for li, lid in enumerate(link_ids):
                fo = by_link[lid][l_indices[li]]
                if fo.doppler_hz is not None:
                    fd_pred = self.fresnel_links[lid].doppler_shift_hz(pos_est, tr.vel)
                    dop_err2 += ((fo.doppler_hz - fd_pred) / self.sigma_doppler_hz) ** 2

            ang_err2 = 0.0
            if (not occluded) and o_obs.angular_vel_deg_s is not None:
                w_pred = cam.angular_velocity_deg_s(pos_est, tr.vel)
                ang_err2 = ((o_obs.angular_vel_deg_s - w_pred) / self.sigma_ang_vel_deg_s) ** 2

            geom_cost = self._geometric_pair_cost(tr, cam, o_obs, occluded=occluded)

            scale_err2 = 0.0
            if (not occluded) and o_obs.raw_rg_q8 is not None and o_obs.raw_rg_q8 > 0:
                r_est = self._estimate_range_prior_m(cam, o_obs)
                if r_est is not None and (
                    o_obs.structural_dist is None or o_obs.structural_dist <= STRUCTURAL_DIST_DEGRADED
                ):
                    r_meas = float(np.linalg.norm(pos_est - o_orig))
                    sigma_r = max(0.35, 0.20 * r_est)
                    scale_err2 = ((r_meas - r_est) / sigma_r) ** 2

            cost = (
                (f_res / self.sigma_fresnel_m) ** 2
                + dop_err2
                + ang_err2
                + (kin_err / self.sigma_kin_m) ** 2
                + geom_cost
                + scale_err2
            )
            return cost, pos_est, f_res, o_obs

        best_cost = 1e18
        best_choice: Optional[List[Tuple[np.ndarray, float, OpticalRayObservation]]] = None

        use_joint_2opt = (len(ray_assignments) == 1) and all(len(lp) == 1 for lp in link_perms) and n_tr >= 2
        if use_joint_2opt:
            ray_assign = ray_assignments[0]
            cur_links = [list(lp[0]) for lp in link_perms]
            for _sweep in range(3):
                improved = False
                # 1. Exact global N! bipartite re-assignment per link (solves 3-cycles & K-cycles)
                for li in range(len(link_ids)):
                    n_obs_l = len(by_link[link_ids[li]])
                    if n_obs_l < 2 or n_obs_l < n_tr:
                        continue
                    mat_l = np.zeros((n_tr, n_obs_l), dtype=np.float64)
                    cur_sum = 0.0
                    for a in range(n_tr):
                        l_cur = tuple(cur_links[k][a] for k in range(len(link_ids)))
                        cur_sum += _eval_track_fresnel(a, ray_assign[a], l_cur)[0]
                        for j in range(n_obs_l):
                            l_try = list(l_cur)
                            l_try[li] = j
                            mat_l[a, j] = _eval_track_fresnel(a, ray_assign[a], tuple(l_try))[0]
                    opt_l = _min_cost_assignment(mat_l)
                    new_sum = sum(float(mat_l[a, opt_l[a]]) for a in range(n_tr))
                    if new_sum + 1e-9 < cur_sum and list(opt_l) != cur_links[li]:
                        cur_links[li] = list(opt_l)
                        improved = True
                # 2. Simultaneous all-link pair swaps (escapes multi-link paired local minima)
                if len(link_ids) >= 2:
                    for a in range(n_tr):
                        for b in range(a + 1, n_tr):
                            la_before = tuple(cur_links[k][a] for k in range(len(link_ids)))
                            lb_before = tuple(cur_links[k][b] for k in range(len(link_ids)))
                            if la_before == lb_before:
                                continue
                            ca, *_ = _eval_track_fresnel(a, ray_assign[a], la_before)
                            cb, *_ = _eval_track_fresnel(b, ray_assign[b], lb_before)
                            ca2, *_ = _eval_track_fresnel(a, ray_assign[a], lb_before)
                            cb2, *_ = _eval_track_fresnel(b, ray_assign[b], la_before)
                            if (ca2 + cb2) + 1e-9 < (ca + cb):
                                for k in range(len(link_ids)):
                                    cur_links[k][a], cur_links[k][b] = cur_links[k][b], cur_links[k][a]
                                improved = True
                if not improved:
                    break
            best_choice = []
            for ti in range(n_tr):
                l_indices = tuple(cur_links[li][ti] for li in range(len(link_ids)))
                _c, pos_est, f_res, o_obs = _eval_track_fresnel(ti, ray_assign[ti], l_indices)
                best_choice.append((pos_est, f_res, o_obs))
        else:
            for ray_assign in ray_assignments:
                for link_assigns in itertools.product(*link_perms):
                    total_cost = 0.0
                    cand_results: List[Tuple[np.ndarray, float, OpticalRayObservation]] = []
                    for ti in range(n_tr):
                        l_indices = tuple(link_assigns[li][ti] for li in range(len(link_ids)))
                        c_ti, pos_est, f_res, o_obs = _eval_track_fresnel(ti, ray_assign[ti], l_indices)
                        total_cost += c_ti
                        cand_results.append((pos_est, f_res, o_obs))

                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_choice = cand_results

        if best_choice is None:
            self._coast_tracks(dt_s)
            return

        # Slightly stronger kinematic smoothing during complete visual occlusion or dense crossings
        base_alpha = 0.42 if occluded else (0.45 if n_tr >= 3 else 0.58)
        base_beta = 0.14 if occluded else (0.08 if n_tr >= 3 else 0.24)
        for tr, (pos_est, f_res, o_obs) in zip(track_list, best_choice):
            q = 1.0 if occluded else self._silhouette_quality_factor(o_obs)
            tr.update(
                meas_pos=pos_est,
                dt_s=dt_s,
                alpha=base_alpha * q,
                beta=base_beta * (q * q),
                label=None if occluded else o_obs.label,
                confidence=None if occluded else o_obs.confidence,
                fusion_mode="optical_fresnel_doppler",
                occluded=occluded,
                residual_m=f_res,
                timestamp_ms=timestamp_ms or o_obs.timestamp_ms,
                shape_desc=None if occluded else o_obs.shape_desc,
                proto_class_id=None if occluded else o_obs.proto_class_id,
                orientation_sector=None if occluded else o_obs.orientation_sector,
                structural_dist=o_obs.structural_dist,
                raw_rg_q8=None if occluded else o_obs.raw_rg_q8,
            )

    def _bootstrap_mode_a_tracks(
        self,
        opt_rays: List[Tuple[OpticalRayObservation, CameraNode, np.ndarray, np.ndarray]],
        link_ids: List[str],
        by_link: Dict[str, List[FresnelObservation]],
        timestamp_ms: int,
    ) -> None:
        """Initialize tracks on frame 0 by pairing rays with lowest-residual Fresnel combinations."""
        used_per_link: Dict[str, set[int]] = {lid: set() for lid in link_ids}
        for o_obs, cam, o_orig, o_dir in opt_rays:
            best_res = 1e18
            best_pos: Optional[np.ndarray] = None
            best_combo: Optional[Tuple[int, ...]] = None
            r_grid = self._slice_r_grid_by_prior(cam, o_obs)

            avail = [
                [i for i in range(len(by_link[lid])) if i not in used_per_link[lid]]
                or list(range(len(by_link[lid])))
                for lid in link_ids
            ]
            for combo in itertools.product(*avail):
                lm = [
                    (self.fresnel_links[link_ids[li]], by_link[link_ids[li]][combo[li]].path_length_m)
                    for li in range(len(link_ids))
                ]
                pos, res = intersect_ray_with_fresnel(o_orig, o_dir, lm, r_grid=r_grid)
                if res < best_res:
                    best_res = res
                    best_pos = pos
                    best_combo = combo

            if best_pos is not None and best_combo is not None:
                for li, lid in enumerate(link_ids):
                    used_per_link[lid].add(best_combo[li])
                tr = self.seed_track(
                    pos_xyz=best_pos,
                    vel_xyz=(0.0, 0.0, 0.0),
                    label=o_obs.label,
                    confidence=o_obs.confidence or 0.0,
                    timestamp_ms=timestamp_ms or o_obs.timestamp_ms,
                    shape_desc=o_obs.shape_desc,
                    proto_class_id=o_obs.proto_class_id,
                    orientation_sector=o_obs.orientation_sector,
                    structural_dist=o_obs.structural_dist,
                    raw_rg_q8=o_obs.raw_rg_q8,
                )
                tr.fusion_mode = "optical_fresnel_doppler"
                tr.residual_m = best_res

    def _greedy_ray_assignment(
        self,
        track_list: List[GlobalTrack],
        opt_rays: List[Tuple[OpticalRayObservation, CameraNode, np.ndarray, np.ndarray]],
        dt_s: float,
        allow_reuse: bool = False,
    ) -> Tuple[int, ...]:
        n_tr = len(track_list)
        n_obs = len(opt_rays)
        cost_mat = np.zeros((n_tr, n_obs), dtype=np.float64)
        for ti, tr in enumerate(track_list):
            pred = tr.predict(dt_s)
            for i, (o_obs, cam, _, _) in enumerate(opt_rays):
                az_p, el_p = cam.project_point_to_angles(pred)
                ang_err = math.hypot(az_p - o_obs.ray_azimuth_deg, el_p - o_obs.ray_elevation_deg)
                cost_mat[ti, i] = (ang_err / 2.5) ** 2 + self._geometric_pair_cost(
                    tr, cam, o_obs, occluded=allow_reuse
                )

        if allow_reuse or n_obs < n_tr:
            return tuple(int(np.argmin(cost_mat[ti])) for ti in range(n_tr))
        return _min_cost_assignment(cost_mat)

    def _greedy_link_assignment(
        self,
        track_list: List[GlobalTrack],
        link_id: str,
        obs_l: List[FresnelObservation],
        dt_s: float,
        ray_assign: Optional[Tuple[int, ...]] = None,
        opt_rays: Optional[List[Tuple[OpticalRayObservation, CameraNode, np.ndarray, np.ndarray]]] = None,
    ) -> Tuple[int, ...]:
        link = self.fresnel_links[link_id]
        n_tr = len(track_list)
        n_obs = len(obs_l)
        cost_mat = np.zeros((n_tr, n_obs), dtype=np.float64)
        for ti, tr in enumerate(track_list):
            pred = tr.predict(dt_s)
            if ray_assign is not None and opt_rays is not None and len(ray_assign) == n_tr:
                _o_obs, _cam, o_orig, o_dir = opt_rays[ray_assign[ti]]
                r_proj = max(float(self.r_grid[0]), float(np.dot(pred - o_orig, o_dir)))
                pred = o_orig + r_proj * o_dir
            L_p = float(link.fresnel_path_length(pred))
            fd_p = link.doppler_shift_hz(pred, tr.vel)
            for i, fo in enumerate(obs_l):
                err = ((fo.path_length_m - L_p) / self.sigma_fresnel_m) ** 2
                if fo.doppler_hz is not None:
                    err += ((fo.doppler_hz - fd_p) / self.sigma_doppler_hz) ** 2
                cost_mat[ti, i] = err

        if n_obs < n_tr:
            return tuple(int(np.argmin(cost_mat[ti])) for ti in range(n_tr))
        return _min_cost_assignment(cost_mat)

    # --- Mode B: Multi-Camera Ray ∩ Ray 3D Triangulation -------------------

    def _solve_mode_b_multicam(
        self,
        optical_obs: Sequence[OpticalRayObservation],
        dt_s: float,
        timestamp_ms: int,
    ) -> None:
        by_cam: Dict[str, List[Tuple[OpticalRayObservation, np.ndarray, np.ndarray]]] = {}
        for o in optical_obs:
            if o.camera_id in self.cameras:
                cam = self.cameras[o.camera_id]
                by_cam.setdefault(o.camera_id, []).append(
                    (o, cam.origin, cam.ray_direction(o.ray_azimuth_deg, o.ray_elevation_deg))
                )
        cam_ids = sorted(by_cam.keys())
        if len(cam_ids) < 2:
            self._coast_tracks(dt_s)
            return

        # Generate candidate 3D triangulated points across camera observation tuples
        candidates: List[Tuple[float, np.ndarray, float, OpticalRayObservation, Tuple[int, ...]]] = []
        lists_per_cam = [by_cam[cid] for cid in cam_ids]
        for idxs in itertools.product(*(range(len(lst)) for lst in lists_per_cam)):
            obs_tuple = [lists_per_cam[ci][idxs[ci]][0] for ci in range(len(cam_ids))]
            rays = [(lists_per_cam[ci][idxs[ci]][1], lists_per_cam[ci][idxs[ci]][2]) for ci in range(len(cam_ids))]
            pos, rms = triangulate_rays(rays)
            # Filter wildly incompatible cross-pairings (ghost intersections > 0.75 m ray skew)
            if rms <= 0.75:
                # Cross-camera shape & class affinity score
                pair_pen = 0.0
                for a_i in range(len(obs_tuple)):
                    for b_i in range(a_i + 1, len(obs_tuple)):
                        oa, ob = obs_tuple[a_i], obs_tuple[b_i]
                        if oa.proto_class_id is not None and ob.proto_class_id is not None and oa.proto_class_id != ob.proto_class_id:
                            pair_pen += 6.0
                        if oa.shape_desc is not None and ob.shape_desc is not None:
                            dl1 = descriptor_l1_distance(oa.shape_desc, ob.shape_desc, lib_path=self.geo60_lib_path)
                            pair_pen += (float(dl1) / (self.sigma_shape_l1 * 1.5)) ** 2
                rep_obs = min(
                    obs_tuple,
                    key=lambda o: o.structural_dist if o.structural_dist is not None else 9999,
                )
                candidates.append((rms + 0.1 * pair_pen, pos, rms, rep_obs, idxs))

        # Deduplicate conflicting camera ray usage greedily by lowest combined skew+shape score
        candidates.sort(key=lambda c: c[0])
        selected_cands: List[Tuple[np.ndarray, float, OpticalRayObservation, CameraNode]] = []
        used_rays: List[set[int]] = [set() for _ in cam_ids]
        for _score, pos, rms, rep_obs, idxs in candidates:
            if any(idxs[ci] in used_rays[ci] for ci in range(len(cam_ids))):
                continue
            for ci in range(len(cam_ids)):
                used_rays[ci].add(idxs[ci])
            selected_cands.append((pos, rms, rep_obs, self.cameras[rep_obs.camera_id]))

        self._associate_and_update_3d_candidates(
            selected_cands, dt_s, timestamp_ms, fusion_mode="multi_camera_triangulation"
        )

    # --- Mode C: Optical Ray ∩ ToF Range Sphere ----------------------------

    def _solve_mode_c_tof(
        self,
        optical_obs: Sequence[OpticalRayObservation],
        tof_obs: Sequence[ToFObservation],
        dt_s: float,
        timestamp_ms: int,
    ) -> None:
        valid_opt = [o for o in optical_obs if o.camera_id in self.cameras]
        valid_tof = [t for t in tof_obs if t.sensor_id in self.tof_sensors]
        if not valid_opt or not valid_tof:
            self._coast_tracks(dt_s)
            return

        track_list = list(self.tracks.values())
        selected_cands: List[Tuple[np.ndarray, float, OpticalRayObservation, CameraNode]] = []
        used_tof: set[int] = set()

        for o_obs in valid_opt:
            cam = self.cameras[o_obs.camera_id]
            o_orig = cam.origin
            o_dir = cam.ray_direction(o_obs.ray_azimuth_deg, o_obs.ray_elevation_deg)
            pref_range = self._estimate_range_prior_m(cam, o_obs)

            best_cost = 1e18
            best_pos: Optional[np.ndarray] = None
            best_res = 0.0
            best_ti = -1

            for ti, t_obs in enumerate(valid_tof):
                if ti in used_tof and len(used_tof) < len(valid_tof):
                    continue
                tof_node = self.tof_sensors[t_obs.sensor_id]
                # Use nearest predicted track (angle + shape) as disambiguation hint if sphere hits twice
                pref = None
                if track_list:
                    preds = [tr.predict(dt_s) for tr in track_list]
                    best_tr = min(
                        range(len(track_list)),
                        key=lambda k: (
                            math.hypot(
                                cam.project_point_to_angles(preds[k])[0] - o_obs.ray_azimuth_deg,
                                cam.project_point_to_angles(preds[k])[1] - o_obs.ray_elevation_deg,
                            )
                            + self._geometric_pair_cost(track_list[k], cam, o_obs)
                        ),
                    )
                    pref = preds[best_tr]

                pos, res = intersect_ray_with_tof(
                    o_orig,
                    o_dir,
                    tof_node.origin,
                    t_obs.range_m,
                    preferred_pos=pref,
                    preferred_range_m=pref_range,
                )
                kin_cost = float(np.linalg.norm(pos - pref)) if pref is not None else (
                    0.25 * abs(float(np.linalg.norm(pos - o_orig)) - pref_range)
                    if pref_range is not None
                    else 0.0
                )
                cost = res * 4.0 + kin_cost
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos
                    best_res = res
                    best_ti = ti

            if best_pos is not None:
                used_tof.add(best_ti)
                selected_cands.append((best_pos, best_res, o_obs, cam))

        self._associate_and_update_3d_candidates(
            selected_cands, dt_s, timestamp_ms, fusion_mode="optical_tof_range"
        )

    # --- Shared 3D Kinematic Association & Lifecycle -----------------------

    def _associate_and_update_3d_candidates(
        self,
        candidates: List[Tuple[np.ndarray, float, OpticalRayObservation, CameraNode]],
        dt_s: float,
        timestamp_ms: int,
        fusion_mode: str,
        gate_m: float = 2.0,
    ) -> None:
        track_list = list(self.tracks.values())
        matched_tracks: set[str] = set()
        matched_cands: set[int] = set()

        if track_list and candidates:
            # Build (combined_cost, track_idx, cand_idx) pairs using kinematics + shape/sector affinity
            pairs: List[Tuple[float, int, int]] = []
            for ti, tr in enumerate(track_list):
                pred = tr.predict(dt_s)
                for ci, (pos, _res, o_obs, cam) in enumerate(candidates):
                    d = float(np.linalg.norm(pos - pred))
                    if d <= gate_m:
                        g_cost = self._geometric_pair_cost(tr, cam, o_obs)
                        pairs.append(((d / self.sigma_kin_m) ** 2 + g_cost, ti, ci))
            pairs.sort(key=lambda x: x[0])

            for _cost, ti, ci in pairs:
                tr = track_list[ti]
                if tr.global_track_id in matched_tracks or ci in matched_cands:
                    continue
                pos, res, o_obs, _cam = candidates[ci]
                q = self._silhouette_quality_factor(o_obs)
                tr.update(
                    meas_pos=pos,
                    dt_s=dt_s,
                    alpha=0.65 * q,
                    beta=0.28 * (q * q),
                    label=o_obs.label,
                    confidence=o_obs.confidence,
                    fusion_mode=fusion_mode,
                    occluded=bool(o_obs.entropy_spike),
                    residual_m=res,
                    timestamp_ms=timestamp_ms or o_obs.timestamp_ms,
                    shape_desc=o_obs.shape_desc,
                    proto_class_id=o_obs.proto_class_id,
                    orientation_sector=o_obs.orientation_sector,
                    structural_dist=o_obs.structural_dist,
                    raw_rg_q8=o_obs.raw_rg_q8,
                )
                matched_tracks.add(tr.global_track_id)
                matched_cands.add(ci)

        # Coast unmatched tracks
        for tr in track_list:
            if tr.global_track_id not in matched_tracks:
                tr.pos = tr.predict(dt_s)
                tr.missed_frames += 1

        # Spawn new tracks for unmatched 3D detections
        for ci, (pos, res, o_obs, _cam) in enumerate(candidates):
            if ci not in matched_cands:
                tr = self.seed_track(
                    pos_xyz=pos,
                    vel_xyz=(0.0, 0.0, 0.0),
                    label=o_obs.label,
                    confidence=o_obs.confidence or 0.0,
                    timestamp_ms=timestamp_ms or o_obs.timestamp_ms,
                    shape_desc=o_obs.shape_desc,
                    proto_class_id=o_obs.proto_class_id,
                    orientation_sector=o_obs.orientation_sector,
                    structural_dist=o_obs.structural_dist,
                    raw_rg_q8=o_obs.raw_rg_q8,
                )
                tr.fusion_mode = fusion_mode
                tr.residual_m = res

    def _coast_tracks(self, dt_s: float) -> None:
        for tr in self.tracks.values():
            tr.pos = tr.predict(dt_s)
            tr.missed_frames += 1

    def _prune_stale_tracks(self) -> None:
        stale = [
            tid for tid, tr in self.tracks.items() if tr.missed_frames > self.max_missed_frames
        ]
        for tid in stale:
            del self.tracks[tid]
