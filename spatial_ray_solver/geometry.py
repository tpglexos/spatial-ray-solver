"""
spatial_ray_solver.geometry — 3D Extrinsic Sensor Models & Vectorized Ray Primitives.

World coordinate convention (right-handed, Z-up):
  +X : East / Right
  +Y : North / Forward (default depth axis when yaw = 0 deg)
  +Z : Up

Camera angle convention:
  - yaw_deg = 0, pitch_deg = 0 looks along +Y.
  - Positive yaw / ray_azimuth_deg rotates clockwise toward +X (atan2(dx, dy)).
  - Positive pitch / ray_elevation_deg tilts upward toward +Z.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import numpy as np

C_LIGHT_M_S: float = 299_792_458.0


def _as_vec3(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.shape == (2,):
        return np.array([arr[0], arr[1], 0.0], dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 2D or 3D vector, got shape {arr.shape}")
    return arr.copy()


@dataclass(frozen=True)
class CameraNode:
    """Extrinsic & intrinsic calibration for a monocular optical node (e.g. Optic Nerve)."""

    camera_id: str
    pos_xyz: Tuple[float, float, float]
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    hfov_deg: float = 90.0
    vfov_deg: float = 60.0
    image_height_px: int = 480

    @property
    def origin(self) -> np.ndarray:
        return _as_vec3(self.pos_xyz)

    def _rotation_cam_to_world(self) -> np.ndarray:
        """
        3x3 rotation matrix mapping camera-local axes (x_c=right, y_c=forward, z_c=up)
        to world coordinates (X, Y, Z).
        """
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Yaw clockwise around +Z (so yaw=+90 deg maps +Y_c -> +X_w)
        r_yaw = np.array(
            [
                [cy, sy, 0.0],
                [-sy, cy, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Pitch around local +X (so pitch=+90 deg maps +Y_c -> +Z_w)
        r_pitch = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cp, -sp],
                [0.0, sp, cp],
            ],
            dtype=np.float64,
        )
        return r_yaw @ r_pitch

    def ray_direction(
        self,
        ray_azimuth_deg: float,
        ray_elevation_deg: float = 0.0,
    ) -> np.ndarray:
        """Convert camera-local (azimuth, elevation) in degrees to a unit 3D world ray."""
        az = math.radians(ray_azimuth_deg)
        el = math.radians(ray_elevation_deg)
        ce = math.cos(el)
        d_local = np.array(
            [ce * math.sin(az), ce * math.cos(az), math.sin(el)],
            dtype=np.float64,
        )
        d_world = self._rotation_cam_to_world() @ d_local
        norm = float(np.linalg.norm(d_world))
        return d_world / max(norm, 1e-12)

    def point_on_ray(
        self,
        r: float | np.ndarray,
        ray_azimuth_deg: float,
        ray_elevation_deg: float = 0.0,
    ) -> np.ndarray:
        """Evaluate p(r) = o + r * d_hat for scalar or 1D array of ranges r."""
        o = self.origin
        d = self.ray_direction(ray_azimuth_deg, ray_elevation_deg)
        if np.ndim(r) == 0:
            return o + float(r) * d
        r_arr = np.asarray(r, dtype=np.float64)
        return o[None, :] + r_arr[:, None] * d[None, :]

    def project_point_to_angles(self, pos_xyz: Sequence[float]) -> Tuple[float, float]:
        """Inverse projection: world point -> camera-local (azimuth_deg, elevation_deg)."""
        rel_w = _as_vec3(pos_xyz) - self.origin
        rel_c = self._rotation_cam_to_world().T @ rel_w
        horiz = math.hypot(float(rel_c[0]), float(rel_c[1]))
        az_deg = math.degrees(math.atan2(float(rel_c[0]), float(rel_c[1])))
        el_deg = math.degrees(math.atan2(float(rel_c[2]), max(horiz, 1e-9)))
        return az_deg, el_deg

    def angular_velocity_deg_s(
        self,
        pos_xyz: Sequence[float],
        vel_xyz: Sequence[float],
    ) -> float:
        """
        Compute expected azimuthal angular rate d(theta)/dt in deg/s in camera-local frame.
        Positive means moving left-to-right (+X_c) across the camera FOV.
        """
        rot_t = self._rotation_cam_to_world().T
        rel_c = rot_t @ (_as_vec3(pos_xyz) - self.origin)
        vel_c = rot_t @ _as_vec3(vel_xyz)
        x, y = float(rel_c[0]), float(rel_c[1])
        vx, vy = float(vel_c[0]), float(vel_c[1])
        denom = max(x * x + y * y, 1e-9)
        # theta = atan2(x, y) => d(theta)/dt = (y*vx - x*vy) / (x^2 + y^2)
        theta_dot_rad_s = (y * vx - x * vy) / denom
        return math.degrees(theta_dot_rad_s)

    def bbox_to_ray_angles(
        self,
        bbox: Sequence[float],
        format: str = "xywh",
    ) -> Tuple[float, float]:
        """
        Convert a normalized [0, 1] bounding box from Optic Nerve into
        (ray_azimuth_deg, ray_elevation_deg) using a pinhole tangent model.
        Supports format="xywh" (default in Optic Nerve JSONL) or "xyxy".
        """
        if len(bbox) != 4:
            raise ValueError(f"bbox must have 4 floats, got {len(bbox)}")
        if format == "xyxy":
            cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
            cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
        else:
            cx = float(bbox[0]) + 0.5 * float(bbox[2])
            cy = float(bbox[1]) + 0.5 * float(bbox[3])

        # Normalized image coords in [-1, 1]; +u is right, +v is up (image y is downward)
        u = 2.0 * cx - 1.0
        v = 1.0 - 2.0 * cy
        az_deg = math.degrees(math.atan(u * math.tan(math.radians(0.5 * self.hfov_deg))))
        el_deg = math.degrees(math.atan(v * math.tan(math.radians(0.5 * self.vfov_deg))))
        return az_deg, el_deg

    @property
    def focal_length_px(self) -> float:
        """Vertical pinhole focal length in pixels."""
        half_tan = max(1e-6, math.tan(math.radians(0.5 * self.vfov_deg)))
        return (0.5 * float(max(1, self.image_height_px))) / half_tan


@dataclass(frozen=True)
class FresnelLinkNode:
    """Bistatic RF link (e.g. Wi-Fi CSI TX -> RX) defining 3D Fresnel ellipsoids."""

    link_id: str
    tx_xyz: Tuple[float, float, float]
    rx_xyz: Tuple[float, float, float]
    carrier_ghz: float = 5.2

    @property
    def tx(self) -> np.ndarray:
        return _as_vec3(self.tx_xyz)

    @property
    def rx(self) -> np.ndarray:
        return _as_vec3(self.rx_xyz)

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT_M_S / (self.carrier_ghz * 1e9)

    def fresnel_path_length(self, points_xyz: np.ndarray) -> np.ndarray | float:
        """Evaluate L = ||p - p_TX|| + ||p - p_RX|| for a single 3D point or (N, 3) array."""
        pts = np.asarray(points_xyz, dtype=np.float64)
        if pts.ndim == 1:
            p3 = _as_vec3(pts)
            return float(np.linalg.norm(p3 - self.tx) + np.linalg.norm(p3 - self.rx))
        return np.linalg.norm(pts - self.tx[None, :], axis=1) + np.linalg.norm(
            pts - self.rx[None, :], axis=1
        )

    def fresnel_residual(
        self,
        points_xyz: np.ndarray,
        measured_L_m: float,
    ) -> np.ndarray | float:
        """Signed residual L(p) - L_measured in meters."""
        return self.fresnel_path_length(points_xyz) - float(measured_L_m)

    def doppler_shift_hz(
        self,
        pos_xyz: Sequence[float],
        vel_xyz: Sequence[float],
    ) -> float:
        """
        Compute bistatic Doppler frequency shift:
            f_D = -(1 / lambda) * dL/dt = -(1 / lambda) * (u_TX + u_RX) . v
        """
        p = _as_vec3(pos_xyz)
        v = _as_vec3(vel_xyz)
        d_tx_vec = p - self.tx
        d_rx_vec = p - self.rx
        d_tx = max(float(np.linalg.norm(d_tx_vec)), 1e-9)
        d_rx = max(float(np.linalg.norm(d_rx_vec)), 1e-9)
        l_dot = float(np.dot(d_tx_vec / d_tx + d_rx_vec / d_rx, v))
        return -l_dot / self.wavelength_m


@dataclass(frozen=True)
class ToFNode:
    """Range sensor node (LiDAR / UWB / ToF radar) providing radial distance spheres."""

    sensor_id: str
    pos_xyz: Tuple[float, float, float]

    @property
    def origin(self) -> np.ndarray:
        return _as_vec3(self.pos_xyz)

    def expected_range(self, pos_xyz: Sequence[float]) -> float:
        return float(np.linalg.norm(_as_vec3(pos_xyz) - self.origin))

    def expected_radial_vel(
        self,
        pos_xyz: Sequence[float],
        vel_xyz: Sequence[float],
    ) -> float:
        rel = _as_vec3(pos_xyz) - self.origin
        dist = max(float(np.linalg.norm(rel)), 1e-9)
        return float(np.dot(rel / dist, _as_vec3(vel_xyz)))


# ---------------------------------------------------------------------------
# Vectorized 3D Geometric Solvers
# ---------------------------------------------------------------------------

def intersect_ray_with_fresnel(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    link_measurements: Sequence[Tuple[FresnelLinkNode, float]],
    r_grid: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Collapse unknown depth r along optical ray p(r) = o + r * d_hat by minimizing
    the sum of squared Fresnel ellipsoid residuals across 1 or more RF links.

    Returns:
        (best_pos_xyz, rms_fresnel_residual_m)
    """
    if not link_measurements:
        raise ValueError("link_measurements must contain at least one (FresnelLinkNode, L_m) pair")

    if r_grid is None:
        r_grid = np.linspace(0.5, 12.0, 231, dtype=np.float64)

    pts = ray_origin[None, :] + r_grid[:, None] * ray_dir[None, :]  # (K, 3)
    err2 = np.zeros(len(r_grid), dtype=np.float64)

    for link, L_meas in link_measurements:
        res = link.fresnel_path_length(pts) - float(L_meas)
        err2 += res * res

    idx = int(np.argmin(err2))
    rms_res = math.sqrt(float(err2[idx]) / len(link_measurements))
    return pts[idx].copy(), rms_res


def triangulate_rays(
    rays: Iterable[Tuple[np.ndarray, np.ndarray]],
    min_range_m: float = 0.05,
) -> Tuple[np.ndarray, float]:
    """
    Closed-form 3D least-squares triangulation (closest point to M >= 2 skew rays).
    For M = 2, this is exact midpoint of the shortest connecting segment.

    Solves:
        sum_i (I - d_i d_i^T) p = sum_i (I - d_i d_i^T) o_i

    Returns:
        (pos_xyz, rms_point_to_ray_dist_m)
    """
    ray_list = [(np.asarray(o, dtype=np.float64), np.asarray(d, dtype=np.float64)) for o, d in rays]
    if len(ray_list) < 2:
        raise ValueError("triangulate_rays requires at least 2 rays")

    eye3 = np.eye(3, dtype=np.float64)
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)

    norm_rays = []
    for o, d in ray_list:
        d_hat = d / max(float(np.linalg.norm(d)), 1e-12)
        proj = eye3 - np.outer(d_hat, d_hat)
        A += proj
        b += proj @ o
        norm_rays.append((o, d_hat))

    # Solve with lstsq for numerical safety on nearly parallel rays
    p, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    # Compute RMS perpendicular distance to each ray (penalize negative-range behind-camera solutions)
    dists2 = []
    for o, d_hat in norm_rays:
        rel = p - o
        t = float(np.dot(rel, d_hat))
        if t < min_range_m:
            # Clamp to forward ray to penalize behind-camera intersections
            closest = o + min_range_m * d_hat
            dists2.append(float(np.sum((p - closest) ** 2)))
        else:
            perp = rel - t * d_hat
            dists2.append(float(np.sum(perp * perp)))

    rms_dist = math.sqrt(sum(dists2) / len(dists2))
    return p, rms_dist


def intersect_ray_with_tof(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    tof_origin: np.ndarray,
    measured_range_m: float,
    preferred_pos: np.ndarray | None = None,
    min_r: float = 0.2,
    preferred_range_m: float | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Analytical 3D intersection of optical ray p(r) = o + r*d_hat with ToF range sphere
    ||p - c|| = R.

    If two forward intersections exist, selects the one closest to `preferred_pos`
    (or `preferred_range_m` if `preferred_pos` is None, else the nearer forward root).
    If noise causes the ray to miss the sphere, returns the closest point on the forward ray.

    Returns:
        (pos_xyz, range_residual_m)
    """
    d_hat = ray_dir / max(float(np.linalg.norm(ray_dir)), 1e-12)
    oc = ray_origin - tof_origin
    R = max(float(measured_range_m), 1e-6)

    b = float(np.dot(oc, d_hat))
    c = float(np.dot(oc, oc)) - R * R
    disc = b * b - c

    if disc >= 0.0:
        sqrt_disc = math.sqrt(disc)
        roots = [r for r in (-b - sqrt_disc, -b + sqrt_disc) if r >= min_r]
        if roots:
            if len(roots) == 2 and preferred_pos is not None:
                p0 = ray_origin + roots[0] * d_hat
                p1 = ray_origin + roots[1] * d_hat
                if float(np.linalg.norm(p1 - preferred_pos)) < float(np.linalg.norm(p0 - preferred_pos)):
                    return p1, 0.0
                return p0, 0.0
            if len(roots) == 2 and preferred_range_m is not None:
                best_r = min(roots, key=lambda r: abs(r - float(preferred_range_m)))
                return ray_origin + best_r * d_hat, 0.0
            return ray_origin + roots[0] * d_hat, 0.0

    # Fallback: closest point on forward ray to ToF center
    r_closest = max(-b, min_r)
    p_closest = ray_origin + r_closest * d_hat
    res = abs(float(np.linalg.norm(p_closest - tof_origin)) - R)
    return p_closest, res
