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

import itertools
import math
import time
from dataclasses import dataclass, field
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
    ) -> None:
        dt = max(float(dt_s), 1e-4)
        pred = self.predict(dt)
        innov = np.asarray(meas_pos, dtype=np.float64) - pred
        self.pos = pred + alpha * innov
        self.vel = self.vel + (beta / dt) * innov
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

    def to_dict(self) -> Dict[str, object]:
        return {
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
        max_missed_frames: int = 15,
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
        self.max_missed_frames = int(max_missed_frames)

        self.tracks: Dict[str, GlobalTrack] = {}
        self._next_track_num: int = 1
        self._frame_count: int = 0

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
    ) -> GlobalTrack:
        tid = global_track_id or f"G{self._next_track_num:03d}"
        self._next_track_num += 1
        p = np.asarray(pos_xyz, dtype=np.float64)
        v = np.asarray(vel_xyz, dtype=np.float64)
        if p.shape == (2,):
            p = np.array([p[0], p[1], 0.0], dtype=np.float64)
        if v.shape == (2,):
            v = np.array([v[0], v[1], 0.0], dtype=np.float64)
        tr = GlobalTrack(
            global_track_id=tid,
            pos=p.copy(),
            vel=v.copy(),
            label=label,
            confidence=confidence,
            last_update_ms=timestamp_ms,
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
            else:
                ray_assignments = list(itertools.product(range(len(opt_rays)), repeat=n_tr))
        elif n_tr <= 4 and len(opt_rays) <= 4:
            ray_assignments = list(itertools.permutations(range(len(opt_rays)), n_tr))
        else:
            # Greedy nearest-azimuth assignment for large track counts
            ray_assignments = [self._greedy_ray_assignment(track_list, opt_rays, dt_s)]

        # Build per-link observation permutations (exact for <= 4 tracks, greedy fallback otherwise)
        link_perms: List[List[Tuple[int, ...]]] = []
        for lid in link_ids:
            obs_l = by_link[lid]
            if len(obs_l) >= n_tr and n_tr <= 4 and len(obs_l) <= 4:
                link_perms.append(list(itertools.permutations(range(len(obs_l)), n_tr)))
            elif len(obs_l) == 1:
                link_perms.append([tuple([0] * n_tr)])
            else:
                link_perms.append([self._greedy_link_assignment(track_list, lid, obs_l, dt_s)])

        # Cache ray-Fresnel intersections keyed by (ray_idx, link_obs_indices_tuple)
        intersect_cache: Dict[Tuple[int, Tuple[int, ...]], Tuple[np.ndarray, float]] = {}

        best_cost = 1e18
        best_choice: Optional[List[Tuple[np.ndarray, float, OpticalRayObservation]]] = None

        for ray_assign in ray_assignments:
            for link_assigns in itertools.product(*link_perms):
                total_cost = 0.0
                cand_results: List[Tuple[np.ndarray, float, OpticalRayObservation]] = []

                for ti, tr in enumerate(track_list):
                    r_idx = ray_assign[ti]
                    o_obs, cam, o_orig, o_dir = opt_rays[r_idx]
                    l_indices = tuple(link_assigns[li][ti] for li in range(len(link_ids)))

                    cache_key = (r_idx, l_indices)
                    if cache_key not in intersect_cache:
                        lm = [
                            (self.fresnel_links[link_ids[li]], by_link[link_ids[li]][l_indices[li]].path_length_m)
                            for li in range(len(link_ids))
                        ]
                        intersect_cache[cache_key] = intersect_ray_with_fresnel(
                            o_orig, o_dir, lm, r_grid=self.r_grid
                        )

                    pos_est, f_res = intersect_cache[cache_key]
                    pred_p = tr.predict(dt_s)
                    kin_err = float(np.linalg.norm(pos_est - pred_p))

                    # Cross-Doppler consistency across active Fresnel links
                    dop_err2 = 0.0
                    for li, lid in enumerate(link_ids):
                        fo = by_link[lid][l_indices[li]]
                        if fo.doppler_hz is not None:
                            fd_pred = self.fresnel_links[lid].doppler_shift_hz(pos_est, tr.vel)
                            dop_err2 += ((fo.doppler_hz - fd_pred) / self.sigma_doppler_hz) ** 2

                    # Optical angular velocity consistency (when provided and not occluded)
                    ang_err2 = 0.0
                    if (not occluded) and o_obs.angular_vel_deg_s is not None:
                        w_pred = cam.angular_velocity_deg_s(pos_est, tr.vel)
                        ang_err2 = ((o_obs.angular_vel_deg_s - w_pred) / self.sigma_ang_vel_deg_s) ** 2

                    total_cost += (
                        (f_res / self.sigma_fresnel_m) ** 2
                        + dop_err2
                        + ang_err2
                        + (kin_err / self.sigma_kin_m) ** 2
                    )
                    cand_results.append((pos_est, f_res, o_obs))

                if total_cost < best_cost:
                    best_cost = total_cost
                    best_choice = cand_results

        if best_choice is None:
            self._coast_tracks(dt_s)
            return

        # Slightly stronger kinematic smoothing during complete visual occlusion
        alpha = 0.42 if occluded else 0.58
        beta = 0.14 if occluded else 0.24
        for tr, (pos_est, f_res, o_obs) in zip(track_list, best_choice):
            tr.update(
                meas_pos=pos_est,
                dt_s=dt_s,
                alpha=alpha,
                beta=beta,
                label=None if occluded else o_obs.label,
                confidence=None if occluded else o_obs.confidence,
                fusion_mode="optical_fresnel_doppler",
                occluded=occluded,
                residual_m=f_res,
                timestamp_ms=timestamp_ms or o_obs.timestamp_ms,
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
        for o_obs, _cam, o_orig, o_dir in opt_rays:
            best_res = 1e18
            best_pos: Optional[np.ndarray] = None
            best_combo: Optional[Tuple[int, ...]] = None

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
                pos, res = intersect_ray_with_fresnel(o_orig, o_dir, lm, r_grid=self.r_grid)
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
                )
                tr.fusion_mode = "optical_fresnel_doppler"
                tr.residual_m = best_res

    def _greedy_ray_assignment(
        self,
        track_list: List[GlobalTrack],
        opt_rays: List[Tuple[OpticalRayObservation, CameraNode, np.ndarray, np.ndarray]],
        dt_s: float,
    ) -> Tuple[int, ...]:
        assigned: List[int] = []
        used: set[int] = set()
        for tr in track_list:
            pred = tr.predict(dt_s)
            best_i = 0
            best_err = 1e18
            for i, (o_obs, cam, _, _) in enumerate(opt_rays):
                if i in used and len(used) < len(opt_rays):
                    continue
                az_p, el_p = cam.project_point_to_angles(pred)
                err = math.hypot(az_p - o_obs.ray_azimuth_deg, el_p - o_obs.ray_elevation_deg)
                if err < best_err:
                    best_err = err
                    best_i = i
            assigned.append(best_i)
            used.add(best_i)
        return tuple(assigned)

    def _greedy_link_assignment(
        self,
        track_list: List[GlobalTrack],
        link_id: str,
        obs_l: List[FresnelObservation],
        dt_s: float,
    ) -> Tuple[int, ...]:
        link = self.fresnel_links[link_id]
        assigned: List[int] = []
        used: set[int] = set()
        for tr in track_list:
            pred = tr.predict(dt_s)
            L_p = float(link.fresnel_path_length(pred))
            fd_p = link.doppler_shift_hz(pred, tr.vel)
            best_i = 0
            best_err = 1e18
            for i, fo in enumerate(obs_l):
                if i in used and len(used) < len(obs_l):
                    continue
                err = ((fo.path_length_m - L_p) / self.sigma_fresnel_m) ** 2
                if fo.doppler_hz is not None:
                    err += ((fo.doppler_hz - fd_p) / self.sigma_doppler_hz) ** 2
                if err < best_err:
                    best_err = err
                    best_i = i
            assigned.append(best_i)
            used.add(best_i)
        return tuple(assigned)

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
        candidates: List[Tuple[np.ndarray, float, Optional[str], Optional[float], Tuple[int, ...]]] = []
        lists_per_cam = [by_cam[cid] for cid in cam_ids]
        for idxs in itertools.product(*(range(len(lst)) for lst in lists_per_cam)):
            rays = [(lists_per_cam[ci][idxs[ci]][1], lists_per_cam[ci][idxs[ci]][2]) for ci in range(len(cam_ids))]
            pos, rms = triangulate_rays(rays)
            # Filter wildly incompatible cross-pairings (ghost intersections > 0.75 m ray skew)
            if rms <= 0.75:
                lbl = next((lists_per_cam[ci][idxs[ci]][0].label for ci in range(len(cam_ids)) if lists_per_cam[ci][idxs[ci]][0].label), None)
                conf = next((lists_per_cam[ci][idxs[ci]][0].confidence for ci in range(len(cam_ids)) if lists_per_cam[ci][idxs[ci]][0].confidence is not None), None)
                candidates.append((pos, rms, lbl, conf, idxs))

        # Deduplicate conflicting camera ray usage greedily by lowest skew residual
        candidates.sort(key=lambda c: c[1])
        selected_cands: List[Tuple[np.ndarray, float, Optional[str], Optional[float]]] = []
        used_rays: List[set[int]] = [set() for _ in cam_ids]
        for pos, rms, lbl, conf, idxs in candidates:
            if any(idxs[ci] in used_rays[ci] for ci in range(len(cam_ids))):
                continue
            for ci in range(len(cam_ids)):
                used_rays[ci].add(idxs[ci])
            selected_cands.append((pos, rms, lbl, conf))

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
        selected_cands: List[Tuple[np.ndarray, float, Optional[str], Optional[float]]] = []
        used_tof: set[int] = set()

        for o_obs in valid_opt:
            cam = self.cameras[o_obs.camera_id]
            o_orig = cam.origin
            o_dir = cam.ray_direction(o_obs.ray_azimuth_deg, o_obs.ray_elevation_deg)

            best_cost = 1e18
            best_pos: Optional[np.ndarray] = None
            best_res = 0.0
            best_ti = -1

            for ti, t_obs in enumerate(valid_tof):
                if ti in used_tof and len(used_tof) < len(valid_tof):
                    continue
                tof_node = self.tof_sensors[t_obs.sensor_id]
                # Use nearest predicted track as disambiguation hint if ray intersects sphere twice
                pref = None
                if track_list:
                    preds = [tr.predict(dt_s) for tr in track_list]
                    # Choose track whose angle is closest to this ray
                    best_tr = min(
                        range(len(track_list)),
                        key=lambda k: math.hypot(
                            cam.project_point_to_angles(preds[k])[0] - o_obs.ray_azimuth_deg,
                            cam.project_point_to_angles(preds[k])[1] - o_obs.ray_elevation_deg,
                        ),
                    )
                    pref = preds[best_tr]

                pos, res = intersect_ray_with_tof(
                    o_orig, o_dir, tof_node.origin, t_obs.range_m, preferred_pos=pref
                )
                kin_cost = float(np.linalg.norm(pos - pref)) if pref is not None else 0.0
                cost = res * 4.0 + kin_cost
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos
                    best_res = res
                    best_ti = ti

            if best_pos is not None:
                used_tof.add(best_ti)
                selected_cands.append((best_pos, best_res, o_obs.label, o_obs.confidence))

        self._associate_and_update_3d_candidates(
            selected_cands, dt_s, timestamp_ms, fusion_mode="optical_tof_range"
        )

    # --- Shared 3D Kinematic Association & Lifecycle -----------------------

    def _associate_and_update_3d_candidates(
        self,
        candidates: List[Tuple[np.ndarray, float, Optional[str], Optional[float]]],
        dt_s: float,
        timestamp_ms: int,
        fusion_mode: str,
        gate_m: float = 2.0,
    ) -> None:
        track_list = list(self.tracks.values())
        matched_tracks: set[str] = set()
        matched_cands: set[int] = set()

        if track_list and candidates:
            # Build (dist, track_idx, cand_idx) pairs and assign greedily
            pairs: List[Tuple[float, int, int]] = []
            for ti, tr in enumerate(track_list):
                pred = tr.predict(dt_s)
                for ci, (pos, _res, _lbl, _conf) in enumerate(candidates):
                    d = float(np.linalg.norm(pos - pred))
                    if d <= gate_m:
                        pairs.append((d, ti, ci))
            pairs.sort(key=lambda x: x[0])

            for _d, ti, ci in pairs:
                tr = track_list[ti]
                if tr.global_track_id in matched_tracks or ci in matched_cands:
                    continue
                pos, res, lbl, conf = candidates[ci]
                tr.update(
                    meas_pos=pos,
                    dt_s=dt_s,
                    alpha=0.65,
                    beta=0.28,
                    label=lbl,
                    confidence=conf,
                    fusion_mode=fusion_mode,
                    occluded=False,
                    residual_m=res,
                    timestamp_ms=timestamp_ms,
                )
                matched_tracks.add(tr.global_track_id)
                matched_cands.add(ci)

        # Coast unmatched tracks
        for tr in track_list:
            if tr.global_track_id not in matched_tracks:
                tr.pos = tr.predict(dt_s)
                tr.missed_frames += 1

        # Spawn new tracks for unmatched 3D detections
        for ci, (pos, res, lbl, conf) in enumerate(candidates):
            if ci not in matched_cands:
                tr = self.seed_track(
                    pos_xyz=pos,
                    vel_xyz=(0.0, 0.0, 0.0),
                    label=lbl,
                    confidence=conf or 0.0,
                    timestamp_ms=timestamp_ms,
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
