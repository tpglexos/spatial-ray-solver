"""
Unit and end-to-end tests for spatial_ray_solver (Mode A, Mode B, Mode C, Geometry, JSONL I/O).
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spatial_ray_solver import (
    CameraNode,
    FresnelLinkNode,
    FresnelObservation,
    OpticalRayObservation,
    SpatialRaySolver,
    ToFNode,
    ToFObservation,
    __version__,
    emit_spatial_frame_jsonl,
    intersect_ray_with_fresnel,
    intersect_ray_with_tof,
    load_sensor_config,
    parse_event_line,
    triangulate_rays,
)


class TestGeometry(unittest.TestCase):
    def test_camera_ray_roundtrip_with_yaw_and_pitch(self) -> None:
        cam = CameraNode("cam-1", pos_xyz=(2.0, -1.0, 1.5), yaw_deg=30.0, pitch_deg=-10.0)
        target = np.array([5.5, 4.0, 1.2])
        az, el = cam.project_point_to_angles(target)
        d = cam.ray_direction(az, el)
        self.assertAlmostEqual(float(np.linalg.norm(d)), 1.0, places=9)

        r_true = float(np.linalg.norm(target - cam.origin))
        reconstructed = cam.point_on_ray(r_true, az, el)
        np.testing.assert_allclose(reconstructed, target, atol=1e-9)

    def test_bbox_to_ray_angles_center_is_zero(self) -> None:
        cam = CameraNode("cam-1", pos_xyz=(0.0, 0.0, 1.0), hfov_deg=90.0, vfov_deg=60.0)
        az, el = cam.bbox_to_ray_angles([0.4, 0.4, 0.2, 0.2], format="xywh")
        self.assertAlmostEqual(az, 0.0, places=6)
        self.assertAlmostEqual(el, 0.0, places=6)

        az_r, el_u = cam.bbox_to_ray_angles([0.9, 0.0, 0.2, 0.0], format="xywh")
        self.assertAlmostEqual(az_r, 45.0, places=6)
        self.assertAlmostEqual(el_u, 30.0, places=6)

    def test_fresnel_path_and_doppler_sign(self) -> None:
        link = FresnelLinkNode("l1", tx_xyz=(0.0, 0.0, 0.0), rx_xyz=(10.0, 0.0, 0.0), carrier_ghz=5.2)
        p = np.array([5.0, 4.0, 0.0])
        L = float(link.fresnel_path_length(p))
        self.assertAlmostEqual(L, 2.0 * math.hypot(5.0, 4.0), places=9)

        # Moving toward the TX-RX baseline (-y) shrinks L => positive Doppler shift f_D > 0
        fd_approach = link.doppler_shift_hz(p, np.array([0.0, -1.0, 0.0]))
        fd_recede = link.doppler_shift_hz(p, np.array([0.0, 1.0, 0.0]))
        self.assertGreater(fd_approach, 0.0)
        self.assertAlmostEqual(fd_approach, -fd_recede, places=9)

    def test_triangulate_exact_and_skew_rays(self) -> None:
        cam1 = CameraNode("c1", pos_xyz=(0.0, 0.0, 1.5), yaw_deg=45.0)
        cam2 = CameraNode("c2", pos_xyz=(10.0, 0.0, 1.5), yaw_deg=-45.0)
        gt = np.array([4.3, 6.1, 2.2])
        az1, el1 = cam1.project_point_to_angles(gt)
        az2, el2 = cam2.project_point_to_angles(gt)
        pos, rms = triangulate_rays(
            [
                (cam1.origin, cam1.ray_direction(az1, el1)),
                (cam2.origin, cam2.ray_direction(az2, el2)),
            ]
        )
        np.testing.assert_allclose(pos, gt, atol=1e-9)
        self.assertLess(rms, 1e-9)

    def test_intersect_ray_with_tof_analytical(self) -> None:
        cam = CameraNode("c1", pos_xyz=(5.0, 0.0, 1.5))
        tof = ToFNode("tof1", pos_xyz=(5.0, 0.0, 1.5))
        gt = np.array([6.2, 4.8, 1.8])
        az, el = cam.project_point_to_angles(gt)
        rng_m = tof.expected_range(gt)
        pos, res = intersect_ray_with_tof(
            cam.origin, cam.ray_direction(az, el), tof.origin, rng_m
        )
        np.testing.assert_allclose(pos, gt, atol=1e-9)
        self.assertAlmostEqual(res, 0.0, places=9)


class TestSpatialRaySolverModes(unittest.TestCase):
    def test_mode_a_fresnel_occlusion_zero_id_swaps(self) -> None:
        """Full 100-frame crossing with 15-frame ENTROPY_SPIKE occlusion -> 0 ID swaps."""
        rng = np.random.default_rng(20261210)
        dt = 0.05
        n_frames = 100

        cam = CameraNode("cam-01", pos_xyz=(5.0, 0.0, 1.5))
        link1 = FresnelLinkNode("rx1", tx_xyz=(1.0, 9.0, 1.5), rx_xyz=(9.0, 9.0, 1.5), carrier_ghz=5.2)
        link2 = FresnelLinkNode("rx2", tx_xyz=(1.0, 9.0, 1.5), rx_xyz=(9.0, 2.0, 1.5), carrier_ghz=5.2)
        solver = SpatialRaySolver(cameras=[cam], fresnel_links=[link1, link2])

        pA0, pA1 = np.array([4.2, 2.5, 1.5]), np.array([5.8, 7.5, 1.5])
        pB0, pB1 = np.array([6.8, 7.7, 1.5]), np.array([3.2, 7.3, 1.5])
        vA = (pA1 - pA0) / (n_frames * dt)
        vB = (pB1 - pB0) / (n_frames * dt)

        s = np.arange(n_frames, dtype=np.float64) / n_frames
        gt_A = pA0[None, :] + s[:, None] * (pA1 - pA0)[None, :]
        gt_B = pB0[None, :] + s[:, None] * (pB1 - pB0)[None, :]

        solver.seed_track(gt_A[0], vA, global_track_id="A")
        solver.seed_track(gt_B[0], vB, global_track_id="B")

        est_A = np.zeros_like(gt_A)
        est_B = np.zeros_like(gt_B)
        occ_frames = []

        for k in range(n_frames):
            az_A, el_A = cam.project_point_to_angles(gt_A[k])
            az_B, el_B = cam.project_point_to_angles(gt_B[k])
            occluded = abs(az_A - az_B) < 3.5
            if occluded:
                occ_frames.append(k)
                opt_obs = [
                    OpticalRayObservation(
                        "cam-01",
                        0.5 * (az_A + az_B) + float(rng.normal(0.0, 0.5)),
                        0.0,
                        entropy_spike=True,
                    )
                ]
            else:
                opt_obs = [
                    OpticalRayObservation(
                        "cam-01",
                        az_A + float(rng.normal(0.0, 0.5)),
                        el_A,
                        angular_vel_deg_s=cam.angular_velocity_deg_s(gt_A[k], vA),
                    ),
                    OpticalRayObservation(
                        "cam-01",
                        az_B + float(rng.normal(0.0, 0.5)),
                        el_B,
                        angular_vel_deg_s=cam.angular_velocity_deg_s(gt_B[k], vB),
                    ),
                ]
                if rng.random() < 0.5:
                    opt_obs.reverse()

            rf_obs = [
                FresnelObservation("rx1", float(link1.fresnel_path_length(gt_A[k])) + float(rng.normal(0.0, 0.25)), link1.doppler_shift_hz(gt_A[k], vA) + float(rng.normal(0.0, 0.85))),
                FresnelObservation("rx1", float(link1.fresnel_path_length(gt_B[k])) + float(rng.normal(0.0, 0.25)), link1.doppler_shift_hz(gt_B[k], vB) + float(rng.normal(0.0, 0.85))),
                FresnelObservation("rx2", float(link2.fresnel_path_length(gt_A[k])) + float(rng.normal(0.0, 0.25)), link2.doppler_shift_hz(gt_A[k], vA) + float(rng.normal(0.0, 0.85))),
                FresnelObservation("rx2", float(link2.fresnel_path_length(gt_B[k])) + float(rng.normal(0.0, 0.25)), link2.doppler_shift_hz(gt_B[k], vB) + float(rng.normal(0.0, 0.85))),
            ]
            sol = solver.solve_frame(optical_obs=opt_obs, fresnel_obs=rf_obs, dt_s=dt)
            self.assertEqual(sol.fusion_mode, "optical_fresnel_doppler")
            est_A[k] = solver.tracks["A"].pos
            est_B[k] = solver.tracks["B"].pos

        err_A = np.linalg.norm(est_A - gt_A, axis=1)
        err_B = np.linalg.norm(est_B - gt_B, axis=1)
        rmse_cm = math.sqrt(float(np.mean(np.concatenate([err_A**2, err_B**2])))) * 100.0
        occ_cm = math.sqrt(float(np.mean(np.concatenate([err_A[occ_frames]**2, err_B[occ_frames]**2])))) * 100.0
        post_same = float(np.mean(err_A[-20:] + err_B[-20:]))
        post_swap = float(np.mean(np.linalg.norm(est_A[-20:] - gt_B[-20:], axis=1) + np.linalg.norm(est_B[-20:] - gt_A[-20:], axis=1)))

        self.assertGreaterEqual(len(occ_frames), 10)
        self.assertLess(post_same, post_swap, "Detected ID swap after occlusion!")
        self.assertLess(rmse_cm, 60.0)
        self.assertLess(occ_cm, 40.0)

    def test_mode_b_multi_camera_triangulation(self) -> None:
        rng = np.random.default_rng(42)
        cam1 = CameraNode("cam-L", pos_xyz=(0.0, 0.0, 2.0), yaw_deg=35.0, pitch_deg=-5.0)
        cam2 = CameraNode("cam-R", pos_xyz=(10.0, 0.0, 2.0), yaw_deg=-35.0, pitch_deg=-5.0)
        solver = SpatialRaySolver(cameras=[cam1, cam2])

        gt = np.array([3.5, 4.0, 1.4])
        vel = np.array([0.6, 0.4, 0.0])
        dt = 0.05
        errs = []

        for k in range(30):
            p = gt + k * dt * vel
            az1, el1 = cam1.project_point_to_angles(p)
            az2, el2 = cam2.project_point_to_angles(p)
            obs = [
                OpticalRayObservation("cam-L", az1 + float(rng.normal(0, 0.15)), el1 + float(rng.normal(0, 0.15)), label="person"),
                OpticalRayObservation("cam-R", az2 + float(rng.normal(0, 0.15)), el2 + float(rng.normal(0, 0.15)), label="person"),
            ]
            sol = solver.solve_frame(optical_obs=obs, dt_s=dt)
            self.assertEqual(sol.fusion_mode, "multi_camera_triangulation")
            self.assertEqual(len(sol.tracks), 1)
            errs.append(float(np.linalg.norm(sol.tracks[0].pos - p)))

        self.assertLess(float(np.mean(errs[5:])), 0.10)  # < 10 cm mean 3D error

    def test_mode_c_optical_tof_range(self) -> None:
        rng = np.random.default_rng(7)
        cam = CameraNode("cam-1", pos_xyz=(5.0, 0.0, 1.5))
        tof = ToFNode("tof-1", pos_xyz=(5.2, 0.0, 1.5))
        solver = SpatialRaySolver(cameras=[cam], tof_sensors=[tof])

        gt0 = np.array([4.0, 3.0, 1.2])
        vel = np.array([0.4, 0.8, 0.05])
        dt = 0.05
        errs = []

        for k in range(30):
            p = gt0 + k * dt * vel
            az, el = cam.project_point_to_angles(p)
            r_m = tof.expected_range(p) + float(rng.normal(0, 0.03))
            sol = solver.solve_frame(
                optical_obs=[OpticalRayObservation("cam-1", az + float(rng.normal(0, 0.15)), el + float(rng.normal(0, 0.15)), label="box")],
                tof_obs=[ToFObservation("tof-1", r_m)],
                dt_s=dt,
            )
            self.assertEqual(sol.fusion_mode, "optical_tof_range")
            self.assertEqual(len(sol.tracks), 1)
            errs.append(float(np.linalg.norm(sol.tracks[0].pos - p)))

        self.assertLess(float(np.mean(errs[5:])), 0.12)  # < 12 cm mean 3D error


class TestJsonlIO(unittest.TestCase):
    def test_optic_nerve_and_fresnel_jsonl_roundtrip(self) -> None:
        self.assertEqual(__version__, "0.1.0")
        cfg = {
            "cameras": [{"camera_id": "cam-01", "pos_xyz": [5.0, 0.0, 1.5], "yaw_deg": 0.0, "pitch_deg": 0.0}],
            "fresnel_links": [
                {"link_id": "rx1", "tx_xyz": [1.0, 9.0, 1.5], "rx_xyz": [9.0, 9.0, 1.5], "carrier_ghz": 5.2},
                {"link_id": "rx2", "tx_xyz": [1.0, 9.0, 1.5], "rx_xyz": [9.0, 2.0, 1.5], "carrier_ghz": 5.2},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "sensors.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            solver = load_sensor_config(cfg_path)

        # Standard Optic Nerve v1.0 track_classified event (using bbox -> auto ray angles)
        gt = np.array([5.0, 5.0, 1.5])
        optic_line = json.dumps(
            {
                "schema_version": "1.0",
                "node_id": "cam-01",
                "event_type": "track_classified",
                "timestamp_ms": 1700000000000,
                "frame_idx": 1,
                "payload": {
                    "track_id": 7,
                    "class": "pedestrian",
                    "confidence": 0.92,
                    "bbox": [0.45, 0.45, 0.10, 0.10],
                },
            }
        )
        L1 = float(solver.fresnel_links["rx1"].fresnel_path_length(gt))
        L2 = float(solver.fresnel_links["rx2"].fresnel_path_length(gt))
        rf1_line = json.dumps(
            {
                "schema_version": "1.0",
                "node_id": "rx1",
                "event_type": "fresnel_csi",
                "timestamp_ms": 1700000000000,
                "frame_idx": 1,
                "payload": {"link_id": "rx1", "path_length_m": L1, "doppler_hz": 0.0},
            }
        )
        rf2_line = json.dumps(
            {
                "schema_version": "1.0",
                "node_id": "rx2",
                "event_type": "fresnel_csi",
                "timestamp_ms": 1700000000000,
                "frame_idx": 1,
                "payload": {"link_id": "rx2", "path_length_m": L2, "doppler_hz": 0.0},
            }
        )

        p_opt = parse_event_line(optic_line, solver.cameras)
        p_rf1 = parse_event_line(rf1_line, solver.cameras)
        p_rf2 = parse_event_line(rf2_line, solver.cameras)
        assert p_opt and p_rf1 and p_rf2

        sol = solver.solve_frame(
            optical_obs=p_opt[2],
            fresnel_obs=p_rf1[3] + p_rf2[3],
            dt_s=0.05,
            timestamp_ms=1700000000000,
        )
        out_line = emit_spatial_frame_jsonl(sol, timestamp_ms=1700000000000)
        decoded = json.loads(out_line)
        self.assertEqual(decoded["event_type"], "spatial_track_update")
        self.assertEqual(len(decoded["payload"]["tracks"]), 1)
        tr0 = decoded["payload"]["tracks"][0]
        self.assertEqual(tr0["label"], "pedestrian")
        self.assertAlmostEqual(tr0["x"], 5.0, delta=0.10)
        self.assertAlmostEqual(tr0["y"], 5.0, delta=0.10)
        self.assertAlmostEqual(tr0["z"], 1.5, delta=0.10)


if __name__ == "__main__":
    unittest.main()
