"""
Unit and end-to-end tests for spatial_ray_solver (Mode A, Mode B, Mode C, Geometry, JSONL I/O).
"""
from __future__ import annotations

import base64
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Tuple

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
    decode_shape_descriptor_128,
    descriptor_l1_distance,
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
        self.assertEqual(__version__, "0.2.0")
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

    def test_optic_nerve_v1_1_live_event_emitter_vector_angvel_and_geo60_payload(self) -> None:
        """Ingest actual JSONL emitted by optic-nerve EventEmitter (`angular_vel_deg_s: [vx, vy]`)."""
        on_root = Path(__file__).resolve().parents[2] / "optic-nerve"
        if not (on_root / "optic_nerve" / "event_emitter.py").is_file():
            self.skipTest("sibling optic-nerve repo not present")

        sys.path.insert(0, str(on_root))
        try:
            from optic_nerve.event_emitter import EventEmitter
        finally:
            if str(on_root) in sys.path:
                sys.path.remove(str(on_root))

        cam = CameraNode("cam-01", pos_xyz=(5.0, 0.0, 1.5), hfov_deg=70.0, vfov_deg=42.0)
        desc = np.full(128, 77, dtype=np.uint8)
        desc[0], desc[1], desc[2], desc[3] = 1, 8, 4, 4
        desc_b64 = base64.b64encode(desc.tobytes()).decode("ascii")

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "optic_events.jsonl"
            with EventEmitter(jsonl_path, node_id="optic-node-01", camera_id="cam-01") as em:
                env = em.emit_track_classified(
                    frame_idx=4,
                    track_id=12,
                    cls="pedestrian",
                    confidence_tier="HIGH",
                    dist_l1=64,
                    geo60_margin=0.41,
                    bbox=[0.46, 0.38, 0.08, 0.24],
                    slm_invoked=False,
                    latency_ms=1.8,
                    confidence=0.91,
                    ray_azimuth_deg=-12.5,
                    ray_elevation_deg=1.2,
                    angular_vel_deg_s=(-18.4, 2.5),
                    entropy_spike=False,
                )
            raw_obj = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertIsInstance(raw_obj["payload"]["angular_vel_deg_s"], list)
            self.assertEqual(env["payload"]["camera_id"], "cam-01")

            # Attach Geo60EvalResult telemetry envelope fields to test enriched parsing
            raw_obj["payload"]["shape_desc_b64"] = desc_b64
            raw_obj["payload"]["proto_class_id"] = 1
            raw_obj["payload"]["orientation_sector"] = 3
            raw_obj["payload"]["structural_dist"] = 140
            raw_obj["payload"]["raw_area"] = 4200
            raw_obj["payload"]["raw_rg_q8"] = 6400

            parsed = parse_event_line(json.dumps(raw_obj), {"cam-01": cam})
            assert parsed is not None
            opt_obs = parsed[2][0]
            self.assertAlmostEqual(opt_obs.ray_azimuth_deg, -12.5, places=4)
            self.assertAlmostEqual(opt_obs.angular_vel_deg_s or 0.0, -math.hypot(18.4, 2.5), places=4)
            self.assertAlmostEqual(opt_obs.angular_vel_el_deg_s or 0.0, 2.5, places=4)
            self.assertEqual(opt_obs.proto_class_id, 1)
            self.assertEqual(opt_obs.orientation_sector, 3)
            self.assertEqual(opt_obs.structural_dist, 140)
            self.assertEqual(opt_obs.raw_rg_q8, 6400)
            assert opt_obs.shape_desc is not None
            self.assertEqual(descriptor_l1_distance(opt_obs.shape_desc, desc), 0)


class TestGeometricFusionV02(unittest.TestCase):
    @staticmethod
    def _make_v4_desc(seed: int, class_id: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        v = rng.integers(20, 220, size=128, dtype=np.uint8)
        v[0] = 1
        v[1], v[2], v[3] = (9, 4, 3) if class_id == 1 else ((6, 6, 4) if class_id == 2 else (8, 5, 3))
        v[4] = class_id
        v[5] = 0 if class_id != 3 else 1
        return v

    def test_descriptor_decode_and_slot0_distance(self) -> None:
        a = self._make_v4_desc(1, 1)
        b = self._make_v4_desc(2, 2)
        b64 = base64.b64encode(a.tobytes()).decode("ascii")
        dec = decode_shape_descriptor_128(shape_desc_b64=b64)
        assert dec is not None
        np.testing.assert_array_equal(dec, a)
        self.assertEqual(descriptor_l1_distance(a, dec), 0)
        self.assertGreater(descriptor_l1_distance(a, b), 2000)

    def test_dense_5_target_crossing_zero_id_swaps_with_geo60_fusion(self) -> None:
        """5 closely crossing targets across 3 classes achieve 0 ID swaps via 128 B + sector fusion."""
        rng = np.random.default_rng(202605)
        dt = 0.05
        n_frames = 55

        cam = CameraNode("cam-01", pos_xyz=(5.0, 0.0, 1.5), image_height_px=480)
        link1 = FresnelLinkNode("rx1", tx_xyz=(1.0, 9.0, 1.5), rx_xyz=(9.0, 9.0, 1.5), carrier_ghz=5.2)
        link2 = FresnelLinkNode("rx2", tx_xyz=(8.5, 0.5, 1.5), rx_xyz=(9.0, 8.5, 1.5), carrier_ghz=5.2)
        solver = SpatialRaySolver(cameras=[cam], fresnel_links=[link1, link2])

        specs = [
            ("T1", np.array([3.2, 4.0, 1.5]), np.array([6.8, 6.2, 1.5]), 1, "pedestrian", 11, 2.2),
            ("T2", np.array([6.8, 4.2, 1.5]), np.array([3.2, 6.0, 1.5]), 2, "vehicle_sedan", 22, 0.9),
            ("T3", np.array([4.0, 6.6, 1.5]), np.array([6.0, 3.6, 1.5]), 3, "cyclist_moto", 33, 1.5),
            ("T4", np.array([5.8, 3.4, 1.5]), np.array([4.2, 6.8, 1.5]), 1, "pedestrian", 44, 2.1),
            ("T5", np.array([3.5, 4.9, 1.5]), np.array([6.5, 4.7, 1.5]), 2, "vehicle_sedan", 55, 0.9),
        ]

        descs = {}
        gt = {}
        vel = {}
        est = {}
        for tid, p0, p1, cid, lbl, dseed, _rgm in specs:
            v = (p1 - p0) / (n_frames * dt)
            s = np.arange(n_frames, dtype=np.float64) / n_frames
            gt[tid] = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
            vel[tid] = v
            est[tid] = np.zeros_like(gt[tid])
            descs[tid] = self._make_v4_desc(dseed, cid)

            ang = math.atan2(float(v[1]), float(v[0])) % (2.0 * math.pi)
            sec = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
            solver.seed_track(
                gt[tid][0],
                v,
                global_track_id=tid,
                label=lbl,
                shape_desc=descs[tid],
                proto_class_id=cid,
                orientation_sector=sec,
            )

        for k in range(n_frames):
            opt_obs = []
            rf_obs = []
            for tid, _p0, _p1, cid, lbl, _dseed, _rgm in specs:
                p = gt[tid][k]
                v = vel[tid]
                az, el = cam.project_point_to_angles(p)
                w = cam.angular_velocity_deg_s(p, v)
                ang = math.atan2(float(v[1]), float(v[0])) % (2.0 * math.pi)
                sec = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
                # Small realistic descriptor jitter (+-2 per byte) while keeping Slot-0 intact
                noisy_desc = descs[tid].copy()
                delta = rng.integers(-2, 3, size=120, dtype=np.int16)
                noisy_desc[8:] = np.clip(noisy_desc[8:].astype(np.int16) + delta, 0, 255).astype(np.uint8)
                rng_m = max(1.0, float(np.linalg.norm(p - cam.origin)))
                rg_phys = 0.44 if cid == 1 else (1.05 if cid == 2 else 0.62)
                rg_q8 = int(round((rg_phys * cam.focal_length_px / rng_m) * 256.0))

                opt_obs.append(
                    OpticalRayObservation(
                        camera_id="cam-01",
                        ray_azimuth_deg=az + float(rng.normal(0.0, 0.35)),
                        ray_elevation_deg=el + float(rng.normal(0.0, 0.25)),
                        angular_vel_deg_s=w + float(rng.normal(0.0, 0.8)),
                        label=lbl,
                        shape_desc=noisy_desc,
                        proto_class_id=cid,
                        orientation_sector=sec,
                        structural_dist=130,
                        raw_rg_q8=rg_q8,
                    )
                )
                rf_obs.append(
                    FresnelObservation(
                        "rx1",
                        float(link1.fresnel_path_length(p)) + float(rng.normal(0.0, 0.18)),
                        link1.doppler_shift_hz(p, v) + float(rng.normal(0.0, 0.65)),
                    )
                )
                rf_obs.append(
                    FresnelObservation(
                        "rx2",
                        float(link2.fresnel_path_length(p)) + float(rng.normal(0.0, 0.18)),
                        link2.doppler_shift_hz(p, v) + float(rng.normal(0.0, 0.65)),
                    )
                )

            # Shuffle observations every frame so ID ordering cannot leak
            perm_o = rng.permutation(len(opt_obs))
            perm_r = rng.permutation(len(rf_obs))
            solver.solve_frame(
                optical_obs=[opt_obs[i] for i in perm_o],
                fresnel_obs=[rf_obs[i] for i in perm_r],
                dt_s=dt,
            )
            for tid, *_rest in specs:
                est[tid][k] = solver.tracks[tid].pos

        for tid, *_rest in specs:
            end_self = float(np.linalg.norm(est[tid][-1] - gt[tid][-1]))
            end_min_other = min(
                float(np.linalg.norm(est[tid][-1] - gt[other][-1]))
                for other, *_r in specs
                if other != tid
            )
            self.assertLess(end_self, end_min_other, f"Track {tid} swapped identity!")
            self.assertLess(end_self, 0.85)

    def test_mode_b_dense_5_target_crossing_ab_kinematic_vs_geo60(self) -> None:
        """Mode B dense 5-target crossing: kinematics alone swaps IDs, Geo60 fusion achieves 0 swaps."""
        def _run(use_geo: bool) -> Tuple[int, float]:
            rng = np.random.default_rng(777)
            dt = 0.05
            n_frames = 50
            cam1 = CameraNode("cam-L", pos_xyz=(0.0, 0.0, 1.5), yaw_deg=35.0)
            cam2 = CameraNode("cam-R", pos_xyz=(10.0, 0.0, 1.5), yaw_deg=-35.0)
            solver = SpatialRaySolver(cameras=[cam1, cam2])
            specs = [
                ("T1", np.array([3.2, 4.0, 1.5]), np.array([6.8, 6.2, 1.5]), 1, "pedestrian", 11),
                ("T2", np.array([6.8, 4.2, 1.5]), np.array([3.2, 6.0, 1.5]), 2, "vehicle_sedan", 22),
                ("T3", np.array([4.0, 6.6, 1.5]), np.array([6.0, 3.6, 1.5]), 3, "cyclist_moto", 33),
                ("T4", np.array([5.8, 3.4, 1.5]), np.array([4.2, 6.8, 1.5]), 1, "pedestrian", 44),
                ("T5", np.array([3.5, 5.1, 1.5]), np.array([6.5, 5.1, 1.5]), 2, "vehicle_sedan", 55),
            ]
            gt, vel, descs = {}, {}, {}
            for tid, p0, p1, cid, lbl, dseed in specs:
                v = (p1 - p0) / (n_frames * dt)
                s = np.arange(n_frames, dtype=np.float64) / n_frames
                gt[tid] = p0[None, :] + s[:, None] * (p1 - p0)[None, :]
                vel[tid] = v
                descs[tid] = self._make_v4_desc(dseed, cid)
                ang = math.atan2(float(v[1]), float(v[0])) % (2.0 * math.pi)
                sec = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
                solver.seed_track(
                    gt[tid][0],
                    v,
                    global_track_id=tid,
                    label=lbl,
                    shape_desc=descs[tid] if use_geo else None,
                    proto_class_id=cid if use_geo else None,
                    orientation_sector=sec if use_geo else None,
                )
            for k in range(n_frames):
                obs = []
                for tid, _p0, _p1, cid, lbl, _dseed in specs:
                    p, v = gt[tid][k], vel[tid]
                    ang = math.atan2(float(v[1]), float(v[0])) % (2.0 * math.pi)
                    sec = int(round((ang / (2.0 * math.pi)) * 16.0)) % 16
                    for cid_cam, cm in (("cam-L", cam1), ("cam-R", cam2)):
                        az, el = cm.project_point_to_angles(p)
                        obs.append(
                            OpticalRayObservation(
                                cid_cam,
                                az + float(rng.normal(0.0, 0.25)),
                                el + float(rng.normal(0.0, 0.25)),
                                label=lbl,
                                shape_desc=descs[tid] if use_geo else None,
                                proto_class_id=cid if use_geo else None,
                                orientation_sector=sec if use_geo else None,
                                structural_dist=130 if use_geo else None,
                            )
                        )
                perm = rng.permutation(len(obs))
                solver.solve_frame([obs[i] for i in perm], dt_s=dt)
            swaps = 0
            max_err = 0.0
            for tid, *_ in specs:
                es = float(np.linalg.norm(solver.tracks[tid].pos - gt[tid][-1]))
                eo = min(
                    float(np.linalg.norm(solver.tracks[tid].pos - gt[o][-1]))
                    for o, *_ in specs
                    if o != tid
                )
                if eo < es:
                    swaps += 1
                max_err = max(max_err, es)
            return swaps, max_err

        swaps_kin, _err_kin = _run(False)
        swaps_geo, err_geo = _run(True)
        self.assertGreaterEqual(swaps_kin, 1)
        self.assertEqual(swaps_geo, 0)
        self.assertLess(err_geo, 0.15)

    def test_mode_c_scale_range_prior_selects_far_tof_root(self) -> None:
        """On track startup with two forward sphere roots, raw_rg_q8 selects the true far root."""
        cam = CameraNode("cam-1", pos_xyz=(0.0, 0.0, 1.5), image_height_px=480)
        tof = ToFNode("tof-1", pos_xyz=(0.0, 5.0, 1.5))
        solver = SpatialRaySolver(cameras=[cam], tof_sensors=[tof])
        gt_far = np.array([0.0, 8.0, 1.5])
        az, el = cam.project_point_to_angles(gt_far)
        # ToF range is 3.0 m -> ray intersects sphere at r=2.0 m (near) and r=8.0 m (far)
        rg_q8_far = int(round((0.44 * cam.focal_length_px / 8.0) * 256.0))
        sol = solver.solve_frame(
            optical_obs=[
                OpticalRayObservation(
                    "cam-1", az, el, label="pedestrian", proto_class_id=1, raw_rg_q8=rg_q8_far
                )
            ],
            tof_obs=[ToFObservation("tof-1", 3.0)],
            dt_s=0.05,
        )
        self.assertEqual(len(sol.tracks), 1)
        self.assertAlmostEqual(float(sol.tracks[0].pos[1]), 8.0, delta=0.05)

    def test_structural_dist_degradation_downweights_outlier_and_preserves_shape(self) -> None:
        cam = CameraNode("cam-1", pos_xyz=(5.0, 0.0, 1.5))
        tof = ToFNode("tof-1", pos_xyz=(5.0, 0.0, 1.5))
        solver = SpatialRaySolver(cameras=[cam], tof_sensors=[tof])
        clean_desc = self._make_v4_desc(7, 1)
        corrupt_desc = self._make_v4_desc(99, 2)

        p0 = np.array([5.0, 4.0, 1.5])
        az, el = cam.project_point_to_angles(p0)
        solver.solve_frame(
            optical_obs=[
                OpticalRayObservation(
                    "cam-1", az, el, label="pedestrian", shape_desc=clean_desc, proto_class_id=1, structural_dist=120
                )
            ],
            tof_obs=[ToFObservation("tof-1", float(np.linalg.norm(p0 - tof.origin)))],
            dt_s=0.05,
        )
        tr = next(iter(solver.tracks.values()))
        self.assertEqual(tr.proto_class_id, 1)

        # Feed heavily truncated outlier silhouette (structural_dist=650 > 280) with shifted range spike
        solver.solve_frame(
            optical_obs=[
                OpticalRayObservation(
                    "cam-1", az, el, label="pedestrian", shape_desc=corrupt_desc, proto_class_id=2, structural_dist=650
                )
            ],
            tof_obs=[ToFObservation("tof-1", 5.8)],
            dt_s=0.05,
        )
        # Shape memory must remain clean & kinematic jump strongly damped (< 0.55 m out of +1.8 m spike)
        self.assertEqual(tr.proto_class_id, 1)
        assert tr.shape_desc is not None
        np.testing.assert_array_equal(tr.shape_desc, clean_desc)
        self.assertLess(float(tr.pos[1] - 4.0), 0.55)


if __name__ == "__main__":
    unittest.main()
