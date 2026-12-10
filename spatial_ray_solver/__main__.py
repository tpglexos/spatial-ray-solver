"""
CLI entrypoint for spatial_ray_solver.

Usage:
  1. Built-in 2-target occlusion benchmark (Mode A: Optical Ray ∩ Fresnel + Cross-Doppler):
       python3 -m spatial_ray_solver --demo

  2. Batch JSONL fusion from sensor config + mixed Optic Nerve / RF / ToF event stream:
       python3 -m spatial_ray_solver --config sensors.json --in events.jsonl --out tracks.jsonl
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .geometry import CameraNode, FresnelLinkNode
from .io_jsonl import emit_spatial_frame_jsonl, load_sensor_config, parse_event_line
from .solver import (
    FresnelObservation,
    OpticalRayObservation,
    SpatialRaySolver,
    ToFObservation,
)


def run_builtin_demo(seed: int = 20261210) -> int:
    """Run the deterministic 10x10 m, 100-frame, 20 Hz occlusion fusion demo."""
    rng = np.random.default_rng(seed)
    fps = 20.0
    dt = 1.0 / fps
    n_frames = 100

    cam = CameraNode("cam-01", pos_xyz=(5.0, 0.0, 1.5), yaw_deg=0.0, pitch_deg=0.0)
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

    solver.seed_track(gt_A[0], vA, global_track_id="A", label="pedestrian")
    solver.seed_track(gt_B[0], vB, global_track_id="B", label="pedestrian")

    est_A = np.zeros_like(gt_A)
    est_B = np.zeros_like(gt_B)
    occ_frames: List[int] = []
    lat_us: List[float] = []

    for k in range(n_frames):
        az_A, el_A = cam.project_point_to_angles(gt_A[k])
        az_B, el_B = cam.project_point_to_angles(gt_B[k])
        occluded = abs(az_A - az_B) < 3.5

        if occluded:
            occ_frames.append(k)
            opt_obs = [
                OpticalRayObservation(
                    camera_id="cam-01",
                    ray_azimuth_deg=0.5 * (az_A + az_B) + float(rng.normal(0.0, 0.5)),
                    ray_elevation_deg=0.0,
                    entropy_spike=True,
                )
            ]
        else:
            wA = cam.angular_velocity_deg_s(gt_A[k], vA) + float(rng.normal(0.0, 1.0))
            wB = cam.angular_velocity_deg_s(gt_B[k], vB) + float(rng.normal(0.0, 1.0))
            opt_obs = [
                OpticalRayObservation("cam-01", az_A + float(rng.normal(0.0, 0.5)), el_A, angular_vel_deg_s=wA),
                OpticalRayObservation("cam-01", az_B + float(rng.normal(0.0, 0.5)), el_B, angular_vel_deg_s=wB),
            ]
            if rng.random() < 0.5:
                opt_obs.reverse()

        rf_obs = [
            FresnelObservation("rx1", float(link1.fresnel_path_length(gt_A[k])) + float(rng.normal(0.0, 0.25)), link1.doppler_shift_hz(gt_A[k], vA) + float(rng.normal(0.0, 0.85))),
            FresnelObservation("rx1", float(link1.fresnel_path_length(gt_B[k])) + float(rng.normal(0.0, 0.25)), link1.doppler_shift_hz(gt_B[k], vB) + float(rng.normal(0.0, 0.85))),
            FresnelObservation("rx2", float(link2.fresnel_path_length(gt_A[k])) + float(rng.normal(0.0, 0.25)), link2.doppler_shift_hz(gt_A[k], vA) + float(rng.normal(0.0, 0.85))),
            FresnelObservation("rx2", float(link2.fresnel_path_length(gt_B[k])) + float(rng.normal(0.0, 0.25)), link2.doppler_shift_hz(gt_B[k], vB) + float(rng.normal(0.0, 0.85))),
        ]

        sol = solver.solve_frame(optical_obs=opt_obs, fresnel_obs=rf_obs, dt_s=dt, timestamp_ms=int(k * dt * 1000))
        est_A[k] = solver.tracks["A"].pos
        est_B[k] = solver.tracks["B"].pos
        lat_us.append(sol.latency_us)

    err_A = np.linalg.norm(est_A - gt_A, axis=1)
    err_B = np.linalg.norm(est_B - gt_B, axis=1)
    rmse_3d_cm = math.sqrt(float(np.mean(np.concatenate([err_A**2, err_B**2])))) * 100.0
    rmse_y_cm = math.sqrt(float(np.mean(np.concatenate([(est_A[:, 1] - gt_A[:, 1])**2, (est_B[:, 1] - gt_B[:, 1])**2])))) * 100.0
    occ_cm = math.sqrt(float(np.mean(np.concatenate([err_A[occ_frames]**2, err_B[occ_frames]**2])))) * 100.0
    post_same = float(np.mean(err_A[-20:] + err_B[-20:]))
    post_swap = float(np.mean(np.linalg.norm(est_A[-20:] - gt_B[-20:], axis=1) + np.linalg.norm(est_B[-20:] - gt_A[-20:], axis=1)))
    id_swap = post_swap < post_same
    med_us = statistics.median(lat_us)

    print("spatial-ray-solver v0.1.0 — Built-in Mode A Demo (Optical Ray ∩ Fresnel + Cross-Doppler)")
    print(f"  Frames: {n_frames} @ {fps:.0f} Hz | ENTROPY_SPIKE occlusion: {len(occ_frames)} frames (f{occ_frames[0]}..f{occ_frames[-1]})")
    print(f"  3D RMSE       : {rmse_3d_cm:.1f} cm")
    print(f"  Depth Y RMSE  : {rmse_y_cm:.1f} cm")
    print(f"  Occ. RMSE     : {occ_cm:.1f} cm")
    print(f"  ID Swaps      : {1 if id_swap else 0} ({'SWAP!' if id_swap else '0 ID swaps'})")
    print(f"  CPU Latency   : {med_us:.1f} us/frame median ({1e6 / med_us:,.0f} FPS theoretical)")
    return 0 if not id_swap else 1


def run_jsonl_pipeline(config_path: str, in_path: str, out_path: str, dt_s: float) -> int:
    solver = load_sensor_config(config_path)

    # Group incoming events by frame_idx in arrival order
    frames: Dict[int, Tuple[int, List[OpticalRayObservation], List[FresnelObservation], List[ToFObservation]]] = {}
    frame_order: List[int] = []

    in_stream = sys.stdin if in_path == "-" else open(in_path, "r", encoding="utf-8")
    try:
        for line in in_stream:
            parsed = parse_event_line(line, solver.cameras)
            if parsed is None:
                continue
            fidx, ts_ms, opt_l, rf_l, tof_l = parsed
            if fidx not in frames:
                frames[fidx] = (ts_ms, [], [], [])
                frame_order.append(fidx)
            ts0, o_acc, r_acc, t_acc = frames[fidx]
            frames[fidx] = (max(ts0, ts_ms), o_acc + opt_l, r_acc + rf_l, t_acc + tof_l)
    finally:
        if in_path != "-":
            in_stream.close()

    out_stream = sys.stdout if out_path == "-" else open(out_path, "w", encoding="utf-8")
    try:
        for fidx in frame_order:
            ts_ms, opt_l, rf_l, tof_l = frames[fidx]
            sol = solver.solve_frame(
                optical_obs=opt_l,
                fresnel_obs=rf_l,
                tof_obs=tof_l,
                dt_s=dt_s,
                timestamp_ms=ts_ms,
            )
            out_stream.write(emit_spatial_frame_jsonl(sol, timestamp_ms=ts_ms) + "\n")
        out_stream.flush()
    finally:
        if out_path != "-":
            out_stream.close()
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spatial-ray-solver",
        description="Pure-CPU multi-sensor geometric & kinematic ray fusion.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in 2-target occlusion fusion demo.")
    parser.add_argument("--config", type=str, help="Path to sensor extrinsics JSON config.")
    parser.add_argument("--in", dest="in_path", type=str, default="-", help="Input JSONL file or '-' for stdin.")
    parser.add_argument("--out", dest="out_path", type=str, default="-", help="Output JSONL file or '-' for stdout.")
    parser.add_argument("--dt", type=float, default=0.05, help="Frame period in seconds (default: 0.05 = 20 Hz).")
    args = parser.parse_args(argv)

    if args.demo:
        return run_builtin_demo()
    if not args.config:
        parser.error("Provide --demo or --config <sensors.json>.")
    return run_jsonl_pipeline(args.config, args.in_path, args.out_path, args.dt)


if __name__ == "__main__":
    raise SystemExit(main())
