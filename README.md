# spatial-ray-solver (`v0.2.0`)

[![ABI: 64B / 128B Compatible](https://img.shields.io/badge/ABI-64B%20%2F%20128B%20Geo60-58A6FF?style=flat-square&labelColor=0D1117)](https://github.com/tpglexos/spatial-ray-solver)
[![Compute: CPU-Only / NumPy](https://img.shields.io/badge/Compute-CPU--Only%20(NumPy)-3FB950?style=flat-square&labelColor=0D1117)](#fusion-modes-100-cpu)
[![Mode A RMSE: 17.0 cm](https://img.shields.io/badge/Mode%20A%203D%20RMSE-17.0%20cm%20%7C%200%20Swaps-D29922?style=flat-square&labelColor=0D1117)](#validated-benchmark-mode-a--1010-m-100-frames--20-hz)
[![License: MIT](https://img.shields.io/badge/License-MIT-30363D?style=flat-square&labelColor=0D1117)](LICENSE)

Pure-CPU multi-sensor geometric and kinematic ray fusion engine (`Python >= 3.10` + `NumPy`, zero GPU dependencies).

Consumes monocular optical ray streams from **Optic Nerve (`v0.8.3+` / `v1.1.0+`)** (`schema_version: "1.0"` JSONL, supporting both scalar and `[vx_deg_s, vy_deg_s]` vector `angular_vel_deg_s` plus optional `Geo60 128 B` geometric telemetry) and intersects them with secondary physical sensors—Wi-Fi CSI Fresnel links with Doppler, calibrated secondary cameras, or ToF/UWB range sensors—to recover real-world 3D tracks `(x, y, z, vx, vy, vz)` even through complete visual occlusion.

## What's New in `v0.2.0`

- **Native `Optic Nerve` JSONL `schema_version: "1.0"` integration:** ingests 2-component `[vx_deg_s, vy_deg_s]` optical angular velocity (alongside legacy scalar floats) plus optional `128-byte` shape descriptors (`shape_desc_b64`), `orientation_sector`, and `raw_rg_q8` scale bounds.
- **Hungarian multi-target geometric fusion:** adds Slot-0 weighted L1 descriptor tie-breaking, sector alignment, and degraded-silhouette filtering (`structural_dist > 280`), cutting `--demo` 3D RMSE from **`52.9 cm` to `17.0 cm`** with **`0` ID swaps** across dense 5-target crossings (`15/15` unit tests passing).

<p align="center">
  <img src="assets/crossing_demo.gif" alt="Dense 5-Target Crossing A/B Animated Comparison" width="760"/>
</p>

<p align="center">
  <img src="assets/crossing_ab_comparison.png" alt="Kinematic-Only vs Geo60 Geometric Fusion 5-Target Crossing" width="900"/>
</p>

![Multi-Sensor Ray-Solver Fusion Preview](assets/fusion_preview.png)
*Left: 2D floorplan at mid-occlusion (`f50`), where two crossing targets collapse onto a single optical ray (`ENTROPY_SPIKE`) while intersecting 5.2 GHz Wi-Fi Fresnel ellipsoids cleanly separate their depths. Right: Cross-Doppler frequency separation (`f_D` in Hz) maintaining 0 ID swaps through 100% visual occlusion.*

---

## Fusion Modes (100% CPU)

<p align="center">
  <img src="assets/geo60_ecosystem_arch.svg" alt="Geo60 Deterministic CPU Ecosystem Architecture" width="900"/>
</p>

| Mode | Sensors | Geometric & Kinematic Primitive | Key Capability |
|---|---|---|---|
| **Mode A (`optical_fresnel_doppler`)** | 1 Camera + 1..N Wi-Fi CSI Fresnel links | Optical Ray ∩ Fresnel Ellipsoids + Cross-Doppler ($f_D$) + $\dot{\theta}$ | Collapses monocular depth $z$ and resolves 100% visual occlusion (`entropy_spike`) with `0` ID swaps |
| **Mode B (`multi_camera_triangulation`)** | 2..N Calibrated Cameras | Closed-form 3D least-squares ray-ray closest point | Exact 3D triangulation (`< 10 cm` RMSE) without depth sensors |
| **Mode C (`optical_tof_range`)** | 1 Camera + ToF / UWB / Radar | Analytical ray-sphere intersection | Direct 3D depth collapse (`< 12 cm` RMSE) from scalar range |

---

## Validated Benchmark (Mode A — 10×10 m, 100 Frames @ 20 Hz)

Deterministic two-target crossing scenario (`seed=20261210`) with a `15`-frame complete visual occlusion window (`f43..f57`, $|\Delta\theta| < 3.5^\circ$, `ENTROPY_SPIKE`), 5.2 GHz Wi-Fi CSI ($\sigma_L = 0.25\text{ m}$, $\sigma_{f_D} = 0.85\text{ Hz}$), and monocular azimuth noise ($\sigma_\theta = 0.5^\circ$):

| System | 3D / 2D RMSE | Depth $Y$ RMSE | Occlusion RMSE (`f43..f57`) | Identity (`Tracks / ID Swaps`) | Median CPU Latency |
|---|---:|---:|---:|---|---:|
| **Monocular Camera Only** | `N/A` | Unobservable | Collapses | `1/2` (merged blob) | `~10 µs` |
| **Wi-Fi CSI Only (2-Link Fresnel)** | `190.6 cm` | `92.4 cm` | `162.1 cm` | `ID SWAP` | `~650 µs` |
| **`spatial-ray-solver` v0.2.0 (Mode A)** | **`17.0 cm`** | **`16.1 cm`** | **`15.3 cm`** | **`2/2` (`0` ID swaps)** | **`1.08 ms`** (`~926 FPS`) |

In dense 5-target crossing tests with symmetric silhouette classes (`Mode B`), kinematics-only association experiences identity swaps during peak overlap, whereas enabling geometric fusion (`128 B` Slot-0 weighted L1 descriptor matching + `orientation_sector % 8` alignment + `raw_rg_q8` scale prior + `structural_dist` occlusion downweighting) maintains **`0` ID swaps**.

---

## Coordinate Convention (Right-Handed, Z-Up)

- `+X`: East / Right
- `+Y`: North / Forward (default depth axis when `yaw_deg = 0, pitch_deg = 0`)
- `+Z`: Up
- Positive `yaw_deg` / `ray_azimuth_deg` rotates clockwise toward `+X` ($\operatorname{atan2}(\Delta x, \Delta y)$).
- Positive `pitch_deg` / `ray_elevation_deg` tilts upward toward `+Z`.

---

## JSONL Contract (`schema_version: "1.0"`)

### Input Events
Compatible out-of-the-box with **Optic Nerve `v0.8.3+` / `v1.1.0+`** (`track_created`, `track_updated`, `track_classified`, `optical_ray`) plus secondary sensor envelopes (`fresnel_csi`, `tof_range`):

```json
{"schema_version":"1.0","node_id":"cam-01","event_type":"track_classified","timestamp_ms":1700000000050,"frame_idx":50,"payload":{"track_id":1,"label":"pedestrian","confidence":0.92,"ray_azimuth_deg":0.14,"ray_elevation_deg":0.0,"angular_vel_deg_s":[-8.2,0.4],"entropy_spike":true,"proto_class_id":1,"orientation_sector":4,"structural_dist":130,"raw_rg_q8":6400}}
{"schema_version":"1.0","node_id":"rx1","event_type":"fresnel_csi","timestamp_ms":1700000000050,"frame_idx":50,"payload":{"link_id":"rx1","peaks":[{"path_length_m":11.31,"doppler_hz":24.1},{"path_length_m":8.54,"doppler_hz":-1.2}]}}
{"schema_version":"1.0","node_id":"tof-01","event_type":"tof_range","timestamp_ms":1700000000050,"frame_idx":50,"payload":{"sensor_id":"tof-01","range_m":5.02,"radial_vel_m_s":0.95}}
```

> If `ray_azimuth_deg` / `ray_elevation_deg` are omitted in an Optic Nerve event, `spatial_ray_solver` automatically derives them from `payload.bbox` using the camera's calibrated `hfov_deg`, `vfov_deg`, and `image_height_px`. Optional `shape_desc_b64` (`128 B`), `proto_class_id`, `orientation_sector` (`0..15`), `structural_dist`, and `raw_rg_q8` fields are fused directly on CPU (with optional `GEO60_LIB_PATH` FFI acceleration).

### Output Events (`spatial_track_update`)

```json
{"schema_version":"1.0","node_id":"spatial-ray-solver-01","event_type":"spatial_track_update","timestamp_ms":1700000000050,"frame_idx":50,"payload":{"fusion_mode":"optical_fresnel_doppler","occluded":true,"latency_us":1463.5,"tracks":[{"global_track_id":"A","x":5.01,"y":4.98,"z":1.5,"vx":0.32,"vy":1.0,"vz":0.0,"label":"pedestrian","confidence":0.92,"fusion_mode":"optical_fresnel_doppler","occluded":true,"residual_m":0.12,"age_frames":51,"timestamp_ms":1700000000050}]}}
```

---

## Quickstart

```bash
# Install dependencies (NumPy only)
pip install -r requirements.txt

# 1. Run built-in 2-target occlusion benchmark (Mode A)
python3 -m spatial_ray_solver --demo

# 2. Batch JSONL fusion from sensor extrinsics config
python3 -m spatial_ray_solver --config sensors.json --in events.jsonl --out tracks.jsonl

# 3. Stream pipeline via stdin/stdout
cat mixed_events.jsonl | python3 -m spatial_ray_solver --config sensors.json --in - --out -

# 4. Run unit & end-to-end test suite (15 tests, 0 warnings)
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

## License

MIT License — see [LICENSE](LICENSE).

---

## Geo60 Ecosystem (`tpglexos`)

| Repository | Role | License |
| :--- | :--- | :--- |
| [**`optic-nerve`**](https://github.com/tpglexos/optic-nerve) | Pure-CPU CCTV perception, `64 B` gate & HUD | MIT + Eval Binary |
| [**`spatial-ray-solver`**](https://github.com/tpglexos/spatial-ray-solver) | Multi-sensor 3D ray fusion (`17.0 cm` RMSE) | MIT |
| [**`geo60-inline-inspection`**](https://github.com/tpglexos/geo60-inline-inspection) | Laser QA (`478 µs`, `97.12%` F1) & rotary telemetry | MIT + Eval Binary |
| [**`geo60-Blackbox`**](https://github.com/tpglexos/geo60-Blackbox) | Core `128 B` bytecode runtime binary | Eval Binary |
| [**`geo60-discrete-benchmark`**](https://github.com/tpglexos/geo60-discrete-benchmark) | Reproducible `50k` / MPEG-7 / Kimia benchmarks | MIT + Eval Binary |
| [**`lex-mcp-bridge`**](https://github.com/tpglexos/lex-mcp-bridge) | MCP tool bridge for edge perception | MIT |
