"""
spatial_ray_solver.io_jsonl — Zero-dependency JSONL Event Ingestion & Emission.

Ingests:
  1. Optic Nerve JSONL v1.0 events (`track_created`, `track_classified`, `optical_ray`)
     with explicit `(ray_azimuth_deg, ray_elevation_deg, angular_vel_deg_s, entropy_spike)`
     or automatic conversion from normalized `bbox` via `CameraNode.bbox_to_ray_angles()`.
  2. Secondary sensor events:
     - `fresnel_csi`: `{"link_id", "path_length_m", "doppler_hz"}` (or batched `peaks` list)
     - `tof_range`  : `{"sensor_id", "range_m", "radial_vel_m_s"}`

Emits:
  - `spatial_track_update` JSONL v1.0 events with world `(x, y, z, vx, vy, vz)` coordinates.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .geometry import CameraNode, FresnelLinkNode, ToFNode
from .solver import (
    FrameSolution,
    FresnelObservation,
    OpticalRayObservation,
    SpatialRaySolver,
    ToFObservation,
)

SCHEMA_VERSION = "1.0"

ParsedEvent = Tuple[
    int,  # frame_idx
    int,  # timestamp_ms
    List[OpticalRayObservation],
    List[FresnelObservation],
    List[ToFObservation],
]


def load_sensor_config(path: str | Path) -> SpatialRaySolver:
    """Load camera, Fresnel link, and ToF extrinsics from a JSON config file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cameras = [
        CameraNode(
            camera_id=str(c["camera_id"]),
            pos_xyz=tuple(float(v) for v in c["pos_xyz"]),  # type: ignore[arg-type]
            yaw_deg=float(c.get("yaw_deg", 0.0)),
            pitch_deg=float(c.get("pitch_deg", 0.0)),
            hfov_deg=float(c.get("hfov_deg", 90.0)),
            vfov_deg=float(c.get("vfov_deg", 60.0)),
            image_height_px=int(c.get("image_height_px", 480)),
        )
        for c in raw.get("cameras", [])
    ]
    links = [
        FresnelLinkNode(
            link_id=str(l["link_id"]),
            tx_xyz=tuple(float(v) for v in l["tx_xyz"]),  # type: ignore[arg-type]
            rx_xyz=tuple(float(v) for v in l["rx_xyz"]),  # type: ignore[arg-type]
            carrier_ghz=float(l.get("carrier_ghz", 5.2)),
        )
        for l in raw.get("fresnel_links", [])
    ]
    tofs = [
        ToFNode(
            sensor_id=str(t["sensor_id"]),
            pos_xyz=tuple(float(v) for v in t["pos_xyz"]),  # type: ignore[arg-type]
        )
        for t in raw.get("tof_sensors", [])
    ]
    return SpatialRaySolver(cameras=cameras, fresnel_links=links, tof_sensors=tofs)


def _parse_angular_vel(raw_val: Any) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse `angular_vel_deg_s` either as legacy scalar float (azimuth rate) or as
    2-element vector `[vx_deg_s, vy_deg_s]` emitted by Optic Nerve, returning
    `(signed_azimuth_magnitude_deg_s, vertical_rate_deg_s)`.
    """
    if raw_val is None:
        return None, None
    if isinstance(raw_val, (int, float)):
        return float(raw_val), None
    if isinstance(raw_val, (list, tuple)):
        if len(raw_val) == 0:
            return None, None
        vx = float(raw_val[0])
        vy = float(raw_val[1]) if len(raw_val) >= 2 else 0.0
        mag = math.hypot(vx, vy)
        signed_mag = math.copysign(mag, vx) if abs(vx) > 1e-12 else 0.0
        return signed_mag, vy
    return float(raw_val), None


def parse_event_line(
    line: str,
    cameras: Mapping[str, CameraNode],
) -> Optional[ParsedEvent]:
    """
    Parse one JSONL line (Optic Nerve v1.0 or secondary sensor envelope) into typed
    observations grouped by `(frame_idx, timestamp_ms)`.
    Returns None for non-measurement events (e.g. `heartbeat`, `track_lost`, empty lines).
    """
    text = line.strip()
    if not text:
        return None
    obj = json.loads(text)
    if not isinstance(obj, dict):
        return None

    event_type = str(obj.get("event_type", ""))
    frame_idx = int(obj.get("frame_idx", 0))
    ts_ms = int(obj.get("timestamp_ms", 0))
    node_id = str(obj.get("node_id", ""))
    payload = obj.get("payload", {})
    if not isinstance(payload, dict):
        return None

    opt_list: List[OpticalRayObservation] = []
    rf_list: List[FresnelObservation] = []
    tof_list: List[ToFObservation] = []

    if event_type in ("track_created", "track_classified", "optical_ray"):
        cam_id = str(payload.get("camera_id") or node_id)
        cam = cameras.get(cam_id)
        if cam is None:
            return None

        bbox_val = payload.get("bbox")
        has_bbox = isinstance(bbox_val, list) and len(bbox_val) == 4
        if "ray_azimuth_deg" in payload:
            az = float(payload["ray_azimuth_deg"])
            el = float(payload.get("ray_elevation_deg", 0.0))
        elif has_bbox:
            az, el = cam.bbox_to_ray_angles(bbox_val)
        else:
            return None

        bbox_h_norm = float(bbox_val[3]) if has_bbox else None
        ang_vel, ang_vel_el = _parse_angular_vel(payload.get("angular_vel_deg_s"))
        lbl = payload.get("label") or payload.get("class")
        conf = float(payload["confidence"]) if payload.get("confidence") is not None else None
        local_tid = int(payload["track_id"]) if payload.get("track_id") is not None else None

        geo_meta = payload.get("geo60") if isinstance(payload.get("geo60"), dict) else {}
        desc_b64 = payload.get("shape_desc_b64") or geo_meta.get("shape_desc_b64")
        cls_id_raw = (
            payload.get("proto_class_id")
            if payload.get("proto_class_id") is not None
            else (payload.get("top1_class_id") if payload.get("top1_class_id") is not None else geo_meta.get("top1_class_id"))
        )
        sec_raw = (
            payload.get("orientation_sector")
            if payload.get("orientation_sector") is not None
            else geo_meta.get("orientation_sector")
        )
        sd_raw = (
            payload.get("structural_dist")
            if payload.get("structural_dist") is not None
            else geo_meta.get("structural_dist")
        )
        area_raw = payload.get("raw_area") if payload.get("raw_area") is not None else geo_meta.get("raw_area")
        rg_raw = payload.get("raw_rg_q8") if payload.get("raw_rg_q8") is not None else geo_meta.get("raw_rg_q8")

        opt_list.append(
            OpticalRayObservation(
                camera_id=cam_id,
                ray_azimuth_deg=az,
                ray_elevation_deg=el,
                angular_vel_deg_s=ang_vel,
                entropy_spike=bool(payload.get("entropy_spike", False)),
                local_track_id=local_tid,
                label=str(lbl) if lbl is not None else None,
                confidence=conf,
                timestamp_ms=ts_ms,
                angular_vel_el_deg_s=ang_vel_el,
                shape_desc_b64=str(desc_b64) if desc_b64 is not None else None,
                proto_class_id=int(cls_id_raw) if cls_id_raw is not None else None,
                orientation_sector=int(sec_raw) if sec_raw is not None else None,
                structural_dist=int(sd_raw) if sd_raw is not None else None,
                raw_area=int(area_raw) if area_raw is not None else None,
                raw_rg_q8=int(rg_raw) if rg_raw is not None else None,
                bbox_height_norm=bbox_h_norm,
            )
        )

    elif event_type == "fresnel_csi":
        link_id = str(payload.get("link_id") or node_id)
        peaks = payload.get("peaks")
        if isinstance(peaks, list):
            for pk in peaks:
                if isinstance(pk, dict) and "path_length_m" in pk:
                    rf_list.append(
                        FresnelObservation(
                            link_id=link_id,
                            path_length_m=float(pk["path_length_m"]),
                            doppler_hz=float(pk["doppler_hz"]) if pk.get("doppler_hz") is not None else None,
                            timestamp_ms=ts_ms,
                        )
                    )
        elif "path_length_m" in payload:
            rf_list.append(
                FresnelObservation(
                    link_id=link_id,
                    path_length_m=float(payload["path_length_m"]),
                    doppler_hz=float(payload["doppler_hz"]) if payload.get("doppler_hz") is not None else None,
                    timestamp_ms=ts_ms,
                )
            )

    elif event_type == "tof_range":
        sensor_id = str(payload.get("sensor_id") or node_id)
        if "range_m" in payload:
            tof_list.append(
                ToFObservation(
                    sensor_id=sensor_id,
                    range_m=float(payload["range_m"]),
                    radial_vel_m_s=float(payload["radial_vel_m_s"])
                    if payload.get("radial_vel_m_s") is not None
                    else None,
                    timestamp_ms=ts_ms,
                )
            )
    else:
        return None

    if not (opt_list or rf_list or tof_list):
        return None
    return frame_idx, ts_ms, opt_list, rf_list, tof_list


def emit_spatial_frame_jsonl(
    solution: FrameSolution,
    node_id: str = "spatial-ray-solver-01",
    timestamp_ms: Optional[int] = None,
) -> str:
    """Serialize a FrameSolution into a single schema_version='1.0' JSONL line."""
    envelope: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "node_id": node_id,
        "event_type": "spatial_track_update",
        "timestamp_ms": int(timestamp_ms if timestamp_ms is not None else time.time() * 1000),
        "frame_idx": int(solution.frame_idx),
        "payload": {
            "fusion_mode": solution.fusion_mode,
            "occluded": solution.occluded,
            "latency_us": round(float(solution.latency_us), 2),
            "tracks": [tr.to_dict() for tr in solution.tracks],
        },
    }
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)
