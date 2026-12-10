"""
spatial_ray_solver — Pure-CPU Multi-Sensor Geometric & Kinematic Ray-Solver.

Fuses monocular optical rays (Optic Nerve JSONL events) with secondary physical sensors:
  - Mode A: Optical Ray ∩ Wi-Fi CSI Fresnel Ellipsoids + Cross-Doppler
  - Mode B: Multi-Camera Ray ∩ Ray 3D Triangulation
  - Mode C: Optical Ray ∩ ToF Range Sphere
"""
from .geometry import (
    C_LIGHT_M_S,
    CameraNode,
    FresnelLinkNode,
    ToFNode,
    intersect_ray_with_fresnel,
    intersect_ray_with_tof,
    triangulate_rays,
)
from .io_jsonl import (
    SCHEMA_VERSION,
    emit_spatial_frame_jsonl,
    load_sensor_config,
    parse_event_line,
)
from .solver import (
    FrameSolution,
    FresnelObservation,
    GlobalTrack,
    OpticalRayObservation,
    SpatialRaySolver,
    ToFObservation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "C_LIGHT_M_S",
    "SCHEMA_VERSION",
    "CameraNode",
    "FresnelLinkNode",
    "ToFNode",
    "OpticalRayObservation",
    "FresnelObservation",
    "ToFObservation",
    "GlobalTrack",
    "FrameSolution",
    "SpatialRaySolver",
    "intersect_ray_with_fresnel",
    "intersect_ray_with_tof",
    "triangulate_rays",
    "load_sensor_config",
    "parse_event_line",
    "emit_spatial_frame_jsonl",
]
