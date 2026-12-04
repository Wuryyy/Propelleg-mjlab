"""Single-source loader and constants for PropelLeg V4 assets.

Coordinate conventions (preserved verbatim from V4):
- `base_link` in `assets/propelleg_v4/model.xml` is mounted rotated 180 deg around X
  (`quat_wxyz = [0, 1, 0, 0]` when upright in `v40_cad_default`).
- `SIGN = (1.0, -1.0, -1.0)` maps `base_link`-frame vectors into the training frame
  (X forward, Y left, Z up), where upright projected gravity is `[0, 0, -1]`.
- All quaternions in `propelleg_rl` are `wxyz` (`[w, x, y, z]`) without exception.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = PACKAGE_ROOT / "assets" / "propelleg_v4"

CONTRACT = "propelleg_mjlab_32x5_v1"
OBS_DIM = 32
HISTORY_FRAMES = 5
HISTORY_DIM = OBS_DIM * HISTORY_FRAMES
ACTION_DIM = 8

# Transforms base_link local vectors into the standard training frame (X-fwd, Y-left, Z-up).
SIGN: tuple[float, float, float] = (1.0, -1.0, -1.0)
UPRIGHT_BASE_QUAT_WXYZ: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)

JOINTS: tuple[str, ...] = (
    "left_hip_a_joint",
    "left_knee_a_joint",
    "left_hip_b_joint",
    "left_knee_b_joint",
    "left_wheel_joint",
    "left_propeller_joint",
    "right_hip_a_joint",
    "right_knee_a_joint",
    "right_hip_b_joint",
    "right_knee_b_joint",
    "right_wheel_joint",
    "right_propeller_joint",
)

ACTIVE: tuple[str, ...] = (
    "left_hip_a_joint",
    "left_hip_b_joint",
    "left_wheel_joint",
    "right_hip_a_joint",
    "right_hip_b_joint",
    "right_wheel_joint",
)

ACTIVE_IDS: tuple[int, ...] = tuple(JOINTS.index(name) for name in ACTIVE)
HIPS: tuple[int, ...] = (0, 1, 3, 4)
WHEELS: tuple[int, ...] = (2, 5)

# Passive joint speed limits matching V4 robot.urdf (rad/s); active joints read from motors.json.
PASSIVE_JOINT_SPEED_LIMITS: dict[str, float] = {
    "left_knee_a_joint": 25.0,
    "left_knee_b_joint": 25.0,
    "left_propeller_joint": 1500.0,
    "right_knee_a_joint": 25.0,
    "right_knee_b_joint": 25.0,
    "right_propeller_joint": 1500.0,
}

REQUIRED_ASSET_FILES: tuple[str, ...] = (
    "model.xml",
    "geometry.json",
    "motors.json",
    "staged_calibration.json",
    "loops.yaml",
    "deployment_motor_zero_v40.json",
)


@lru_cache(maxsize=1)
def load_geometry() -> dict[str, Any]:
    """Load `geometry.json` from the V4 asset directory."""
    return json.loads((ASSET_DIR / "geometry.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_motors() -> dict[str, Any]:
    """Load `motors.json` from the V4 asset directory."""
    return json.loads((ASSET_DIR / "motors.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_calibration() -> dict[str, Any]:
    """Load `staged_calibration.json` from the V4 asset directory."""
    return json.loads((ASSET_DIR / "staged_calibration.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_loops() -> dict[str, Any]:
    """Load `loops.yaml` from the V4 asset directory."""
    import yaml

    return yaml.safe_load((ASSET_DIR / "loops.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_motor_zero() -> dict[str, Any]:
    """Load `deployment_motor_zero_v40.json` from the V4 asset directory."""
    return json.loads((ASSET_DIR / "deployment_motor_zero_v40.json").read_text(encoding="utf-8"))


def active_joint_limits() -> tuple[list[float], list[float]]:
    """Return calibrated `(lower_q, upper_q)` in `ACTIVE` order."""
    limits = load_calibration().get("limits_rad", {})
    lower: list[float] = []
    upper: list[float] = []
    for name in ACTIVE:
        if name in limits:
            lo, hi = limits[name]
            lower.append(float(lo))
            upper.append(float(hi))
        else:
            lower.append(-100.0)
            upper.append(100.0)
    return lower, upper


def nominal_full_pose() -> list[float]:
    """Return the 12-joint V4 CAD nominal pose in `JOINTS` order."""
    geometry = load_geometry()
    if tuple(geometry["joint_order"]) != JOINTS:
        raise ValueError("geometry.json joint_order does not match V4 JOINTS")
    joints = geometry.get("nominal_joints")
    if joints is None:
        joints = geometry["v40_update"]["nominal_joints"]
    return [float(x) for x in joints]


def nominal_active_pose() -> list[float]:
    """Return the 6-joint V4 CAD nominal pose in `ACTIVE` order."""
    full = nominal_full_pose()
    return [full[idx] for idx in ACTIVE_IDS]


def joint_speed_limits() -> list[float]:
    """Return per-joint velocity bounds in `JOINTS` order for substep protection."""
    motors = load_motors()
    limits: list[float] = []
    for name in JOINTS:
        if "wheel" in name:
            limits.append(float(motors["wheel_speed_rad_s"]))
        elif "hip" in name:
            limits.append(float(motors["hip_speed_rad_s"]))
        else:
            limits.append(float(PASSIVE_JOINT_SPEED_LIMITS[name]))
    return limits


def asset_hashes() -> dict[str, str]:
    """Compute SHA-256 digests for all V4 asset files and STL meshes."""
    hashes: dict[str, str] = {}
    for name in REQUIRED_ASSET_FILES:
        path = ASSET_DIR / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    mesh_dir = ASSET_DIR / "meshes"
    for path in sorted(mesh_dir.glob("*.stl")):
        rel = path.relative_to(ASSET_DIR).as_posix()
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
