"""Canonical anatomical definitions, vertebral coupling tables, and anthropometric priors."""

from __future__ import annotations

import numpy as np

# Canonical core body landmarks shared across all estimator adapters
CANONICAL_JOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

# 25 spinal levels ordered inferior (Sacrum S1) -> superior (Atlas C1)
VERTEBRA_LEVELS: tuple[str, ...] = (
    "S1",
    "L5", "L4", "L3", "L2", "L1",
    "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
    "C7", "C6", "C5", "C4", "C3", "C2", "C1",
)

# Normalized arc-length position along S1 (0.0) -> C1 (1.0)
# Based on adult anthropometric vertebral heights: Lumbar ~31%, Thoracic ~47%, Cervical ~22%
VERTEBRA_ARC_FRACTIONS: np.ndarray = np.array([
    0.000,  # S1
    0.058, 0.120, 0.184, 0.248, 0.310,  # L5..L1
    0.356, 0.400, 0.442, 0.483, 0.522, 0.560, 0.597, 0.633, 0.668, 0.702, 0.735, 0.768,  # T12..T1
    0.802, 0.835, 0.868, 0.901, 0.934, 0.967, 1.000,  # C7..C1
], dtype=np.float64)

# Relative vertebral body widths/radii (meters, for ~1.75m adult)
VERTEBRA_RADII_M: np.ndarray = np.array([
    0.028,  # S1
    0.026, 0.025, 0.024, 0.023, 0.022,  # L5..L1
    0.020, 0.0195, 0.019, 0.0185, 0.018, 0.0175, 0.017, 0.0165, 0.016, 0.0155, 0.015, 0.0145,  # T12..T1
    0.0135, 0.013, 0.0125, 0.012, 0.012, 0.0125, 0.013,  # C7..C1
], dtype=np.float64)

# Physiological neutral sagittal offset (meters, +anterior / -posterior) relative to S1-C1 chord
# Produces realistic Lumbar Lordosis (~45 deg), Thoracic Kyphosis (~30 deg), Cervical Lordosis (~25 deg)
NEUTRAL_SAGITTAL_OFFSET_M: np.ndarray = np.array([
    0.000,  # S1
    0.012, 0.022, 0.026, 0.020, 0.008,  # L5..L1 (lordotic anterior bow)
    -0.006, -0.018, -0.028, -0.036, -0.042, -0.045, -0.044, -0.040, -0.033, -0.024, -0.014, -0.004,  # T12..T1 (kyphotic)
    0.004, 0.010, 0.014, 0.016, 0.014, 0.008, 0.002,  # C7..C1 (cervical lordosis)
], dtype=np.float64)

# Panjabi & White / Bruno segmental axial rotation weights (sum=1 per region)
# Note C1-C2 carries ~50% of cervical axial twist; lumbar facet joints strongly resist axial twist.
AXIAL_TWIST_WEIGHTS: np.ndarray = np.array([
    0.00,  # S1
    0.01, 0.01, 0.02, 0.02, 0.02,  # L5..L1
    0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.08, 0.08, 0.08, 0.07, 0.06, 0.05,  # T12..T1
    0.04, 0.05, 0.06, 0.07, 0.08, 0.15, 0.45,  # C7..C1 (C1-C2 dominant)
], dtype=np.float64)


def vertebra_region(level: str) -> str:
    if level == "S1":
        return "sacrum"
    if level.startswith("L"):
        return "lumbar"
    if level.startswith("T"):
        return "thoracic"
    return "cervical"


# Limb bone definitions: (bone_name, start_joint, end_joint, radius_m, region)
LIMB_BONE_SPECS: tuple[tuple[str, str, str, float, str], ...] = (
    ("left_humerus", "left_shoulder", "left_elbow", 0.015, "limb"),
    ("right_humerus", "right_shoulder", "right_elbow", 0.015, "limb"),
    ("left_forearm", "left_elbow", "left_wrist", 0.012, "limb"),
    ("right_forearm", "right_elbow", "right_wrist", 0.012, "limb"),
    ("left_femur", "left_hip", "left_knee", 0.020, "limb"),
    ("right_femur", "right_hip", "right_knee", 0.020, "limb"),
    ("left_tibia", "left_knee", "left_ankle", 0.016, "limb"),
    ("right_tibia", "right_knee", "right_ankle", 0.016, "limb"),
    ("left_foot", "left_ankle", "left_foot_index", 0.011, "limb"),
    ("right_foot", "right_ankle", "right_foot_index", 0.011, "limb"),
)

# Typical adult anthropometric lengths (meters, scaled by user height / 1.75m)
REF_HEIGHT_M = 1.75
REF_SHOULDER_WIDTH_M = 0.39
REF_HIP_WIDTH_M = 0.24
REF_TORSO_LEN_M = 0.50  # Mid-hip (S1) to Mid-shoulder (~T1/C7)
REF_NECK_LEN_M = 0.13   # C7 to C1 / skull base
