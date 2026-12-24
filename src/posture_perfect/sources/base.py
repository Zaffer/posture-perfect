from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import cv2
import numpy as np

from posture_perfect.core.types import CameraIntrinsics, Frame


def apply_rotation_and_intrinsics(
    bgr: np.ndarray,
    rotate_deg: int,
    hfov_deg: float,
    mirror: bool = False,
) -> tuple[np.ndarray, CameraIntrinsics]:
    """Rotate a BGR frame by 0/90/180/270 deg (clockwise) and compute exact rotated intrinsics.

    Preserves the physical lens focal length in pixels when rotating between landscape and portrait.
    """
    raw_h, raw_w = bgr.shape[:2]
    # Compute physical focal length from the sensor's native landscape width
    native_intr = CameraIntrinsics.from_fov(raw_w, raw_h, hfov_deg=hfov_deg)
    f_px = native_intr.fx

    deg = int(rotate_deg) % 360
    if deg == 90:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    elif deg == 180:
        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
    elif deg == 270:
        bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if mirror:
        bgr = cv2.flip(bgr, 1)

    h, w = bgr.shape[:2]
    intr = CameraIntrinsics(
        width=w,
        height=h,
        fx=f_px,
        fy=f_px,
        cx=w * 0.5,
        cy=h * 0.5,
    )
    return bgr, intr


class FrameSource(ABC):
    """Protocol for swappable camera / video / dataset frame sources."""

    rotate_deg: int = 0
    mirror: bool = False

    def set_rotation(self, rotate_deg: int) -> None:
        self.rotate_deg = int(rotate_deg) % 360

    def set_mirror(self, mirror: bool) -> None:
        self.mirror = bool(mirror)

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield sequential Frame objects."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture resources."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
