from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2

from posture_perfect.core.registry import register_source
from posture_perfect.core.types import Frame
from posture_perfect.sources.base import FrameSource, apply_rotation_and_intrinsics


@register_source("video_file")
class VideoFileSource(FrameSource):
    """Deterministic video file / image replay source for reproducible A/B model benchmarking."""

    def __init__(
        self,
        path: str | Path,
        hfov_deg: float = 78.0,
        rotate_deg: int = 0,
        mirror: bool = False,
        loop: bool = False,
        max_frames: int | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Video/image source not found: {self.path}")
        self.hfov_deg = hfov_deg
        self.rotate_deg = int(rotate_deg) % 360
        self.mirror = mirror
        self.loop = loop
        self.max_frames = max_frames
        self._is_image = self.path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self._cap = None if self._is_image else cv2.VideoCapture(str(self.path))
        if not self._is_image and not self._cap.isOpened():
            raise RuntimeError(f"Could not open video file: {self.path}")
        self._fps = (
            float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0) if self._cap is not None else 30.0
        )

    def frames(self) -> Iterator[Frame]:
        if self._is_image:
            raw_bgr = cv2.imread(str(self.path))
            if raw_bgr is None:
                raise RuntimeError(f"Failed to read image: {self.path}")
            count = self.max_frames or 1
            for i in range(count):
                bgr, intr = apply_rotation_and_intrinsics(
                    raw_bgr.copy(),
                    rotate_deg=self.rotate_deg,
                    hfov_deg=self.hfov_deg,
                    mirror=self.mirror,
                )
                yield Frame(image_bgr=bgr, timestamp_s=i / 30.0, frame_idx=i, intrinsics=intr)
            return

        assert self._cap is not None
        idx = 0
        while True:
            if self.max_frames is not None and idx >= self.max_frames:
                break
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                if self.loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            bgr, intr = apply_rotation_and_intrinsics(
                bgr, rotate_deg=self.rotate_deg, hfov_deg=self.hfov_deg, mirror=self.mirror
            )
            yield Frame(
                image_bgr=bgr,
                timestamp_s=idx / max(self._fps, 1.0),
                frame_idx=idx,
                intrinsics=intr,
            )
            idx += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
