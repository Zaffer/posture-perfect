from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from posture_perfect.core.registry import register_source
from posture_perfect.core.types import Frame
from posture_perfect.sources.base import FrameSource, apply_rotation_and_intrinsics


@register_source("video_file")
class VideoFileSource(FrameSource):
    """Deterministic video/image replay source with interactive pause, seek, and single-frame stepping."""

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
        self.total_frames = (
            1
            if self._is_image
            else max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        )
        self.current_frame_idx: int = 0
        self.paused: bool = False
        self._pending_seek: int | None = None
        self._last_raw_bgr: np.ndarray | None = None

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)

    def seek(self, frame_idx: int) -> None:
        self._pending_seek = max(0, min(int(frame_idx), self.total_frames - 1))

    def step(self, delta: int) -> None:
        self.paused = True
        self.seek(self.current_frame_idx + int(delta))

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
        emitted = 0
        while True:
            if self.max_frames is not None and emitted >= self.max_frames:
                break

            if self._pending_seek is not None:
                target = self._pending_seek
                self._pending_seek = None
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                ok, raw_bgr = self._cap.read()
                if ok and raw_bgr is not None:
                    self._last_raw_bgr = raw_bgr
                    self.current_frame_idx = target
            elif self.paused and self._last_raw_bgr is not None:
                raw_bgr = self._last_raw_bgr
            else:
                ok, raw_bgr = self._cap.read()
                if not ok or raw_bgr is None:
                    if self.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame_idx = 0
                        ok, raw_bgr = self._cap.read()
                        if not ok or raw_bgr is None:
                            break
                    else:
                        break
                self._last_raw_bgr = raw_bgr
                self.current_frame_idx = max(0, int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)

            bgr, intr = apply_rotation_and_intrinsics(
                self._last_raw_bgr.copy(),
                rotate_deg=self.rotate_deg,
                hfov_deg=self.hfov_deg,
                mirror=self.mirror,
            )
            yield Frame(
                image_bgr=bgr,
                timestamp_s=emitted / max(self._fps, 1.0),
                frame_idx=self.current_frame_idx,
                intrinsics=intr,
            )
            emitted += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
