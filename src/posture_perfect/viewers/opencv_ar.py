"""Live OpenCV window viewer with AR anatomical overlay and interactive keyboard toggles."""

from __future__ import annotations

from pathlib import Path

import cv2

from posture_perfect.core.registry import register_viewer
from posture_perfect.core.types import PipelineOutput
from posture_perfect.viewers.base import Viewer
from posture_perfect.viewers.render_2d import draw_anatomical_ar_overlay


@register_viewer("opencv_ar")
class OpenCVARViewer(Viewer):
    def __init__(
        self,
        window_name: str = "Posture Perfect — Live AR Skeleton",
        show_ribs: bool = True,
        show_scapulae: bool = True,
        show_labels: bool = True,
        snapshot_dir: str = "outputs/snapshots",
    ) -> None:
        self.window_name = window_name
        self.show_ribs = show_ribs
        self.show_scapulae = show_scapulae
        self.show_labels = show_labels
        self.snapshot_dir = Path(snapshot_dir)

    def show(self, output: PipelineOutput) -> bool:
        vis = draw_anatomical_ar_overlay(
            output,
            show_ribs=self.show_ribs,
            show_scapulae=self.show_scapulae,
            show_hud=True,
            show_vertebra_labels=self.show_labels,
        )
        cv2.imshow(self.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key == ord("r"):
            self.show_ribs = not self.show_ribs
        elif key == ord("v"):
            self.show_labels = not self.show_labels
        elif key == ord("s"):
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.snapshot_dir / f"snap_{output.frame.frame_idx:05d}.png"
            cv2.imwrite(str(out_path), vis)
        return True

    def close(self) -> None:
        cv2.destroyAllWindows()
