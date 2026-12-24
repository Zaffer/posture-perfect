"""Headless viewer that saves annotated AR snapshots, optional video, and JSON metrics for automated testing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

from posture_perfect.core.registry import register_viewer
from posture_perfect.core.types import PipelineOutput
from posture_perfect.viewers.base import Viewer
from posture_perfect.viewers.render_2d import draw_anatomical_ar_overlay


@register_viewer("headless_dump")
class HeadlessDumpViewer(Viewer):
    def __init__(
        self,
        out_dir: str = "outputs/headless",
        save_every_n: int = 10,
        write_video: bool = False,
        show_labels: bool = True,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_n = max(1, save_every_n)
        self.write_video = write_video
        self.show_labels = show_labels
        self._writer: cv2.VideoWriter | None = None
        self._records: list[dict] = []

    def show(self, output: PipelineOutput) -> bool:
        vis = draw_anatomical_ar_overlay(
            output,
            show_ribs=True,
            show_scapulae=True,
            show_hud=True,
            show_vertebra_labels=self.show_labels,
        )
        if self.write_video:
            if self._writer is None:
                h, w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(str(self.out_dir / "annotated.mp4"), fourcc, 30.0, (w, h))
            self._writer.write(vis)

        if output.frame.frame_idx % self.save_every_n == 0:
            cv2.imwrite(str(self.out_dir / f"frame_{output.frame.frame_idx:05d}.jpg"), vis)

        self._records.append({
            "frame_idx": output.frame.frame_idx,
            "timestamp_s": round(output.frame.timestamp_s, 4),
            "estimator": output.raw.estimator_name,
            "detected": output.raw.detected,
            "timings_ms": {k: round(v, 2) for k, v in output.timings_ms.items()},
            "metrics": output.metrics.to_dict(),
        })
        return True

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        (self.out_dir / "telemetry.json").write_text(json.dumps(self._records, indent=2))
