"""Composable pipeline runner connecting any Source -> Estimator -> Filter -> Solver -> Metrics -> Viewer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import yaml

from posture_perfect.core.registry import (
    create_estimator,
    create_filter,
    create_solver,
    create_source,
    create_viewer,
)
from posture_perfect.core.types import Frame, PipelineOutput
from posture_perfect.metrics.clinical_posture import compute_posture_metrics


class PosturePipeline:
    """Executes the modular posture extraction pipeline and supports hot-swapping components."""

    def __init__(
        self,
        estimator: Any,
        pose_filter: Any,
        solver: Any,
    ) -> None:
        self.estimator = estimator
        self.pose_filter = pose_filter
        self.solver = solver

    def swap_estimator(self, name: str, **kwargs: Any) -> None:
        """Hot-swap the active pose/skeleton estimator at runtime without restarting camera/viewer."""
        if hasattr(self.estimator, "close"):
            self.estimator.close()
        self.estimator = create_estimator(name, **kwargs)
        if hasattr(self.pose_filter, "reset"):
            self.pose_filter.reset()

    def process_frame(self, frame: Frame) -> PipelineOutput:
        t0 = time.perf_counter()
        raw = self.estimator.estimate(frame)
        t1 = time.perf_counter()

        filtered = self.pose_filter.apply(raw, frame.timestamp_s)
        t2 = time.perf_counter()

        skeleton = self.solver.solve(filtered, frame.intrinsics)
        t3 = time.perf_counter()

        metrics = compute_posture_metrics(skeleton)
        t4 = time.perf_counter()

        timings = {
            "estimate_ms": (t1 - t0) * 1000.0,
            "filter_ms": (t2 - t1) * 1000.0,
            "solve_ms": (t3 - t2) * 1000.0,
            "metrics_ms": (t4 - t3) * 1000.0,
            "total_ms": (t4 - t0) * 1000.0,
        }
        return PipelineOutput(
            frame=frame,
            raw=raw,
            filtered=filtered,
            skeleton=skeleton,
            metrics=metrics,
            timings_ms=timings,
        )

    def close(self) -> None:
        if hasattr(self.estimator, "close"):
            self.estimator.close()


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_from_config(cfg: dict[str, Any]) -> tuple[Any, PosturePipeline, Any]:
    """Instantiate (source, pipeline, viewer) from a declarative YAML dict."""
    src_cfg = dict(cfg.get("source", {"name": "webcam"}))
    est_cfg = dict(cfg.get("estimator", {"name": "mediapipe"}))
    flt_cfg = dict(cfg.get("filter", {"name": "one_euro"}))
    slv_cfg = dict(cfg.get("solver", {"name": "spine_spline"}))
    vwr_cfg = dict(cfg.get("viewer", {"name": "web_live_3d"}))

    source = create_source(src_cfg.pop("name"), **src_cfg)
    estimator = create_estimator(est_cfg.pop("name"), **est_cfg)
    pose_filter = create_filter(flt_cfg.pop("name"), **flt_cfg)
    solver = create_solver(slv_cfg.pop("name"), **slv_cfg)
    viewer = create_viewer(vwr_cfg.pop("name"), **vwr_cfg)

    return source, PosturePipeline(estimator=estimator, pose_filter=pose_filter, solver=solver), viewer
