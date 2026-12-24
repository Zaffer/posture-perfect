"""Adaptive One-Euro Filter (Casiez et al., CHI 2012) for jitter-free, low-lag 3D pose tracking."""

from __future__ import annotations

import math

import numpy as np

from posture_perfect.core.registry import register_filter
from posture_perfect.core.types import RawEstimate
from posture_perfect.filters.base import PoseFilter


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class _OneEuroVec:
    """Vectorized One-Euro filter for a 2D or 3D coordinate vector."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None or self._dx_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t
            return x.copy()

        dt = max(t - self._t_prev, 1e-4)
        # If tracking dropped out for >0.5s, re-initialize cleanly without lag jump
        if dt > 0.5:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t
            return x.copy()

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat.copy()


@register_filter("one_euro")
class OneEuroPoseFilter(PoseFilter):
    """Per-joint adaptive One-Euro filter across 3D joints, 2D projections, and explicit spine points."""

    def __init__(
        self,
        min_cutoff_3d: float = 1.2,
        beta_3d: float = 0.8,
        min_cutoff_2d: float = 1.8,
        beta_2d: float = 0.015,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff_3d = min_cutoff_3d
        self.beta_3d = beta_3d
        self.min_cutoff_2d = min_cutoff_2d
        self.beta_2d = beta_2d
        self.d_cutoff = d_cutoff
        self._f3d: dict[str, _OneEuroVec] = {}
        self._f2d: dict[str, _OneEuroVec] = {}
        self._fspine3d: dict[str, _OneEuroVec] = {}
        self._fspine2d: dict[str, _OneEuroVec] = {}
        self._fmarkers3d: dict[str, _OneEuroVec] = {}

    def reset(self) -> None:
        self._f3d.clear()
        self._f2d.clear()
        self._fspine3d.clear()
        self._fspine2d.clear()
        self._fmarkers3d.clear()

    def _filter_map(
        self,
        src: dict[str, np.ndarray],
        bank: dict[str, _OneEuroVec],
        min_cutoff: float,
        beta: float,
        t: float,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in src.items():
            if k not in bank:
                bank[k] = _OneEuroVec(min_cutoff, beta, self.d_cutoff)
            out[k] = bank[k](v, t)
        return out

    def apply(self, estimate: RawEstimate, timestamp_s: float) -> RawEstimate:
        if not estimate.detected:
            return estimate

        return RawEstimate(
            estimator_name=estimate.estimator_name,
            detected=True,
            joints_3d=self._filter_map(
                estimate.joints_3d, self._f3d, self.min_cutoff_3d, self.beta_3d, timestamp_s
            ),
            joints_2d=self._filter_map(
                estimate.joints_2d, self._f2d, self.min_cutoff_2d, self.beta_2d, timestamp_s
            ),
            confidences=dict(estimate.confidences),
            spine_3d=self._filter_map(
                estimate.spine_3d, self._fspine3d, self.min_cutoff_3d, self.beta_3d, timestamp_s
            ),
            spine_2d=self._filter_map(
                estimate.spine_2d, self._fspine2d, self.min_cutoff_2d, self.beta_2d, timestamp_s
            ),
            anatomical_markers_3d=self._filter_map(
                estimate.anatomical_markers_3d,
                self._fmarkers3d,
                self.min_cutoff_3d,
                self.beta_3d,
                timestamp_s,
            ),
            body_surface_3d=estimate.body_surface_3d,
            is_camera_space=estimate.is_camera_space,
            inference_ms=estimate.inference_ms,
            metadata=dict(estimate.metadata),
        )
