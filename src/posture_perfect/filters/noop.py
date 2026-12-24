from __future__ import annotations

from posture_perfect.core.registry import register_filter
from posture_perfect.core.types import RawEstimate
from posture_perfect.filters.base import PoseFilter


@register_filter("noop")
class NoopFilter(PoseFilter):
    """Pass-through filter for raw estimator latency and jitter benchmarking."""

    def apply(self, estimate: RawEstimate, timestamp_s: float) -> RawEstimate:
        return estimate
