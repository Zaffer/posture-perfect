from __future__ import annotations

from abc import ABC, abstractmethod

from posture_perfect.core.types import RawEstimate


class PoseFilter(ABC):
    """Protocol for swappable temporal smoothing / stabilization filters."""

    @abstractmethod
    def apply(self, estimate: RawEstimate, timestamp_s: float) -> RawEstimate:
        """Return a temporally stabilized RawEstimate."""

    def reset(self) -> None:
        """Reset internal filter state (e.g., after estimator hot-swap)."""
