from __future__ import annotations

from abc import ABC, abstractmethod

from posture_perfect.core.types import Frame, RawEstimate


class PoseEstimator(ABC):
    """Protocol for any swappable 3D pose, mesh, or spine estimation model."""

    @abstractmethod
    def estimate(self, frame: Frame) -> RawEstimate:
        """Run inference on a single BGR Frame and return a canonical RawEstimate."""

    def close(self) -> None:
        """Release GPU/model resources if applicable."""
