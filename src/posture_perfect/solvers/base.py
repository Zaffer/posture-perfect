from __future__ import annotations

from abc import ABC, abstractmethod

from posture_perfect.core.types import CameraIntrinsics, PostureSkeleton3D, RawEstimate


class SkeletonSolver(ABC):
    """Protocol for swappable biomechanical skeleton & spine reconstruction solvers."""

    @abstractmethod
    def solve(self, estimate: RawEstimate, intrinsics: CameraIntrinsics) -> PostureSkeleton3D:
        """Convert RawEstimate into an oriented, metric 3D PostureSkeleton3D in camera space."""
