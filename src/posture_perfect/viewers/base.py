from __future__ import annotations

from abc import ABC, abstractmethod

from posture_perfect.core.types import PipelineOutput


class Viewer(ABC):
    """Protocol for swappable live/headless pipeline visualizers."""

    @abstractmethod
    def show(self, output: PipelineOutput) -> bool:
        """Render one PipelineOutput. Return False to request graceful stop."""

    def close(self) -> None:
        """Clean up viewer windows or server resources."""
