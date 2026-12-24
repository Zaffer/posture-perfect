from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from posture_perfect.core.types import Frame


class FrameSource(ABC):
    """Protocol for swappable camera / video / dataset frame sources."""

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield sequential Frame objects."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture resources."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
