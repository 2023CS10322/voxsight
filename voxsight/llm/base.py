from __future__ import annotations

import abc
import threading
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from ..vision import Keyframe


@dataclass(frozen=True)
class Request:
    history: Tuple[Tuple[str, str], ...]   # (user, assistant) pairs, oldest first
    frame: Optional[Keyframe]


class VLM(abc.ABC):
    """Both methods block; the pipeline runs them on one dedicated thread."""

    @abc.abstractmethod
    def prepare(self, request: Request) -> None:
        """Do all work that does not depend on the question (image, history)."""

    @abc.abstractmethod
    def generate(self, request: Request, question: str, on_text: Callable[[str], None],
                 cancel: threading.Event) -> None:
        """Stream the answer through on_text until done or cancel is set."""

    def warmup(self) -> None:
        pass

    def keepwarm(self) -> None:
        """Cheap call made while the user is talking, so the model stays hot."""
