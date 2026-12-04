"""Event bus and structured logging for the reconstruction pipeline.

The pipeline does not print to stdout directly.  Instead it emits
:class:`PipelineEvent` objects through an :class:`EventBus`, which the GUI,
CLI and tests subscribe to.  This keeps the processing code UI-agnostic and
trivially testable.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional


class EventType(str, Enum):
    LOG = "log"
    PROGRESS = "progress"
    STAGE = "stage"
    PREVIEW = "preview"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class PipelineEvent:
    """A single event emitted by the pipeline."""

    type: EventType
    message: str = ""
    # 0..1 normalised progress for PROGRESS events.
    progress: float = 0.0
    # Logical stage name (e.g. "feature_extraction").
    stage: Optional[str] = None
    # Free-form payload (paths, images, dicts…).
    payload: Dict = field(default_factory=dict)
    # Wall-clock timestamp.
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return {
            "type": self.type.value,
            "message": self.message,
            "progress": self.progress,
            "stage": self.stage,
            "payload": self.payload,
            "timestamp": self.timestamp,
        }


# A subscriber receives every emitted PipelineEvent.
Subscriber = Callable[[PipelineEvent], None]


class EventBus:
    """Minimal thread-safe pub/sub used to stream pipeline progress."""

    def __init__(self) -> None:
        self._subscribers: List[Subscriber] = []
        self._lock = threading.Lock()
        self._history: List[PipelineEvent] = []

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        """Register ``subscriber``; returns an unsubscribe callable."""
        with self._lock:
            self._subscribers.append(subscriber)
        return lambda: self.unsubscribe(subscriber)

    def unsubscribe(self, subscriber: Subscriber) -> None:
        with self._lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def emit(self, event: PipelineEvent) -> None:
        with self._lock:
            self._history.append(event)
            subscribers = list(self._subscribers)
        for sub in subscribers:
            try:
                sub(event)
            except Exception:  # pragma: no cover - defensive
                # A misbehaving subscriber must never break the pipeline.
                pass

    # Convenience emitters -------------------------------------------------
    def log(self, message: str, level: str = "info") -> None:
        self.emit(PipelineEvent(EventType.LOG, message=message, payload={"level": level}))

    def progress(self, fraction: float, message: str = "") -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        self.emit(PipelineEvent(EventType.PROGRESS, message=message, progress=fraction))

    def stage(self, name: str, message: str = "") -> None:
        self.emit(PipelineEvent(EventType.STAGE, message=message or name, stage=name))

    def preview(self, message: str, payload: Dict) -> None:
        self.emit(PipelineEvent(EventType.PREVIEW, message=message, payload=payload))

    def done(self, message: str = "Done") -> None:
        self.emit(PipelineEvent(EventType.DONE, message=message, progress=1.0))

    def error(self, message: str) -> None:
        self.emit(PipelineEvent(EventType.ERROR, message=message))

    def cancelled(self, message: str = "Cancelled") -> None:
        self.emit(PipelineEvent(EventType.CANCELLED, message=message))


class CancelledError(Exception):
    """Raised inside the pipeline when a cancel has been requested."""


class ProgressContext:
    """Helper to report sub-stage progress scaled into a parent window.

    Example
    -------
    with ProgressContext(bus, "dense", 0.4, 0.7) as sub:
        sub(0.5, "fusing depth maps")
    """

    def __init__(
        self,
        bus: EventBus,
        stage: str,
        start: float = 0.0,
        end: float = 1.0,
        message: str = "",
    ) -> None:
        self.bus = bus
        self.stage = stage
        self.start = start
        self.end = end
        self._last = -1.0
        if message:
            bus.stage(stage, message)
        else:
            bus.stage(stage)

    def __call__(self, fraction: float, message: str = "") -> None:
        fraction = max(0.0, min(1.0, float(fraction)))
        absolute = self.start + (self.end - self.start) * fraction
        # Throttle to avoid flooding subscribers with tiny updates.
        if absolute - self._last >= 0.005 or message:
            self._last = absolute
            self.bus.progress(absolute, message)

    def __enter__(self) -> "ProgressContext":
        self(0.0)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self(1.0)
        return False


def get_logger(name: str = "photo_to_mesh") -> logging.Logger:
    """Return a module logger; the pipeline itself uses the EventBus."""
    return logging.getLogger(name)
