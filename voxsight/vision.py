"""Keyframe selection: decide which camera frames are worth encoding.

Each frame is reduced to a 64x48 colour thumbnail. A frame becomes a keyframe
when it differs from the last keyframe and the picture has stopped moving. The
difference measure ignores what a hand-held webcam does all the time:
  exposure flicker  -> the global gain is normalised away
  hand jitter       -> a pixel counts as changed only if it matches nothing in
                       the 3x3 neighbourhood of the reference
while still seeing small objects, including ones that differ only in colour.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from .config import Config

_ids = itertools.count(1)   # unique across sessions: the model caches features by id


@dataclass
class Keyframe:
    id: int
    image: Image.Image
    ts: float


@dataclass
class VisionStats:
    frames: int = 0
    keyframes: int = 0

    @property
    def skipped_ratio(self) -> float:
        return 1.0 - self.keyframes / self.frames if self.frames else 0.0


def signature(image: Image.Image) -> np.ndarray:
    thumb = image.convert("RGB").resize((64, 48), Image.BOX)
    return np.asarray(thumb, dtype=np.float32) / 255.0


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel change of a relative to b, robust to gain and 1 px shifts."""
    a = a * float(np.clip((b.mean() + 1e-3) / (a.mean() + 1e-3), 0.8, 1.25))
    padded = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
    best = None
    for dy in range(3):
        for dx in range(3):
            d = np.abs(a - padded[dy:dy + 48, dx:dx + 64]).max(axis=2)
            best = d if best is None else np.minimum(best, d)
    return best


class KeyframeSelector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.stats = VisionStats()
        self.current: Optional[Keyframe] = None
        self._key: Optional[np.ndarray] = None
        self._prev: Optional[np.ndarray] = None
        self._pending_since: Optional[float] = None

    def changed(self, a: np.ndarray, b: np.ndarray) -> bool:
        diff = difference(a, b)
        # Raw (not normalised) brightness: lights switching off is a real change.
        return bool((diff > self.cfg.change_pixel).mean() > self.cfg.change_area
                    or abs(float(a.mean() - b.mean())) > self.cfg.change_brightness)

    def offer(self, image: Image.Image, now: Optional[float] = None) -> Optional[Keyframe]:
        """Feed one frame; returns a new Keyframe if one was selected."""
        now = time.monotonic() if now is None else now
        self.stats.frames += 1
        sig = signature(image)
        prev, self._prev = self._prev, sig

        if self._key is None:
            return self._accept(image, sig, now)
        if not self.changed(sig, self._key):
            self._pending_since = None
            return None
        if self._pending_since is None:
            self._pending_since = now
        settled = prev is not None and \
            (difference(sig, prev) > self.cfg.change_pixel).mean() <= self.cfg.change_area
        waited_too_long = (now - self._pending_since) * 1000 >= self.cfg.settle_max_ms
        if settled or waited_too_long:
            return self._accept(image, sig, now)
        return None

    def _accept(self, image: Image.Image, sig: np.ndarray, now: float) -> Keyframe:
        self._key = sig
        self._pending_since = None
        self.stats.keyframes += 1
        self.current = Keyframe(next(_ids), image.convert("RGB"), now)
        return self.current
