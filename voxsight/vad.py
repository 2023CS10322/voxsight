"""Voice activity detection and two-stage endpointing.

``SileroVAD`` turns a 32 ms window into a speech probability. ``Endpointer`` is a
pure state machine over those probabilities, so it can be unit tested without
audio or models.
"""
from __future__ import annotations

from enum import Enum
from typing import List

import numpy as np

from .config import SAMPLE_RATE, VAD_WINDOW, VAD_WINDOW_MS, Config


class SileroVAD:
    CONTEXT = 64

    def __init__(self, model_path: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)

    def prob(self, window: np.ndarray) -> float:
        assert window.shape == (VAD_WINDOW,)
        x = np.concatenate([self._context, window]).astype(np.float32)[None]
        out, self._state = self._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self._context = window[-self.CONTEXT:]
        return float(out[0, 0])


class Event(str, Enum):
    SPEECH_START = "speech_start"
    SPECULATE = "speculate"   # short silence: start inference, hold the output
    RESUME = "resume"         # speech continued: discard the speculative result
    ENDPOINT = "endpoint"     # silence long enough: commit the turn
    DISCARD = "discard"       # burst too short to be an utterance


class Endpointer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self._onset = 0
        self._silence_ms = 0.0
        self._speech_ms = 0.0
        self._speculated = False

    def process(self, prob: float, agent_audible: bool = False) -> List[Event]:
        cfg = self.cfg
        if not self.in_speech:
            threshold = cfg.barge_threshold if agent_audible else cfg.vad_threshold
            needed = cfg.barge_onset_ms if agent_audible else cfg.onset_ms
            self._onset = self._onset + 1 if prob >= threshold else 0
            if self._onset * VAD_WINDOW_MS >= needed:
                self.in_speech = True
                self._speech_ms = self._onset * VAD_WINDOW_MS
                self._silence_ms = 0.0
                self._speculated = False
                return [Event.SPEECH_START]
            return []

        # Hysteresis: probabilities between release and threshold keep the state.
        if prob >= cfg.vad_release:
            self._speech_ms += VAD_WINDOW_MS
            self._silence_ms = 0.0
            if self._speculated:
                self._speculated = False
                return [Event.RESUME]
            return []

        self._silence_ms += VAD_WINDOW_MS
        long_enough = self._speech_ms >= cfg.min_speech_ms
        if self._silence_ms >= cfg.endpoint_ms:
            self.reset()
            return [Event.ENDPOINT if long_enough else Event.DISCARD]
        if long_enough and not self._speculated and self._silence_ms >= cfg.speculate_ms:
            self._speculated = True
            return [Event.SPECULATE]
        return []

    @property
    def silence_ms(self) -> float:
        return self._silence_ms
