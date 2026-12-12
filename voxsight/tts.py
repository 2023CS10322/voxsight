"""Speech synthesis (Piper VITS voice through sherpa-onnx, CPU)."""
from __future__ import annotations

import glob
from typing import Tuple

import numpy as np

from .asr import model_dir
from .config import Config


class TTS:
    def __init__(self, cfg: Config):
        import sherpa_onnx

        d = model_dir(cfg.tts_model)
        self._speed = cfg.tts_speed
        self._tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=glob.glob(f"{d}/*.onnx")[0], tokens=f"{d}/tokens.txt",
                    data_dir=f"{d}/espeak-ng-data"),
                num_threads=cfg.num_threads)))
        self.sample_rate = self._tts.sample_rate

    def synthesize(self, text: str) -> Tuple[bytes, float]:
        """Returns (16-bit little-endian PCM, duration in seconds)."""
        audio = self._tts.generate(text, speed=self._speed)
        samples = np.asarray(audio.samples, dtype=np.float32)
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        return pcm, len(samples) / self.sample_rate
