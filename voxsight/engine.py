"""Process-wide models and the threads they run on."""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .asr import ASR
from .config import SAMPLE_RATE, Config
from .llm import create_vlm
from .tts import TTS

log = logging.getLogger("voxsight")


class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        # One thread per stage keeps the event loop free and lets ASR, the VLM
        # and TTS overlap. The VLM must stay on a single thread (MLX streams).
        self.asr_pool = ThreadPoolExecutor(1, "asr")
        self.vlm_pool = ThreadPoolExecutor(1, "vlm")
        self.tts_pool = ThreadPoolExecutor(1, "tts")
        self.asr = ASR(cfg)
        self.tts = TTS(cfg)
        self.vlm = create_vlm(cfg)
        self._clip = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self._keepwarm: list = []

    def keepwarm(self) -> None:
        """Fire-and-forget; skipped while a previous keep-alive is still queued."""
        if any(not f.done() for f in self._keepwarm):
            return
        self._keepwarm = [self.asr_pool.submit(self.asr.transcribe, self._clip),
                          self.vlm_pool.submit(self.vlm.keepwarm),
                          self.tts_pool.submit(self.tts.synthesize, "okay")]

    async def warmup(self) -> None:
        loop = asyncio.get_running_loop()
        t = time.perf_counter()
        # Warm ASR on real speech (our own TTS): silence never reaches the decoder.
        pcm, _ = await loop.run_in_executor(self.tts_pool, self.tts.synthesize,
                                            "What can you see in front of me right now?")
        speech = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if self.tts.sample_rate != SAMPLE_RATE:
            speech = np.interp(np.arange(0, len(speech), self.tts.sample_rate / SAMPLE_RATE),
                               np.arange(len(speech)), speech).astype(np.float32)
        self._clip = speech[:SAMPLE_RATE]
        for _ in range(2):
            await loop.run_in_executor(self.asr_pool, self.asr.transcribe, speech)
        await loop.run_in_executor(self.vlm_pool, self.vlm.warmup)
        log.info("models warmed up in %.1f s", time.perf_counter() - t)
