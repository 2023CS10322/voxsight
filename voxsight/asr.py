"""Speech recognition (Moonshine through sherpa-onnx, CPU)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE, Config


def model_dir(repo: str) -> str:
    """Accept either a local directory or a Hugging Face repo id."""
    if Path(repo).is_dir():
        return repo
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return snapshot_download(repo, ignore_patterns=["test_wavs/*"])


class ASR:
    def __init__(self, cfg: Config):
        import sherpa_onnx

        d = model_dir(cfg.asr_model)
        self._rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=f"{d}/preprocess.onnx",
            encoder=f"{d}/encode.int8.onnx",
            uncached_decoder=f"{d}/uncached_decode.int8.onnx",
            cached_decoder=f"{d}/cached_decode.int8.onnx",
            tokens=f"{d}/tokens.txt",
            num_threads=cfg.num_threads,
        )

    def transcribe(self, audio: np.ndarray) -> str:
        stream = self._rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self._rec.decode_stream(stream)
        return stream.result.text.strip()
