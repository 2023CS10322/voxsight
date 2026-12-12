"""Runtime configuration. Every field can be overridden with VOX_<FIELD_NAME>."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000
VAD_WINDOW = 512                      # samples per Silero window at 16 kHz
VAD_WINDOW_MS = 1000 * VAD_WINDOW / SAMPLE_RATE  # 32 ms


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8000

    # VAD / endpointing
    vad_threshold: float = 0.5        # speech onset probability
    vad_release: float = 0.35         # below this a window counts as silence
    onset_ms: int = 64                # consecutive speech needed to open a turn
    barge_threshold: float = 0.6      # stricter while the agent is audible
    barge_onset_ms: int = 64
    speculate_ms: int = 96            # silence before speculative inference starts
    endpoint_ms: int = 320            # silence before the turn is committed
    min_speech_ms: int = 200          # shorter bursts are discarded as noise
    preroll_ms: int = 320
    max_utterance_s: float = 20.0
    merge_window_ms: int = 500        # resume this soon after commit = same utterance

    # vision
    frame_size: int = 512
    change_pixel: float = 0.18        # thumbnail pixel counts as changed above this
    change_area: float = 0.006        # fraction of changed pixels that makes a keyframe
    change_brightness: float = 0.15   # overall brightness jump
    settle_max_ms: int = 1000

    # models
    llm_backend: str = "mlx" if sys.platform == "darwin" else "openai"
    mlx_model: str = "mlx-community/SmolVLM2-500M-Video-Instruct-mlx"
    quant_bits: int = 8               # 0 disables quantisation of the decoder
    wired_mb: int = 1536              # model memory pinned in RAM (macOS); 0 disables
    openai_url: str = "http://127.0.0.1:8080/v1"
    openai_model: str = "smolvlm2"
    openai_api_key: str = ""
    asr_model: str = "csukuangfj/sherpa-onnx-moonshine-base-en-int8"
    tts_model: str = "csukuangfj/vits-piper-en_US-amy-low"
    tts_speed: float = 1.1
    vad_model: str = str(ROOT / "models" / "silero_vad.onnx")
    num_threads: int = 4
    keepwarm_ms: int = 250            # model keep-alive while listening; 0 disables

    # dialogue
    system_prompt: str = ("You are a voice assistant looking through the user's camera. "
                          "Answer in one short sentence.")
    max_history_turns: int = 3
    max_tokens: int = 60

    metrics_path: str = str(ROOT / "runs" / "metrics.jsonl")

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls()
        for f in fields(cls):
            raw = os.environ.get("VOX_" + f.name.upper())
            if raw is not None:
                setattr(cfg, f.name, type(getattr(cfg, f.name))(raw))
        return cfg
