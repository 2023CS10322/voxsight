"""Vision-language model backends."""
from __future__ import annotations

from ..config import Config
from .base import VLM, Request

__all__ = ["VLM", "Request", "create_vlm"]


def create_vlm(cfg: Config) -> VLM:
    if cfg.llm_backend == "mlx":
        from .mlx_smolvlm import MLXSmolVLM

        return MLXSmolVLM(cfg)
    if cfg.llm_backend == "openai":
        from .openai_compat import OpenAICompatVLM

        return OpenAICompatVLM(cfg)
    raise ValueError(f"unknown llm_backend: {cfg.llm_backend}")
