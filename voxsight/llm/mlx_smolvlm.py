"""SmolVLM2 on Apple silicon with a pre-filled prompt cache.

The prompt is laid out as  [system][history]User:[image] | [question]Assistant:
Everything left of the bar is encoded into the KV cache while the user is still
speaking, so only the question has to be processed after they stop. After each
generation the cache is trimmed back to the bar and can be reused.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
from mlx.utils import tree_map
from PIL import Image

from ..config import Config
from ..vision import Keyframe
from .base import VLM, Request

log = logging.getLogger("voxsight")
_EOU = "<end_of_utterance>"
_IMAGE_TOKENS = 64          # one 512x512 tile, no image splitting
_IMAGE_SIZE = 512


def preprocess(image: Image.Image):
    """Resize the long edge to 512, pad, scale to [-1, 1]. Returns (pixels, mask)."""
    scale = _IMAGE_SIZE / max(image.size)
    w, h = (max(1, round(s * scale)) for s in image.size)
    rgb = np.asarray(image.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
    pixels = np.zeros((_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.float32)
    mask = np.zeros((_IMAGE_SIZE, _IMAGE_SIZE), dtype=np.int32)
    pixels[:h, :w] = rgb / 127.5 - 1.0
    mask[:h, :w] = 1
    return pixels.transpose(2, 0, 1)[None, None], mask[None, None]


class MLXSmolVLM(VLM):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._loaded = False

    def _load(self) -> None:
        # Called on the inference thread: MLX streams are bound to their thread.
        if self._loaded:
            return
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_vlm.utils import load_model
        from transformers import AutoTokenizer

        from ..asr import model_dir

        self.mx = mx
        self._make_cache, self._trim = make_prompt_cache, trim_prompt_cache
        # Load weights and tokenizer only: image preprocessing is our own, so the
        # transformers processor (and with it torch) is not needed. model_dir()
        # reads the local cache first, so startup works offline.
        path = Path(model_dir(self.cfg.mlx_model))
        self.model = load_model(path)
        self.tok = AutoTokenizer.from_pretrained(path)
        # Half-precision vision tower: the largest saving on an 8 GB machine.
        self.model.vision_model.update(tree_map(
            lambda a: a.astype(mx.float16) if a.dtype == mx.float32 else a,
            self.model.vision_model.parameters()))
        self.lm = self.model.language_model
        if self.cfg.quant_bits:
            nn.quantize(self.lm, bits=self.cfg.quant_bits, group_size=64)
            mx.eval(self.lm.parameters())
        mx.eval(self.model.parameters())
        # Pin model buffers in RAM so macOS cannot swap them out between turns.
        if self.cfg.wired_mb and hasattr(mx, "set_wired_limit"):
            try:
                mx.set_wired_limit(self.cfg.wired_mb * 1024 * 1024)
            except Exception:
                log.warning("could not wire model memory", exc_info=True)
        mx.set_cache_limit(256 * 1024 * 1024)
        active = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
        log.info("model memory: %.0f MB", active() / 1e6)
        self._eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids(_EOU)}
        self._features: "OrderedDict[int, object]" = OrderedDict()
        self._cache = None
        self._cache_key = None
        self._loaded = True

    # -- prompt assembly -------------------------------------------------
    def _ids(self, text: str):
        return self.mx.array([self.tok.encode(text, add_special_tokens=False)])

    def _embed(self, ids, pixels=None, mask=None):
        out = (self.model.get_input_embeddings(ids) if pixels is None else
               self.model.get_input_embeddings(ids, pixels, pixel_attention_mask=mask))
        if isinstance(out, tuple):
            out = out[0]
        return getattr(out, "inputs_embeds", out)

    def _image_block(self, frame: Keyframe):
        """Vision features for a keyframe (the most expensive step), cached by id."""
        if frame.id not in self._features:
            pixels, mask = preprocess(frame.image)
            ids = self._ids("<fake_token_around_image><global-img>" + "<image>" * _IMAGE_TOKENS
                            + "<fake_token_around_image>")
            emb = self._embed(ids, self.mx.array(pixels), self.mx.array(mask))
            self.mx.eval(emb)
            self._features[frame.id] = emb
            while len(self._features) > 4:
                self._features.popitem(last=False)
        return self._features[frame.id]

    def _prefix_text(self, request: Request) -> str:
        parts = [f"<|im_start|>System: {self.cfg.system_prompt}{_EOU}\n"]
        for user, assistant in request.history:
            parts.append(f"User: {user}{_EOU}\nAssistant: {assistant}{_EOU}\n")
        parts.append("User:")
        return "".join(parts)

    # -- VLM interface ---------------------------------------------------
    def prepare(self, request: Request) -> None:
        self._load()
        key = (request.history, request.frame.id if request.frame else None)
        if key == self._cache_key:
            return
        mx = self.mx
        emb = self._embed(self._ids(self._prefix_text(request)))
        if request.frame is not None:
            emb = mx.concatenate([emb, self._image_block(request.frame)], axis=1)
        cache = self._make_cache(self.lm)
        self._cache_key = None
        out = self.lm(mx.zeros(emb.shape[:2], dtype=mx.int32), inputs_embeds=emb, cache=cache)
        mx.eval(getattr(out, "logits", out), [c.state for c in cache])
        self._cache, self._cache_key = cache, key

    def generate(self, request: Request, question: str, on_text: Callable[[str], None],
                 cancel: threading.Event) -> None:
        self.prepare(request)
        if cancel.is_set():
            return
        mx = self.mx
        prefix_len = self._cache[0].offset
        space = "" if request.frame is not None else " "
        ids = self._ids(f"{space}{question}{_EOU}\nAssistant:")
        try:
            tokens, emitted = [], ""
            while len(tokens) < self.cfg.max_tokens and not cancel.is_set():
                out = self.lm(ids, cache=self._cache)
                nxt = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
                token = nxt.item()
                if token in self._eos:
                    break
                tokens.append(token)
                ids = nxt[None]
                text = self.tok.decode(tokens)
                if not text.endswith("�") and len(text) > len(emitted):
                    on_text(text[len(emitted):])
                    emitted = text
        finally:
            self._trim(self._cache, self._cache[0].offset - prefix_len)

    def keepwarm(self) -> None:
        # One token through every layer keeps weights resident and the GPU clocked
        # up; both matter after idle time, especially under memory pressure.
        if not self._loaded or self._cache_key is None:
            return
        prefix_len = self._cache[0].offset
        try:
            out = self.lm(self.mx.array([[1]]), cache=self._cache)
            self.mx.eval(getattr(out, "logits", out))
        finally:
            self._trim(self._cache, self._cache[0].offset - prefix_len)

    def warmup(self) -> None:
        self._load()
        frame = Keyframe(0, Image.new("RGB", (640, 480), "gray"), time.monotonic())
        for history in ((), (("hello", "Hi there."),)):
            self.generate(Request(history, frame), "What do you see?", lambda _: None,
                          threading.Event())
        self._features.clear()
        self._cache_key = None
