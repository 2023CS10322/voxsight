"""Any OpenAI-compatible vision server (llama.cpp, vLLM, hosted APIs).

Used on Linux / in Docker. llama.cpp keeps its own prompt cache, so the shared
prefix is warmed by prepare() with a one-token request.
"""
from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from typing import Callable

from ..config import Config
from .base import VLM, Request


class OpenAICompatVLM(VLM):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._prepared = None

    def _messages(self, request: Request, question: str) -> list:
        messages = [{"role": "system", "content": self.cfg.system_prompt}]
        for user, assistant in request.history:
            messages += [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]
        content = []
        if request.frame is not None:
            buf = io.BytesIO()
            request.frame.image.save(buf, "JPEG", quality=85)
            url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": question})
        return messages + [{"role": "user", "content": content}]

    def _open(self, messages: list, max_tokens: int):
        body = {"model": self.cfg.openai_model, "messages": messages, "stream": True,
                "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True}
        headers = {"Content-Type": "application/json"}
        if self.cfg.openai_api_key:
            headers["Authorization"] = f"Bearer {self.cfg.openai_api_key}"
        req = urllib.request.Request(f"{self.cfg.openai_url}/chat/completions",
                                     json.dumps(body).encode(), headers)
        return urllib.request.urlopen(req, timeout=60)

    def prepare(self, request: Request) -> None:
        key = (request.history, request.frame.id if request.frame else None)
        if key != self._prepared:
            with self._open(self._messages(request, " "), 1) as resp:
                resp.read()
            self._prepared = key

    def generate(self, request: Request, question: str, on_text: Callable[[str], None],
                 cancel: threading.Event) -> None:
        # Closing the response on cancel also stops generation on the server.
        with self._open(self._messages(request, question), self.cfg.max_tokens) as resp:
            for line in resp:
                if cancel.is_set():
                    return
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                choices = json.loads(line[5:]).get("choices") or [{}]
                piece = (choices[0].get("delta") or {}).get("content")
                if piece:
                    on_text(piece)
