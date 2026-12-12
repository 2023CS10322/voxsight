"""Split a token stream into speakable chunks.

The first chunk is cut early to minimise time-to-first-audio; later chunks are
longer so the speech keeps natural prosody.
"""
from __future__ import annotations

from typing import List

_SENTENCE = ".!?"
_CLAUSE = ",;:"


class Chunker:
    def __init__(self, first_max_words: int = 4, max_words: int = 12):
        self.first_max_words = first_max_words
        self.max_words = max_words
        self._buf = ""
        self._emitted = 0

    def push(self, piece: str) -> List[str]:
        out: List[str] = []
        # A piece that starts with whitespace proves the buffered text ends on a word.
        if piece[:1].isspace() and self._ready(self._buf):
            out.append(self._take())
        self._buf += piece
        stripped = self._buf.rstrip()
        # Punctuation is only final once followed by space, so "3.5" stays whole.
        if stripped != self._buf and stripped.endswith(tuple(_SENTENCE + _CLAUSE)) \
                and self._ready(self._buf):
            out.append(self._take())
        return out

    def flush(self) -> List[str]:
        return [self._take()] if self._buf.strip() else []

    def _ready(self, text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        words = len(text.split())
        first = self._emitted == 0
        if text[-1] in _SENTENCE:
            return True
        if text[-1] in _CLAUSE:
            return words >= (2 if first else 6)
        return words >= (self.first_max_words if first else self.max_words)

    def _take(self) -> str:
        chunk, self._buf = self._buf.strip(), ""
        self._emitted += 1
        return chunk
