"""A headless client that behaves like the browser: real-time mic and camera."""
import asyncio
import io
import json
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"
CHUNK, SR = 512, 16000


def load_wav(name):
    with wave.open(str(ASSETS / f"{name}.wav")) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    voiced = np.flatnonzero(np.abs(x.astype(np.int32)) > 0.02 * np.abs(x).max())
    return x, voiced[0] / SR, (voiced[-1] + 1) / SR      # samples, onset s, end s


def load_jpeg(name):
    path = ASSETS / f"{name}.png"
    if not path.exists():
        path = ASSETS / "photos" / f"{name}.jpg"
    im = Image.open(path).convert("RGB")
    im.thumbnail((512, 512))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


class Client:
    def __init__(self, url):
        self.url = url
        self.frame = None
        self.events = []          # (perf_counter, message)
        self._speech = None
        self._rng = np.random.default_rng(0)

    async def __aenter__(self):
        self.ws = await websockets.connect(self.url, max_size=None)
        assert json.loads(await self.ws.recv())["type"] == "ready"
        self._tasks = [asyncio.ensure_future(f()) for f in (self._recv, self._mic, self._camera)]
        return self

    async def __aexit__(self, *exc):
        for t in self._tasks:
            t.cancel()
        await self.ws.close()

    async def _recv(self):
        async for msg in self.ws:
            t = time.perf_counter()
            if isinstance(msg, bytes):
                self.events.append((t, {"type": "audio", "turn": int.from_bytes(msg[4:8], "little"),
                                        "bytes": len(msg) - 8, "pcm": msg[8:]}))
            else:
                self.events.append((t, json.loads(msg)))

    async def _mic(self):
        """One 32 ms chunk per 32 ms, sent only once it has been 'recorded'."""
        start, n, offset = time.perf_counter(), 0, 0
        current = None
        while True:
            n += 1
            await asyncio.sleep(max(0, start + n * CHUNK / SR - time.perf_counter()))
            chunk = self._rng.integers(-30, 30, CHUNK).astype("<i2")   # room noise
            if self._speech and current is not self._speech:
                current, offset = self._speech, 0
                current["t0"] = time.perf_counter() - CHUNK / SR
            if current:
                part = current["x"][offset:offset + CHUNK]
                chunk[:len(part)] = part
                offset += CHUNK
                if offset >= len(current["x"]):
                    self._speech, current = None, None
            await self.ws.send(b"\x01" + chunk.tobytes())

    async def _camera(self):
        while True:
            if self.frame:
                await self.ws.send(b"\x02" + self.frame)
            await asyncio.sleep(0.25)

    def say(self, name):
        x, onset, end = load_wav(name)
        self._speech = {"x": x, "onset": onset, "end": end, "t0": None}
        return self._speech

    async def wait(self, predicate, since=0, timeout=20.0):
        deadline = time.perf_counter() + timeout
        i = since
        while time.perf_counter() < deadline:
            while i < len(self.events):
                if predicate(self.events[i][1]):
                    return self.events[i]
                i += 1
            await asyncio.sleep(0.005)
        raise TimeoutError("no matching server event")

    async def ask(self, name, finish=True):
        """Speak a clip; returns timings measured on the client."""
        mark = len(self.events)
        speech = self.say(name)
        t_audio, first = await self.wait(lambda m: m["type"] == "audio", mark)
        speech_end = speech["t0"] + speech["end"]
        result = {"ttfab_ms": (t_audio - speech_end) * 1000, "turn": first["turn"], "mark": mark,
                  "speech_t0": speech["t0"], "speech_end": speech_end}
        if finish:
            _, done = await self.wait(
                lambda m: m["type"] == "done" and m["turn"] == first["turn"], mark)
            await self.ws.send(json.dumps({"type": "playback_done", "turn": first["turn"]}))
            result.update(done["metrics"], ttfab_ms=result["ttfab_ms"],
                          server_ttfab_ms=done["metrics"]["ttfab_ms"])
        return result

    async def show(self, image, settle=1.5):
        self.frame = load_jpeg(image)
        await asyncio.sleep(settle)

    async def reset(self):
        await self.ws.send(json.dumps({"type": "reset"}))
        await asyncio.sleep(0.6)
