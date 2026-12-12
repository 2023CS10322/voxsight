"""Pipeline behaviour with fake models: speculation, commit, barge-in, history."""
import asyncio
import json
import struct

import numpy as np
import pytest

from voxsight import session as session_module
from voxsight.config import Config
from voxsight.llm.base import VLM


class FakeVAD:
    def __init__(self, *_):
        pass

    def prob(self, window):
        return 0.99 if np.abs(window).max() > 0.1 else 0.0

    def reset(self):
        pass


class FakeVLM(VLM):
    def prepare(self, request):
        pass

    def generate(self, request, question, on_text, cancel):
        for piece in ["One", " two", " three", " four", " five", " six."]:
            if cancel.wait(0.01):
                return
            on_text(piece)


class FakeEngine:
    def __init__(self, cfg):
        from concurrent.futures import ThreadPoolExecutor

        self.cfg = cfg
        self.asr_pool = self.vlm_pool = self.tts_pool = ThreadPoolExecutor(4)
        self.vlm = FakeVLM()
        self.asr = type("A", (), {"transcribe": lambda _, a: "hello"})()
        self.tts = type("T", (), {"sample_rate": 16000,
                                  "synthesize": lambda _, t: (b"\0\0" * 16000, 1.0)})()

    def keepwarm(self):
        pass


SPEECH = struct.pack("<512h", *([20000, -20000] * 256))
SILENCE = bytes(1024)


async def feed(session, chunk, n):
    for _ in range(n):
        await session.feed_audio(chunk)
        await asyncio.sleep(0.005)


def make(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SileroVAD", FakeVAD)
    cfg = Config(metrics_path=str(tmp_path / "m.jsonl"))
    out = []

    async def send_json(m):
        out.append(m)

    async def send_bytes(b):
        out.append({"type": "audio", "turn": struct.unpack("<BBHI", b[:8])[3]})

    return session_module.Session(FakeEngine(cfg), send_json, send_bytes), out


def kinds(out):
    return [m["type"] for m in out]


def test_no_audio_leaves_before_commit(tmp_path, monkeypatch):
    async def scenario():
        session, out = make(tmp_path, monkeypatch)
        await feed(session, SPEECH, 12)
        await feed(session, SILENCE, 6)          # speculating, not yet committed
        await asyncio.sleep(0.2)
        assert "audio" not in kinds(out)
        await feed(session, SILENCE, 6)
        await asyncio.sleep(0.2)
        assert "audio" in kinds(out) and "done" in kinds(out)
        assert session.history == [("hello", "One two three four five six.")]

    asyncio.run(scenario())


def test_resumed_speech_discards_speculation(tmp_path, monkeypatch):
    async def scenario():
        session, out = make(tmp_path, monkeypatch)
        await feed(session, SPEECH, 12)
        await feed(session, SILENCE, 5)
        await feed(session, SPEECH, 5)
        await asyncio.sleep(0.2)
        assert "audio" not in kinds(out) and session.turn is None
        await session.close()

    asyncio.run(scenario())


def test_barge_in_stops_audio_and_keeps_only_what_was_heard(tmp_path, monkeypatch):
    async def scenario():
        session, out = make(tmp_path, monkeypatch)
        await feed(session, SPEECH, 12)
        await feed(session, SILENCE, 12)
        await asyncio.sleep(0.7)                 # agent audible for 0.7 s
        turn = session.turn.id
        await feed(session, SPEECH, 3)
        assert {"type": "interrupt", "turn": turn} in out
        cut = out.index({"type": "interrupt", "turn": turn})
        await asyncio.sleep(0.2)
        assert not [m for m in out[cut:] if m["type"] == "audio" and m["turn"] == turn]
        assert session.history[0][1].endswith("...")
        assert len(session.history[0][1].split()) < 6
        await session.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("frame", [b"", b"not a jpeg"])
def test_bad_frames_are_ignored(tmp_path, monkeypatch, frame):
    async def scenario():
        session, out = make(tmp_path, monkeypatch)
        await session.feed_frame(frame)
        assert out == []

    asyncio.run(scenario())


def test_stop_command_after_barge_in_gets_no_answer(tmp_path, monkeypatch):
    async def scenario():
        session, out = make(tmp_path, monkeypatch)
        session.engine.asr = type("A", (), {"transcribe": lambda _, a: "Stop, wait a second."})()
        await feed(session, SPEECH, 12)
        await feed(session, SILENCE, 12)
        await asyncio.sleep(0.5)
        await feed(session, SPEECH, 12)          # interrupts the first answer
        await feed(session, SILENCE, 12)
        await asyncio.sleep(0.4)
        interrupt = out.index(next(m for m in out if m["type"] == "interrupt"))
        assert "audio" not in kinds(out[interrupt:])
        assert kinds(out)[-1] == "done"
        await session.close()

    asyncio.run(scenario())


def test_is_stop_command():
    from voxsight.session import is_stop_command
    assert is_stop_command("Stop, wait a second.") and is_stop_command("okay")
    assert not is_stop_command("Stop sign color is what in this picture?")
    assert not is_stop_command("What color is the circle?")
