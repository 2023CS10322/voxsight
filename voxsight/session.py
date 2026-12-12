"""One conversation: ingestion -> endpointing -> inference -> playback control.

Three concerns are kept apart and talk through events and queues:
  ingestion  feed_audio / feed_frame      (never blocks on a model)
  inference  Turn._produce                (ASR -> VLM stream -> chunker -> TTS)
  rendering  Turn._deliver                (holds output until the turn commits)
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import struct
import re
import threading
import time
from collections import deque
from typing import Awaitable, Callable, Deque, List, Optional, Tuple

import numpy as np
from PIL import Image

from .chunker import Chunker
from .config import SAMPLE_RATE, VAD_WINDOW, VAD_WINDOW_MS
from .engine import Engine
from .llm import Request
from .vad import Endpointer, Event, SileroVAD
from .vision import KeyframeSelector

log = logging.getLogger("voxsight")
Send = Callable[[object], Awaitable[None]]


_STOP = re.compile(r"^(please )?(stop|wait|hold on|hang on|pause|quiet|be quiet|enough|never ?mind|"
                   r"ok(ay)?|that'?s enough)\b", re.I)


def is_stop_command(text: str) -> bool:
    """A short 'stop' that interrupted the agent is a command, not a question."""
    return len(text.split()) <= 4 and bool(_STOP.match(text.strip()))


def now_ms() -> float:
    return time.perf_counter() * 1000


class Turn:
    def __init__(self, turn_id: int, audio: np.ndarray, request: Request, speech_end: float):
        self.id = turn_id
        self.audio = audio
        self.request = request
        self.cancel = threading.Event()
        self.committed = asyncio.Event()
        self.outbox: asyncio.Queue = asyncio.Queue()
        self.tasks: List[asyncio.Task] = []
        self.user_text = ""
        self.chunks: List[Tuple[str, float]] = []     # (text, seconds) actually sent
        self.sent_all = False
        self.playback_done = False
        self.play_until = 0.0
        self.first_send: Optional[float] = None
        self.history_index: Optional[int] = None
        self.interrupting = False      # this utterance cut the previous answer short
        self.times = {"speech_end": speech_end, "start": now_ms()}

    def audible(self) -> bool:
        """Committed and either still producing or still playing on the client."""
        if not self.committed.is_set() or self.playback_done:
            return False
        return not self.sent_all or now_ms() < self.play_until + 200

    def spoken_text(self, played_ms: float) -> str:
        words, start = [], 0.0
        for text, seconds in self.chunks:
            if start >= played_ms:
                break
            parts = text.split()
            share = min(1.0, (played_ms - start) / (seconds * 1000))
            words += parts[:max(1, round(len(parts) * share))]
            start += seconds * 1000
        return " ".join(words)


class Session:
    def __init__(self, engine: Engine, send_json: Send, send_bytes: Send):
        self.engine = engine
        self.cfg = engine.cfg
        self._send_json = send_json
        self._send_bytes = send_bytes
        self.vad = SileroVAD(self.cfg.vad_model)
        self.endpointer = Endpointer(self.cfg)
        self.vision = KeyframeSelector(self.cfg)
        self.history: List[Tuple[str, str]] = []
        self.turn: Optional[Turn] = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll: Deque[np.ndarray] = deque(
            maxlen=int(self.cfg.preroll_ms / VAD_WINDOW_MS) + 1)
        self._utterance: List[np.ndarray] = []
        self._carry: Optional[np.ndarray] = None
        self._turns = 0
        self._prepare_task: Optional[asyncio.Task] = None
        self._prepare_again = False
        self._interrupted: dict = {}
        self._last_keepwarm = 0.0
        self._after_barge = False

    # ------------------------------------------------------------ ingestion
    async def feed_audio(self, pcm: bytes) -> None:
        samples = np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        self._pending = np.concatenate([self._pending, samples])
        while len(self._pending) >= VAD_WINDOW:
            window, self._pending = self._pending[:VAD_WINDOW], self._pending[VAD_WINDOW:]
            await self._on_window(window)

    async def feed_frame(self, jpeg: bytes) -> None:
        try:
            image = Image.open(io.BytesIO(jpeg))
            image.draft("RGB", (self.cfg.frame_size, self.cfg.frame_size))
            image = image.convert("RGB")
        except Exception:
            log.warning("dropping undecodable frame")
            return
        image.thumbnail((self.cfg.frame_size, self.cfg.frame_size))
        keyframe = self.vision.offer(image)
        if keyframe:
            self._prepare()
            await self._send_json({"type": "keyframe", "id": keyframe.id,
                                   "frames": self.vision.stats.frames,
                                   "keyframes": self.vision.stats.keyframes})

    async def control(self, message: dict) -> None:
        kind = message.get("type")
        if kind == "playback_done":
            if self.turn and self.turn.id == message.get("turn"):
                self.turn.playback_done = True
        elif kind == "interrupt_ack":
            detected = self._interrupted.pop(message.get("turn"), None)
            if detected is not None:
                self._log({"event": "interrupt_ack", "turn": message.get("turn"),
                           "detect_to_ack_ms": round(now_ms() - detected, 1)})
        elif kind == "reset":
            self._cancel_turn()
            self.history.clear()
            self.endpointer.reset()
            self.vad.reset()
            self._utterance, self._carry = [], None
            self._prepare()

    async def close(self) -> None:
        self._cancel_turn()
        if self._prepare_task:
            self._prepare_task.cancel()

    # ---------------------------------------------------------- endpointing
    async def _on_window(self, window: np.ndarray) -> None:
        prob = self.vad.prob(window)
        self._preroll.append(window)
        was_speaking = self.endpointer.in_speech
        audible = bool(self.turn and self.turn.audible())
        silence_before = self.endpointer.silence_ms
        events = self.endpointer.process(prob, audible)
        if was_speaking:
            self._utterance.append(window)
            if len(self._utterance) * VAD_WINDOW > self.cfg.max_utterance_s * SAMPLE_RATE \
                    and not events:
                self.endpointer.reset()
                events = [Event.ENDPOINT]

        # Only while speech is actually arriving, so it never delays inference.
        if (self.cfg.keepwarm_ms and self.endpointer.in_speech and prob >= self.cfg.vad_release
                and not audible and now_ms() - self._last_keepwarm >= self.cfg.keepwarm_ms):
            self._last_keepwarm = now_ms()
            self.engine.keepwarm()

        for event in events:
            if event is Event.SPEECH_START:
                self._utterance = list(self._preroll)
                await self._barge_in()
                await self._send_json({"type": "vad", "speaking": True})
            elif event is Event.SPECULATE:
                self._start_turn(self.endpointer.silence_ms)
            elif event is Event.RESUME:
                self._cancel_turn()
            elif event is Event.ENDPOINT:
                await self._send_json({"type": "vad", "speaking": False})
                if self.turn is None:
                    self._start_turn(silence_before + VAD_WINDOW_MS)
                self._carry = None
                self.turn.times["commit"] = now_ms()
                self.turn.committed.set()
            elif event is Event.DISCARD:
                await self._send_json({"type": "vad", "speaking": False})
                self._cancel_turn()

    async def _barge_in(self) -> None:
        turn = self.turn
        if turn is None:
            return
        if not turn.audible():
            self.turn = None
            return
        detected = now_ms()
        self._interrupted[turn.id] = detected
        await self._send_json({"type": "interrupt", "turn": turn.id})
        self._cancel_turn()
        self._after_barge = True
        played = detected - turn.first_send if turn.first_send else 0.0
        resumed_quickly = detected - turn.times.get("commit", 0) < self.cfg.merge_window_ms
        if resumed_quickly and played < 400:
            # The "endpoint" was only a pause: glue the two halves together.
            self._carry = turn.audio
            self._drop_history(turn)
        else:
            self._amend_history(turn, played)
        self._log({"event": "barge_in", "turn": turn.id, "played_ms": round(played),
                   "server_cancel_ms": round(now_ms() - detected, 2),
                   "merged": self._carry is not None})
        self._prepare()

    # ------------------------------------------------------------ inference
    def _request(self) -> Request:
        return Request(tuple(self.history), self.vision.current)

    def _start_turn(self, silence_ms: float) -> None:
        self._turns += 1
        audio = np.concatenate(self._utterance)
        if self._carry is not None:
            audio = np.concatenate([self._carry, audio])
        turn = Turn(self._turns, audio, self._request(), now_ms() - silence_ms)
        turn.tasks = [asyncio.ensure_future(self._produce(turn)),
                      asyncio.ensure_future(self._deliver(turn))]
        turn.interrupting, self._after_barge = self._after_barge, False
        self.turn = turn

    def _cancel_turn(self) -> None:
        turn, self.turn = self.turn, None
        if turn is None:
            return
        turn.times["cancelled"] = now_ms()
        turn.cancel.set()
        for task in turn.tasks:
            task.cancel()

    async def _produce(self, turn: Turn) -> None:
        loop = asyncio.get_running_loop()
        engine = self.engine
        try:
            turn.user_text = await loop.run_in_executor(
                engine.asr_pool, engine.asr.transcribe, turn.audio)
            turn.times["asr"] = now_ms()
            if not turn.user_text or turn.cancel.is_set():
                return
            turn.outbox.put_nowait({"type": "transcript", "turn": turn.id,
                                    "text": turn.user_text})
            if turn.interrupting and is_stop_command(turn.user_text):
                return                    # obey the interruption: stay silent

            tokens: asyncio.Queue = asyncio.Queue()

            def on_text(piece: str) -> None:
                loop.call_soon_threadsafe(tokens.put_nowait, piece)

            generation = loop.run_in_executor(
                engine.vlm_pool, engine.vlm.generate, turn.request, turn.user_text,
                on_text, turn.cancel)
            generation.add_done_callback(lambda _: tokens.put_nowait(None))
            generation.add_done_callback(lambda _: self._generation_ended(turn))

            chunker = Chunker()
            while True:
                piece = await tokens.get()
                if piece is None:
                    break
                turn.times.setdefault("llm_first", now_ms())
                for chunk in chunker.push(piece):
                    await self._speak(turn, chunk)
            await generation          # surfaces model errors
            for chunk in chunker.flush():
                await self._speak(turn, chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("turn %d failed", turn.id)
            turn.outbox.put_nowait({"type": "error", "message": str(exc)})
        finally:
            turn.outbox.put_nowait(None)

    def _generation_ended(self, turn: Turn) -> None:
        if "cancelled" in turn.times:
            self._log({"event": "generation_stopped", "turn": turn.id,
                       "after_cancel_ms": round(now_ms() - turn.times["cancelled"], 1)})

    async def _speak(self, turn: Turn, text: str) -> None:
        pcm, seconds = await asyncio.get_running_loop().run_in_executor(
            self.engine.tts_pool, self.engine.tts.synthesize, text)
        turn.times.setdefault("tts_first", now_ms())
        turn.outbox.put_nowait((text, pcm, seconds))

    # ------------------------------------------------------------ rendering
    async def _deliver(self, turn: Turn) -> None:
        await turn.committed.wait()
        index = 0
        while True:
            item = await turn.outbox.get()
            if item is None:
                break
            if isinstance(item, dict):
                await self._send_json(item)
                continue
            text, pcm, seconds = item
            sent = now_ms()
            if turn.first_send is None:
                turn.first_send = sent
            turn.play_until = max(turn.play_until, sent) + seconds * 1000
            turn.chunks.append((text, seconds))
            await self._send_json({"type": "chunk", "turn": turn.id, "index": index,
                                   "text": text, "sample_rate": self.engine.tts.sample_rate})
            await self._send_bytes(struct.pack("<BBHI", 1, 0, index, turn.id) + pcm)
            index += 1
        turn.sent_all = True
        metrics = self._metrics(turn)
        await self._send_json({"type": "done", "turn": turn.id, "metrics": metrics})
        if turn.chunks:
            turn.history_index = len(self.history)
            self.history.append((turn.user_text, " ".join(t for t, _ in turn.chunks)))
            self._trim_history()
        self._log(metrics)
        self._prepare()

    # -------------------------------------------------------------- context
    def _trim_history(self) -> None:
        overflow = len(self.history) - self.cfg.max_history_turns
        if overflow > 0:
            del self.history[:overflow]
            if self.turn and self.turn.history_index is not None:
                self.turn.history_index -= overflow

    def _amend_history(self, turn: Turn, played_ms: float) -> None:
        """Remember only what the user actually heard."""
        heard = turn.spoken_text(played_ms)
        if not turn.user_text or not heard:
            self._drop_history(turn)
            return
        entry = (turn.user_text, heard + " ...")
        if turn.history_index is not None:
            self.history[turn.history_index] = entry
        else:
            self.history.append(entry)
            self._trim_history()

    def _drop_history(self, turn: Turn) -> None:
        if turn.history_index is not None:
            del self.history[turn.history_index]

    def _prepare(self) -> None:
        """Pre-fill the model cache in the background; coalesces bursts."""
        if self._prepare_task and not self._prepare_task.done():
            self._prepare_again = True
            return
        self._prepare_task = asyncio.ensure_future(self._prepare_loop())

    async def _prepare_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            self._prepare_again = False
            try:
                await loop.run_in_executor(
                    self.engine.vlm_pool, self.engine.vlm.prepare, self._request())
            except Exception:
                log.exception("context pre-fill failed")
            if not self._prepare_again:
                return

    # -------------------------------------------------------------- metrics
    def _metrics(self, turn: Turn) -> dict:
        t = turn.times
        end = t["speech_end"]

        def since(key: str) -> Optional[float]:
            return round(t[key] - end, 1) if key in t else None

        return {
            "event": "turn", "turn": turn.id, "user": turn.user_text,
            "answer": " ".join(c for c, _ in turn.chunks),
            "start_ms": since("start"), "asr_done_ms": since("asr"), "llm_first_ms": since("llm_first"),
            "tts_first_ms": since("tts_first"), "commit_ms": since("commit"),
            "ttfab_ms": round(turn.first_send - end, 1) if turn.first_send else None,
            "frames": self.vision.stats.frames, "keyframes": self.vision.stats.keyframes,
        }

    def _log(self, record: dict) -> None:
        log.info("%s", json.dumps(record))
        try:
            os.makedirs(os.path.dirname(self.cfg.metrics_path), exist_ok=True)
            with open(self.cfg.metrics_path, "a") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            log.warning("could not write metrics file")
