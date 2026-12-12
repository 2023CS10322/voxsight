"""WebSocket transport and static client.

Client -> server  binary: 0x01 + PCM16 mono 16 kHz | 0x02 + JPEG frame
                  text:   {"type": "playback_done" | "interrupt_ack" | "reset", ...}
Server -> client  binary: <u8 1, u8 0, u16 chunk, u32 turn> + PCM16
                  text:   ready, vad, keyframe, transcript, chunk, done, interrupt, error
"""
from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Config
from .engine import Engine
from .session import Session

log = logging.getLogger("voxsight")


def create_app(cfg: Config) -> FastAPI:
    app = FastAPI(title="VoxSight")
    state = {}

    @app.on_event("startup")
    async def startup() -> None:
        state["engine"] = engine = Engine(cfg)
        await engine.warmup()

    @app.get("/health")
    def health() -> dict:
        return {"ok": "engine" in state, "backend": cfg.llm_backend}

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        origin = socket.headers.get("origin")
        if origin and urlparse(origin).netloc != socket.headers.get("host"):
            await socket.close(code=1008)      # refuse cross-site pages
            return
        await socket.accept()
        lock = asyncio.Lock()

        async def send_json(message: dict) -> None:
            async with lock:
                await socket.send_text(json.dumps(message))

        async def send_bytes(data: bytes) -> None:
            async with lock:
                await socket.send_bytes(data)

        session = Session(state["engine"], send_json, send_bytes)
        await send_json({"type": "ready"})
        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data:
                    if data[0] == 1:
                        await session.feed_audio(data[1:])
                    elif data[0] == 2:
                        await session.feed_frame(data[1:])
                elif message.get("text"):
                    try:
                        await session.control(json.loads(message["text"]))
                    except (ValueError, AttributeError):
                        log.warning("ignoring malformed control message")
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    app.mount("/", StaticFiles(directory=str(ROOT / "web"), html=True), name="web")
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config.from_env()
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
