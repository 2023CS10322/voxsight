"""The remote backend against a minimal fake OpenAI-compatible server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

from voxsight.config import Config
from voxsight.llm.base import Request
from voxsight.llm.openai_compat import OpenAICompatVLM
from voxsight.vision import Keyframe

SEEN = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["A ", "red ", "circle."]:
            chunk = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


def test_streams_tokens_and_sends_image_and_history():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    vlm = OpenAICompatVLM(Config(openai_url=f"http://127.0.0.1:{server.server_port}/v1"))
    request = Request((("hi", "hello"),), Keyframe(1, Image.new("RGB", (32, 32)), 0))
    pieces = []
    vlm.generate(request, "What is it?", pieces.append, threading.Event())
    server.shutdown()
    assert "".join(pieces) == "A red circle."
    messages = SEEN[-1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg")
