"""Run a scripted conversation against the live server and render it as a video.

Everything shown comes from the real session: the agent's audio is what the server
streamed, captions are its transcript/answer events, and the HUD numbers are the
client-measured TTFAB and barge-in latency. Input (voice + camera) is simulated.

    python bench/make_demo.py            -> demo/out/demo.mp4, demo/out/demo.json
"""
import argparse
import asyncio
import json
import subprocess
import textwrap
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from client import ASSETS, Client, load_wav

OUT = Path(__file__).resolve().parent.parent / "demo" / "out"
SR, FPS, W, H = 16000, 10, 960, 540


def font(size):
    for p in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


async def scenario(url):
    log = {"camera": [], "user": [], "agent": [], "notes": []}
    async with Client(url) as c:
        t0 = time.perf_counter()
        rel = lambda t: t - t0

        def camera(name):
            log["camera"].append((rel(time.perf_counter()), name))

        async def turn(clip, label):
            mark = len(c.events)
            res = await c.ask(clip)
            log["user"].append({"t": rel(res["speech_t0"]), "end": rel(res["speech_end"]),
                                "clip": clip, "text": res["user"]})
            log["notes"].append({"t": rel(res["speech_end"]) + res["ttfab_ms"] / 1000,
                                 "text": f"{label}: first audio {res['ttfab_ms']:.0f} ms after you stopped"})
            return res, mark

        await c.reset()
        for image, clip in (("red_circle", "circle_color"), ("green_three", "count"),
                            ("living", "living")):
            if image == "living":
                await c.reset()      # "Clear memory": the next scene is unrelated
                log["notes"].append({"t": rel(time.perf_counter()), "text": "conversation memory cleared"})
            camera(image)
            await c.show(image, 1.5)
            await turn(clip, "TTFAB")
            if clip == "count":
                await turn("followup", "TTFAB (follow-up uses memory)")
            await asyncio.sleep(1.0)
        await c.reset()
        camera("baseball")
        await c.show("baseball", 1.5)
        mark = len(c.events)
        first = await c.ask("describe", finish=False)
        log["user"].append({"t": rel(first["speech_t0"]), "end": rel(first["speech_end"]),
                            "clip": "describe",
                            "text": "Please describe everything you can see in this picture, in detail."})
        await asyncio.sleep(0.7)
        speech = c.say("interrupt")
        t_stop, _ = await c.wait(lambda m: m["type"] == "interrupt", mark)
        stop_ms = (t_stop - (speech["t0"] + speech["onset"])) * 1000
        log["user"].append({"t": rel(speech["t0"]), "end": rel(speech["t0"] + speech["end"]),
                            "clip": "interrupt", "text": "Stop, wait a second."})
        log["notes"].append({"t": rel(t_stop), "text": f"BARGE-IN: playback stopped {stop_ms:.0f} ms after speech onset", "cut": True})
        log["interrupt_at"] = rel(t_stop)
        await asyncio.sleep(4.0)
        await c.reset()
        camera("stopsign")
        await c.show("stopsign", 1.5)
        await turn("sign", "TTFAB")
        await asyncio.sleep(1.5)
        end = rel(time.perf_counter())
        for t, m in c.events:
            if m["type"] == "audio":
                log["agent"].append({"t": rel(t), "pcm": m["pcm"], "turn": m["turn"]})
            elif m["type"] == "chunk":
                log.setdefault("answers", []).append({"t": rel(t), "text": m["text"], "turn": m["turn"]})
        log["end"] = end
    return log


def mix(log):
    n = int((log["end"] + 1) * SR)
    track = np.zeros(n, dtype=np.float32)
    for u in log["user"]:
        x, _, _ = load_wav(u["clip"])
        i = int(u["t"] * SR)
        seg = x.astype(np.float32)[: max(0, n - i)] / 32768 * 0.6
        track[i:i + len(seg)] += seg
    head = 0
    stop = log.get("interrupt_at")
    for a in log["agent"]:
        pcm = np.frombuffer(a["pcm"], dtype="<i2").astype(np.float32) / 32768
        i = max(int(a["t"] * SR), head)
        seg = pcm[: max(0, n - i)]
        if stop is not None and a["t"] < stop < a["t"] + 30:
            seg = seg[: max(0, int((stop - i / SR) * SR))]    # playback flushed
        track[i:i + len(seg)] += seg
        head = i + len(pcm)
    return np.clip(track, -1, 1)


def frames(log):
    shots = [(t, Image.open(ASSETS / (n + ".png" if (ASSETS / (n + ".png")).exists() else f"photos/{n}.jpg")).convert("RGB"))
             for t, n in log["camera"]]
    fs, fl, fm = font(26), font(22), font(18)
    for k in range(int(log["end"] * FPS)):
        t = k / FPS
        img = Image.new("RGB", (W, H), (15, 18, 22))
        d = ImageDraw.Draw(img)
        cur = [im for ts, im in shots if ts <= t]
        if cur:
            cam = cur[-1].copy()
            cam.thumbnail((440, 330))
            img.paste(cam, (20, 70))
        d.text((20, 20), "VoxSight  -  streaming multimodal voice agent (simulated mic + camera)", fill=(232, 234, 237), font=fs)
        d.text((20, 410), "camera", fill=(138, 146, 158), font=fm)
        speaking_user = any(u["t"] <= t <= u.get("end", u["t"] + 3) for u in log["user"])
        d.text((20, 440), "mic: you are speaking" if speaking_user else "mic: listening",
               fill=(120, 220, 150) if speaking_user else (138, 146, 158), font=fl)
        lines = []
        events = [(u["t"], "You: " + u["text"], (156, 195, 255)) for u in log["user"]]
        spoken = {}
        for ans in log.get("answers", []):
            spoken.setdefault(ans["turn"], [ans["t"], []])[1].append(ans["text"])
        events += [(v[0], "Agent: " + " ".join(v[1]), (232, 234, 237)) for v in spoken.values()]
        for ts, text, color in sorted(events, key=lambda e: e[0]):
            if ts <= t:
                lines += [(line, color) for line in textwrap.wrap(text, 38)] + [("", color)]
        for n, (line, color) in enumerate(lines[-13:]):
            d.text((490, 70 + n * 28), line, fill=color, font=fl)
        for note in log["notes"]:
            if note["t"] <= t < note["t"] + 3.5:
                color = (255, 140, 120) if note.get("cut") else (120, 220, 150)
                d.rectangle((20, 480, W - 20, 520), outline=color)
                d.text((32, 487), note["text"], fill=color, font=fl)
        yield np.asarray(img)


def encode(log, path):
    import imageio_ffmpeg

    track = mix(log)
    OUT.mkdir(parents=True, exist_ok=True)
    wav = OUT / "demo.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((track * 32767).astype("<i2").tobytes())
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-shortest", str(path)], stdin=subprocess.PIPE)
    for f in frames(log):
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    args = ap.parse_args()
    log = asyncio.run(scenario(args.url))
    OUT.mkdir(parents=True, exist_ok=True)
    encode(log, OUT / "demo.mp4")
    slim = {k: v for k, v in log.items() if k != "agent"}
    (OUT / "demo.json").write_text(json.dumps(slim, indent=2))
    print("wrote", OUT / "demo.mp4")
