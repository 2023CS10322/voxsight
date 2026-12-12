"""Phase 2: compute saved vs. visual information retained.

A scripted 4 fps camera stream with ground truth: static shots with sensor noise,
hand jitter, exposure flicker, hard cuts, slow pans and small objects appearing.
An "event" is retained if a keyframe showing the new content is selected within
1.5 s. Keyframes that do not correspond to any event are redundant.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from voxsight.config import Config                     # noqa: E402
from voxsight.vision import KeyframeSelector           # noqa: E402

ASSETS = ROOT / "bench" / "assets"
FPS, W, H = 4, 512, 384


def load(name):
    path = ASSETS / f"{name}.png"
    if not path.exists():
        path = ASSETS / "photos" / f"{name}.jpg"
    return Image.open(path).convert("RGB").resize((W + 16, H + 16))


def stream(seed):
    """Yields (frame, event_id or None). event_id marks the first frame of new content."""
    rng = np.random.default_rng(seed)
    scenes = ["cats", "living", "red_circle", "bear", "stopsign", "baseball", "number"]
    rng.shuffle(scenes)
    event = 0

    def shot(base, jitter=2, gain=0.0):
        dx, dy = (int(8 + rng.integers(-jitter, jitter + 1)) for _ in range(2))
        x = np.asarray(base.crop((dx, dy, dx + W, dy + H)), dtype=np.float32)
        x = x * (1 + gain + rng.normal(0, 0.01)) + rng.normal(0, 3, x.shape)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))

    for i, name in enumerate(scenes):
        base = load(name)
        event += 1
        for f in range(24):                       # 6 s static shot, with flicker
            yield shot(base, gain=0.04 * np.sin(f)), event if f == 0 else None
        # something small appears (about 1.5-4 % of the picture)
        size = int(rng.integers(55, 90))
        x, y = int(rng.integers(20, W - size)), int(rng.integers(20, H - size))
        mean = np.asarray(base.crop((x, y, x + size, y + size))).mean(axis=(0, 1))
        color = max([(230, 20, 20), (20, 40, 230), (20, 200, 60), (250, 230, 20)],
                    key=lambda c: np.abs(mean - c).sum())
        base = base.copy()
        ImageDraw.Draw(base).ellipse((x, y, x + size, y + size), fill=color)
        event += 1
        for f in range(12):
            yield shot(base), event if f == 0 else None


def run(policy, seeds=range(5)):
    frames = keyframes = events = retained = redundant = 0
    delays = []
    for seed in seeds:
        selector = KeyframeSelector(Config())
        open_events, state = {}, {}
        content = 0
        for i, (frame, event) in enumerate(stream(seed)):
            frames += 1
            if event:
                content = event
                open_events[event] = i
                events += 1
            if policy(selector, state, frame, i):
                keyframes += 1
                start = open_events.pop(content, None)
                if start is None:
                    redundant += 1
                elif (i - start) / FPS <= 1.5:
                    retained += 1
                    delays.append((i - start) / FPS)
    return {"frames": frames, "encoded": keyframes,
            "compute_saved_pct": round(100 * (1 - keyframes / frames), 1),
            "events": events, "retained": retained,
            "retention_pct": round(100 * retained / events, 1),
            "redundant": redundant,
            "mean_delay_s": round(float(np.mean(delays)), 2) if delays else None}


def selector_policy(selector, state, frame, i):
    return selector.offer(frame, now=i / FPS) is not None


def every_frame(selector, state, frame, i):
    return True


def periodic(seconds):
    return lambda selector, state, frame, i: i % int(seconds * FPS) == 0


def naive_diff(selector, state, frame, i):
    gray = np.asarray(frame.convert("L").resize((64, 48)), dtype=np.float32) / 255
    if "last" not in state or np.abs(gray - state["last"]).mean() > 0.06:
        state["last"] = gray
        return True
    return False


def main():
    policies = {"every frame": every_frame, "1 frame / 2 s": periodic(2),
                "1 frame / 5 s": periodic(5), "mean pixel diff only": naive_diff,
                "VoxSight keyframe selector": selector_policy}
    results = {name: run(p) for name, p in policies.items()}
    out = ROOT / "bench" / "results"
    out.mkdir(exist_ok=True)
    (out / "vision.json").write_text(json.dumps(results, indent=2))
    head = ("| policy | frames | encoded | compute saved % | events retained "
            "| retention % | redundant | delay s |")
    rows = [head, "|" + "---|" * 8]
    for name, r in results.items():
        rows.append(f"| {name} | {r['frames']} | {r['encoded']} | {r['compute_saved_pct']} "
                    f"| {r['retained']}/{r['events']} | {r['retention_pct']} "
                    f"| {r['redundant']} | {r['mean_delay_s']} |")
    (out / "vision.md").write_text("# Visual buffering benchmark\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
