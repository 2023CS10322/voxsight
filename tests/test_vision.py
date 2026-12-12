import numpy as np
from PIL import Image, ImageDraw

from voxsight.config import Config
from voxsight.vision import KeyframeSelector


def frame(noise_seed=0, gain=1.0, shift=0, dot=False):
    im = Image.new("RGB", (512, 384), (120, 120, 120))
    d = ImageDraw.Draw(im)
    d.rectangle((100 + shift, 100, 300 + shift, 260), fill=(200, 180, 90))
    if dot:
        d.ellipse((380, 280, 450, 350), fill=(220, 20, 20))
    x = np.asarray(im, dtype=np.float32) * gain
    x += np.random.default_rng(noise_seed).normal(0, 3, x.shape)
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def feed(selector, frames):
    return [selector.offer(f, now=i * 0.25) is not None for i, f in enumerate(frames)]


def test_static_scene_with_noise_flicker_and_jitter_yields_one_keyframe():
    frames = [frame(i, gain=1 + 0.05 * (-1) ** i, shift=i % 3) for i in range(20)]
    assert sum(feed(KeyframeSelector(Config()), frames)) == 1


def test_small_new_object_is_captured_quickly():
    selector = KeyframeSelector(Config())
    picked = feed(selector, [frame(0), frame(1), frame(2, dot=True), frame(3, dot=True)])
    assert picked == [True, False, False, True]      # waits for the picture to settle
    assert selector.stats.skipped_ratio == 0.5


def test_constant_motion_still_updates():
    frames = [frame(i, shift=i * 15) for i in range(12)]
    assert sum(feed(KeyframeSelector(Config()), frames)) >= 2


def test_keyframe_ids_are_unique_across_sessions():
    a, b = KeyframeSelector(Config()), KeyframeSelector(Config())
    assert a.offer(frame(), 0).id != b.offer(frame(), 0).id
