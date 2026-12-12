"""Create benchmark images (synthetic, exact ground truth), speech clips and cases.

The WAV files are committed so the benchmark also runs where `say` is missing.
"""
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

A = Path(__file__).resolve().parent / "assets"
PHOTOS = {  # COCO val2017, downloaded on demand and not redistributed
    "cats": "000000039769", "stopsign": "000000000724", "bear": "000000000285",
    "living": "000000000139", "baseball": "000000000872",
}


def font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def scene(name, draw):
    im = Image.new("RGB", (640, 480), (235, 235, 230))
    draw(ImageDraw.Draw(im))
    im.save(A / f"{name}.png")


SCENES = {
    "red_circle": lambda d: d.ellipse((200, 120, 440, 360), fill=(220, 30, 30)),
    "blue_square": lambda d: d.rectangle((200, 120, 440, 360), fill=(30, 60, 210)),
    "green_three": lambda d: [d.ellipse((60 + i * 190, 180, 200 + i * 190, 320),
                                        fill=(30, 150, 60)) for i in range(3)],
    "stop_word": lambda d: d.text((150, 170), "HELLO", fill=(10, 10, 10), font=font(110)),
    "yellow_triangle": lambda d: d.polygon([(320, 80), (160, 380), (480, 380)],
                                           fill=(240, 200, 0)),
    "number": lambda d: d.text((230, 150), "42", fill=(10, 10, 10), font=font(170)),
}

# (id, image, question, accepted answers)
CASES = [
    ("circle_color", "red_circle", "What color is the circle?", ["red"]),
    ("shape_square", "blue_square", "What shape do you see?", ["square"]),
    ("square_color", "blue_square", "What color is this shape?", ["blue"]),
    ("count", "green_three", "How many circles are there?", ["three", "3"]),
    ("word", "stop_word", "What word is written here?", ["hello"]),
    ("triangle", "yellow_triangle", "What shape is this?", ["triangle"]),
    ("tri_color", "yellow_triangle", "What color is the triangle?", ["yellow", "gold", "orange"]),
    ("number", "number", "What number is shown?", ["42", "forty two", "forty-two"]),
    ("cats", "cats", "What animals are in this picture?", ["cat"]),
    ("sign", "stopsign", "What does the sign say?", ["stop"]),
    ("bear", "bear", "What animal is this?", ["bear"]),
    ("living", "living", "What room is this?", ["living", "dining"]),
    ("sport", "baseball", "What sport is being played?", ["baseball"]),
]

EXTRA_SPEECH = {
    "describe": "Please describe everything you can see in this picture, in detail.",
    "interrupt": "Stop, wait a second.",
    "followup": "And what color are they?",
}


def say(name, text):
    out = A / f"{name}.wav"
    if out.exists():
        return
    if not shutil.which("say"):
        raise SystemExit(f"{out} missing and the macOS 'say' command is not available")
    subprocess.run(["say", "-o", str(out), "--data-format=LEI16@16000", text], check=True)


def main():
    (A / "photos").mkdir(parents=True, exist_ok=True)
    for name, draw in SCENES.items():
        scene(name, draw)
    for name, coco in PHOTOS.items():
        target = A / "photos" / f"{name}.jpg"
        if not target.exists():
            urllib.request.urlretrieve(
                f"http://images.cocodataset.org/val2017/{coco}.jpg", target)
    for case_id, _, question, _ in CASES:
        say(case_id, question)
    for name, text in EXTRA_SPEECH.items():
        say(name, text)
    (A / "cases.json").write_text(json.dumps(
        [dict(id=i, image=m, question=q, accept=a) for i, m, q, a in CASES], indent=2))
    print(f"assets ready in {A}")


if __name__ == "__main__":
    main()
