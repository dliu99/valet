from __future__ import annotations

import base64
import hashlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image

STALE_AFTER_MS = 300.0
FROZEN_AFTER_S = 1.0
JPEG_QUALITY = 90
# The wrist's usual roll: there the wrist picture has image up away from the base and image right to the arm's right.
USUAL_ROLL_DEG = -90.0


class NoFrame(Exception):
    pass


@dataclass(frozen=True)
class Capture:
    image: Image.Image
    t_capture: float


class Cameras(Protocol):
    def capture(self, cam: str) -> Capture: ...


class FileCameras:
    def __init__(self, paths: dict[str, Path], wall: Callable[[], float] = time.time):
        self.paths = {cam: Path(p) for cam, p in paths.items()}
        self.wall = wall
        self._unchanged_since: dict[str, tuple[str, float]] = {}

    def capture(self, cam: str) -> Capture:
        path = self.paths.get(cam)
        if path is None:
            raise NoFrame(f"no file configured for camera {cam!r}")
        try:
            mtime = path.stat().st_mtime
            data = path.read_bytes()
        except FileNotFoundError:
            raise NoFrame(f"no frame at {path} (is camfeed running?)") from None
        digest = hashlib.sha256(data).hexdigest()
        now = self.wall()
        seen = self._unchanged_since.get(cam)
        if seen is None or seen[0] != digest:
            self._unchanged_since[cam] = (digest, now)
        elif now - seen[1] > FROZEN_AFTER_S:
            raise NoFrame(f"frozen {now - seen[1]:.1f} s (same bytes)")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except OSError as e:
            raise NoFrame(f"unreadable frame at {path}: {e}") from None
        return Capture(image.convert("RGB"), mtime)


def turned(cam: str, image: Image.Image, max_side: int | None) -> Image.Image:
    """The image as /frames serves it: the wrist camera is mounted upside down, so its frame is turned half around
    (losing nothing), then shrunk to max_side. The jaws are in the same place in it whatever the wrist's roll; the
    desk turns under them. (It used to be turned by the roll as well, to keep the desk upright: that cut the corners
    off, a third of the picture at 45 degrees, the moving jaw with them.)"""
    if cam == "wrist":
        image = image.transpose(Image.Transpose.ROTATE_180)
    if max_side and max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


PLUMB_COLOURS = {"fixed": (0, 230, 255), "moving": (255, 60, 220)}


def draw_plumb(image: Image.Image, lines: list[dict]) -> Image.Image:
    """Draws each jaw tip's plumb line: from the tip to the spot on the desk straight below it, a dot at every
    centimetre of height, the height written beside every second one, and a ring where the tip will meet the thing
    it is coming down on (the desk, unless a height was given)."""
    from PIL import ImageDraw

    image = image.copy()
    d = ImageDraw.Draw(image)
    w, h = image.size
    r = max(2, round(w / 300))
    for line in lines:
        colour = PLUMB_COLOURS.get(line["jaw"], (255, 255, 0))
        pts = [(u * w, v * h) for _, u, v in line["ticks"]]
        if not pts:
            continue
        d.line([(line["tip"][0] * w, line["tip"][1] * h), *reversed(pts)], fill=colour, width=max(1, r - 1))
        for (cm, _, _), (x, y) in zip(line["ticks"], pts):
            d.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=(0, 0, 0))
            if cm and cm % 2 == 0:
                d.text((x + 2 * r, y - 3 * r), str(cm), fill=colour, stroke_width=1, stroke_fill=(0, 0, 0))
        x, y = (line["ring"][0] * w, line["ring"][1] * h) if line.get("ring") else pts[0]
        d.ellipse([x - 3 * r, y - 3 * r, x + 3 * r, y + 3 * r], outline=colour, width=max(1, r - 1))
    return image


def draw_grid(image: Image.Image, step: int = 64) -> Image.Image:
    """Thin labelled lines every `step` pixels, so a point can be read off the picture by its coordinates."""
    from PIL import ImageDraw

    image = image.copy()
    d = ImageDraw.Draw(image, "RGBA")
    w, h = image.size
    for x in range(step, w, step):
        d.line([(x, 0), (x, h)], fill=(255, 230, 0, 90), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 230, 0, 230), stroke_width=1, stroke_fill=(0, 0, 0, 200))
    for y in range(step, h, step):
        d.line([(0, y), (w, y)], fill=(255, 230, 0, 90), width=1)
        d.text((2, y + 2), str(y), fill=(255, 230, 0, 230), stroke_width=1, stroke_fill=(0, 0, 0, 200))
    return image


def encode(cam: str, capture: Capture, now: float, max_side: int | None, plumb: list[dict] | None = None, grid: bool = False) -> dict:
    image = turned(cam, capture.image, max_side)
    if plumb and cam == "wrist":
        image = draw_plumb(image, plumb)
    if grid and cam == "wrist":
        image = draw_grid(image)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=JPEG_QUALITY)
    data = buf.getvalue()
    return {
        "cam": cam,
        "t_capture": capture.t_capture,
        "age_ms": round((now - capture.t_capture) * 1000.0, 1),
        "sha256": hashlib.sha256(data).hexdigest(),
        "width": image.width,
        "height": image.height,
        "mime": "image/jpeg",
        "data_b64": base64.b64encode(data).decode("ascii"),
    }


def fresh_capture(cameras: Cameras, cam: str, wall: Callable[[], float] = time.time) -> tuple[Capture, float]:
    capture = cameras.capture(cam)
    now = wall()
    age_ms = (now - capture.t_capture) * 1000.0
    if age_ms > STALE_AFTER_MS:
        raise NoFrame(f"stale {age_ms:.0f} ms")
    return capture, now


def fresh_frames(cameras: Cameras, cams: list[str], max_side: int | None, wall: Callable[[], float] = time.time, plumb: list[dict] | None = None, grid: bool = False) -> dict:
    frames, missing = {}, {}
    for cam in cams:
        try:
            capture, now = fresh_capture(cameras, cam, wall)
        except NoFrame as e:
            missing[cam] = str(e)
            continue
        frames[cam] = encode(cam, capture, now, max_side, plumb, grid)
    return {"frames": frames, "missing": missing}
