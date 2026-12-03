"""The sim's benchmark episodes and their scores. Every episode is fixed by its category and seed, so changes to
models, words and skills are compared on the same scenes.

  generalization  one white box, 4-5.5 cm square, 6-9 cm tall, yawed up to 30°, anywhere in reach; a 7 cm target
  precision       the same scenes from their own seeds, with a 4 cm target to land within 1.5 cm of
  language        a coloured box and two distractors of other colours; the goal names the box to move

  sandwich        two slices of bread and a slice of ham lying flat, apart; the goal is a sandwich: one bread slice
                  at the bottom, the ham on it, the other bread on top (the jaws wear spoons: serve --sim --spoon-m 0.035)

Placed: the named box's centre within the target's tolerance, tilted under 15°, resting on the table, jaws off it.
Lifted: held with its bottom at least 2 cm off the table at some point. Grasped: both jaws on it at some point.

Today's skills carry a held object sideways along the arc of its grasp reach (move_left/move_right, in cm measured
at the grasp point), so the target sits on the box's arc, and `oracle` says which side and how far: the instruction
a person would give who could see the square. Finding the square by sight (a place_at skill) is not done yet."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import Kinematics
from .simscene import PARKED_XY, WHITE, BoxSpec

PARKED_TARGET_XY = PARKED_XY

CATEGORIES = ("generalization", "precision", "language", "sandwich")
BOX_REACH_M = (0.20, 0.27)
BEARING_DEG = 35.0
TARGET_BEARING_DEG = 50.0
CARRY_CM = (8.0, 18.0)
GRASP_PAST_AXIS_M = 0.03
UPRIGHT_WITHIN_DEG = 15.0
RESTING_WITHIN_M = 0.01
LIFTED_AT_LEAST_M = 0.02
DISTRACTOR_APART_M = 0.08
OFF_CARRY_PATH_M = 0.07
COLOURS = {
    "red": (0.85, 0.15, 0.12, 1.0),
    "green": (0.15, 0.65, 0.25, 1.0),
    "yellow": (0.95, 0.85, 0.15, 1.0),
    "orange": (0.95, 0.5, 0.1, 1.0),
    "purple": (0.55, 0.25, 0.7, 1.0),
}
TARGET = {"generalization": (0.07, 0.03), "precision": (0.04, 0.015), "language": (0.07, 0.03), "sandwich": (0.07, 0.03)}
BREAD = (0.82, 0.66, 0.42, 1.0)
HAM = (0.9, 0.5, 0.55, 1.0)
# Sandwich layers: bread 7 cm square and 1.5 cm thick, ham 6 cm and 1.2 cm (thick-cut: the spoons' tilted corners skim 0.3 cm
# up, so a thinner one slips under them), all light; laid out apart within reach.
SLICE_REACH_M = (0.20, 0.27)
SLICE_BEARING_DEG = 40.0
SLICES_APART_M = 0.11
# A layer counts as on the one below when its centre is within this of the lower one's in the table plane and its
# bottom rests on the lower one's top.
STACKED_WITHIN_M = 0.025


@dataclass(frozen=True)
class Episode:
    category: str
    seed: int
    boxes: tuple[BoxSpec, ...]
    names: tuple[str, ...]
    target_xy: tuple[float, float]
    target_size_m: float
    placed_within_m: float
    oracle_side: str
    oracle_cm: float

    @property
    def what(self) -> str:
        return self.names[0]

    def as_json(self) -> dict:
        return {"category": self.category, "seed": self.seed, "what": self.what, "objects": list(self.names),
                "target": {"xy_m": list(self.target_xy), "size_m": self.target_size_m, "placed_within_m": self.placed_within_m},
                "oracle": {"side": self.oracle_side, "cm": self.oracle_cm}}


class Polar:
    """Table points as the arm names them: pan from its forward axis (positive toward its right), reach from the pan axis."""

    def __init__(self, kin: Kinematics):
        self.axis = kin.pan_axis_xy.copy()
        f = kin.forward(0.0)
        self.fwd0 = math.atan2(f[1], f[0])

    def of(self, x: float, y: float) -> tuple[float, float]:
        v = np.array([x, y]) - self.axis
        return math.degrees(self.fwd0 - math.atan2(v[1], v[0])), float(np.hypot(*v))

    def xy(self, pan_deg: float, reach_m: float) -> tuple[float, float]:
        a = self.fwd0 - math.radians(pan_deg)
        return float(self.axis[0] + reach_m * math.cos(a)), float(self.axis[1] + reach_m * math.sin(a))


def episode(category: str, seed: int, polar: Polar) -> Episode:
    if category not in CATEGORIES:
        raise ValueError(f"category is one of {', '.join(CATEGORIES)}")
    rng = np.random.default_rng([CATEGORIES.index(category), int(seed)])
    if category == "sandwich":
        return _sandwich(rng, int(seed), polar)
    size, within = TARGET[category]
    for _ in range(200):
        pan, reach = float(rng.uniform(-BEARING_DEG, BEARING_DEG)), float(rng.uniform(*BOX_REACH_M))
        cm = round(float(rng.uniform(*CARRY_CM)), 1)
        turn = math.degrees(2 * math.asin(cm / 100 / 2 / (reach + GRASP_PAST_AXIS_M)))
        side = "left" if rng.random() < 0.5 else "right"
        if abs(pan + (turn if side == "right" else -turn)) > TARGET_BEARING_DEG:
            side = "right" if side == "left" else "left"
        target_pan = pan + (turn if side == "right" else -turn)
        if abs(target_pan) > TARGET_BEARING_DEG:
            continue
        colours = [str(c) for c in rng.permutation(list(COLOURS))[:3]] if category == "language" else ["white"]
        boxes = [_box(rng, polar.xy(pan, reach), COLOURS.get(colours[0], WHITE))]
        names = [f"{colours[0]} box"]
        if category == "language":
            arc = [polar.xy(pan + (target_pan - pan) * k / 8, reach) for k in range(9)]
            for c in colours[1:]:
                spot = _distractor(rng, polar, [*[(b.x, b.y) for b in boxes], polar.xy(target_pan, reach)], arc)
                if spot is None:
                    break
                boxes.append(_box(rng, spot, COLOURS[c]))
                names.append(f"{c} box")
            if len(boxes) < 3:
                continue
        return Episode(category, int(seed), tuple(boxes), tuple(names), polar.xy(target_pan, reach), size, within, side, cm)
    raise RuntimeError(f"{category} seed {seed}: no layout found")


def _sandwich(rng: np.random.Generator, seed: int, polar: Polar) -> Episode:
    for _ in range(500):
        spots = [polar.xy(float(rng.uniform(-SLICE_BEARING_DEG, SLICE_BEARING_DEG)), float(rng.uniform(*SLICE_REACH_M))) for _ in range(3)]
        if all(math.dist(a, b) >= SLICES_APART_M for i, a in enumerate(spots) for b in spots[i + 1:]):
            break
    else:
        raise RuntimeError(f"sandwich seed {seed}: no layout found")
    yaw = lambda: float(rng.uniform(-30, 30))
    bread = lambda xy: BoxSpec(x=xy[0], y=xy[1], w=0.07, d=0.07, h=0.015, yaw_deg=yaw(), rgba=BREAD, mass_kg=0.015, friction=1.0, food="bread")
    ham = BoxSpec(x=spots[1][0], y=spots[1][1], w=0.06, d=0.06, h=0.012, yaw_deg=yaw(), rgba=HAM, mass_kg=0.012, friction=1.0, food="ham")
    return Episode("sandwich", seed, (bread(spots[0]), ham, bread(spots[2])), ("slice of bread", "slice of ham", "slice of bread"),
                   PARKED_TARGET_XY, 0.07, 0.03, "left", 0.0)


def sandwich_score(objects: list[dict], table_z: float) -> dict:
    """Bread on the table, the ham on it, the other bread on the ham, all flat and let go. `layers` counts how many of
    the two placements hold (a slice on its proper lower layer), whichever bread is at the bottom."""
    bread = [o for o in objects if o["name"] == "slice of bread"]
    ham = next(o for o in objects if o["name"] == "slice of ham")
    flat = all(o["tilt_deg"] <= UPRIGHT_WITHIN_DEG for o in objects)
    released = not any(o["touching_jaws"] for o in objects)

    def on(top: dict, low: dict) -> bool:
        off = math.hypot(top["x"] - low["x"], top["y"] - low["y"])
        return off <= STACKED_WITHIN_M and abs((top["z"] - top["h"] / 2) - (low["z"] + low["h"] / 2)) < RESTING_WITHIN_M

    best = 0
    for low, high in ((bread[0], bread[1]), (bread[1], bread[0])):
        resting = abs(low["z"] - table_z - low["h"] / 2) < RESTING_WITHIN_M
        layers = int(resting and on(ham, low)) + int(resting and on(ham, low) and on(high, ham))
        best = max(best, layers)
    return {"placed": bool(best == 2 and flat and released), "layers": best,
            "lifted": any(o["lifted_m"] >= LIFTED_AT_LEAST_M for o in objects), "grasped": any(o["grasped"] for o in objects),
            "flat": flat, "released": released}


def _box(rng: np.random.Generator, xy: tuple[float, float], rgba) -> BoxSpec:
    side = float(rng.uniform(0.04, 0.055))
    return BoxSpec(x=xy[0], y=xy[1], w=side, d=side, h=float(rng.uniform(0.06, 0.09)), yaw_deg=float(rng.uniform(-30, 30)), rgba=tuple(rgba))


def _distractor(rng: np.random.Generator, polar: Polar, taken: list[tuple[float, float]], arc: list[tuple[float, float]]):
    for _ in range(200):
        xy = polar.xy(float(rng.uniform(-TARGET_BEARING_DEG, TARGET_BEARING_DEG)), float(rng.uniform(0.17, 0.30)))
        if all(math.dist(xy, t) >= DISTRACTOR_APART_M for t in taken) and all(math.dist(xy, a) >= OFF_CARRY_PATH_M for a in arc):
            return xy
    return None


def score(ep: Episode, box: dict, table_z: float) -> dict:
    """The named box's state against the episode's target. `box` is its truth (see sim.SimArm.truth)."""
    off = math.hypot(box["x"] - ep.target_xy[0], box["y"] - ep.target_xy[1])
    resting = abs(box["z"] - table_z - box["h"] / 2) < RESTING_WITHIN_M
    upright = box["tilt_deg"] <= UPRIGHT_WITHIN_DEG
    released = not box["touching_jaws"]
    return {"placed": bool(off <= ep.placed_within_m and upright and resting and released),
            "lifted": box["lifted_m"] >= LIFTED_AT_LEAST_M, "grasped": bool(box["grasped"]),
            "off_target_m": round(off, 4), "tilt_deg": box["tilt_deg"], "resting": resting, "released": released}
