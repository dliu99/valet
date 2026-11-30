"""The suite: tasks shaped like RoboDojo's capability groups, for one SO-101 with a wrist camera, graded from sim truth.

A task turns a seed into a scene and one goal sentence, and grades the end state with `success(truth)` ->
{success, progress, reason}. Every task has held-out seeds 0-19 (score and promote on them, never tune) and dev
seeds 100-119. `arm_errors(seed)` gives the same realistic arm errors for a seed whatever the task, so a run with
errors on is the same scenes on a worse arm.

Object sizes, masses and frictions are real objects' (sim/README.md lists them); none is tuned to make a task pass."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .scene import BoxSpec, SceneSpec, Thing
from .sim import Errors
from .task import BEARING_DEG, BOX_REACH_M, LIFTED_AT_LEAST_M, MIN_SEPARATION_M, PAN_AXIS_X, PLACED_WITHIN_M, TARGET_REACH_M, UPRIGHT_WITHIN_DEG
from .task import episode as box_episode
from .task import score as box_score

HELDOUT_SEEDS = tuple(range(20))
DEV_SEEDS = tuple(range(100, 120))
RESTING_WITHIN_M = 0.01
TARGET_RADIUS_M = 0.05  # the 7 cm square's half diagonal: nothing starts on it
GAP_M = 0.03
WOOD_KG_PER_M3 = 650.0

# What the arm gets wrong on the real SO-101 (dliu99/valet#11's errors.py, kind "all", without the tag)
OFFSET_DEG = (2.0, 6.0)
COMPLIANCE_DEG_PER_NM = 4.0
MOUNT_SHIFT_SD_M = 0.004
MOUNT_TILT_SD_DEG = 2.0


@dataclass(frozen=True)
class Goal:
    text: str
    what: str
    where: str


@dataclass(frozen=True)
class Setup:
    task: str
    seed: int
    scene: SceneSpec
    goal: Goal
    # the box task only: the benchmark box and square, which armd resets in place (bit for bit as before the suite)
    box: BoxSpec | None = None
    target_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class Task:
    name: str
    group: str
    about: str
    setup: Callable[[int], Setup]
    success: Callable[[dict], dict]
    # the grader lets the scene run this long after the episode before scoring (a tower must still stand)
    settle_s: float = 0.0
    needs: tuple[str, ...] = field(default_factory=tuple)


def arm_errors(seed: int) -> Errors:
    """The arm's errors for a seed: joint zeros 2-6 deg off either way, ~1.5 cm of sag at reach, the wrist camera's
    mount a few mm and a couple of degrees off. Drawn as dliu99/valet#11 draws them, so its numbers compare."""
    rng = np.random.default_rng(10_000 + seed)
    offsets = rng.choice([-1, 1], 5) * rng.uniform(*OFFSET_DEG, 5)
    shift = rng.normal(0, MOUNT_SHIFT_SD_M, 3)
    tilt = rng.normal(0, MOUNT_TILT_SD_DEG, 3)
    return Errors(joint_offsets_deg=tuple(float(v) for v in offsets) + (0.0,), compliance_deg_per_nm=COMPLIANCE_DEG_PER_NM,
                  mount_shift_m=tuple(float(v) for v in shift), mount_tilt_deg=tuple(float(v) for v in tilt))


# --- objects, from real ones -------------------------------------------------------------------------------------

def white_box(id: str, xy, rng) -> Thing:
    """The benchmark's box: a 4-5.5 cm square carton 6-9 cm tall, 30 g."""
    return Thing(id, "box", *xy, yaw_deg=float(rng.uniform(-30, 30)), w=(s := float(rng.uniform(0.04, 0.055))), d=s,
                 h=float(rng.uniform(0.06, 0.09)), mass_kg=0.03, friction=0.8, names=("box",))


def bottle(id: str, xy, rng) -> Thing:
    """An empty 330 ml PET bottle with its cap: 5.0-5.6 cm across, 15-18 cm tall, 25 g."""
    return Thing(id, "cylinder", *xy, w=float(rng.uniform(0.050, 0.056)), h=float(rng.uniform(0.15, 0.18)), mass_kg=0.025,
                 friction=0.4, rgba=(0.3, 0.62, 0.38, 1.0), names=("bottle",))


def jar(id: str, xy, rng, clear: bool = False) -> Thing:
    """An empty lidded plastic jar: 5.5-6.5 cm across, 6-8 cm tall, 50 g; the clear one is see-through PET."""
    rgba = (0.86, 0.9, 0.95, 0.3) if clear else (0.62, 0.38, 0.16, 1.0)
    return Thing(id, "cylinder", *xy, w=float(rng.uniform(0.055, 0.065)), h=float(rng.uniform(0.06, 0.08)), mass_kg=0.05,
                 friction=0.4, rgba=rgba, names=("jar",))


def block(id: str, xy, side: float, rgba, rng) -> Thing:
    """A painted wooden block (650 kg/m3)."""
    return Thing(id, "box", *xy, yaw_deg=float(rng.uniform(-30, 30)), w=side, d=side, h=side, mass_kg=WOOD_KG_PER_M3 * side ** 3,
                 friction=0.4, rgba=rgba, names=("block", "cube"))


def open_jar(id: str, xy, inner_m: float) -> Thing:
    """An open glass jar with 3 mm walls, 7 cm tall, 120 g."""
    return Thing(id, "cup", *xy, w=inner_m + 0.006, h=0.07, wall=0.003, mass_kg=0.12, friction=0.4,
                 rgba=(0.72, 0.84, 0.9, 0.55), names=("jar",))


MAKERS = {"box": white_box, "bottle": bottle, "jar": jar, "clear_jar": lambda id, xy, rng: jar(id, xy, rng, clear=True)}
WHAT = {"box": "white box", "bottle": "bottle", "jar": "jar", "clear_jar": "clear jar"}
CATEGORY = {"box": "box", "bottle": "bottle", "jar": "jar", "clear_jar": "jar"}
BLOCK_RGBA = ((0.8, 0.2, 0.15, 1.0), (0.2, 0.6, 0.25, 1.0), (0.95, 0.8, 0.2, 1.0))


# --- placement -----------------------------------------------------------------------------------------------------

def _rng(task: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(task.encode())])


def _spot(rng, reach, radius: float, taken: list[tuple[float, float, float]], bearing: float = BEARING_DEG, gap: float = GAP_M,
          far: float = 0.0) -> tuple[float, float]:
    """A table point in the arm's reach whose footprint (`radius`) clears every taken one by `gap`, and the first
    taken one by at least `far` centre to centre."""
    for _ in range(500):
        r = rng.uniform(*reach)
        a = np.radians(rng.uniform(-bearing, bearing))
        x, y = PAN_AXIS_X + r * float(np.cos(a)), r * float(np.sin(a))
        if all(np.hypot(x - tx, y - ty) >= radius + tr + gap for tx, ty, tr in taken) and \
                (not taken or np.hypot(x - taken[0][0], y - taken[0][1]) >= far):
            return x, y
    raise RuntimeError("no free spot on the table")


def _footprint(t: Thing) -> float:
    return float(np.hypot(t.w, t.d) / 2) if t.kind == "box" else t.w / 2


def _off(o: dict, xy) -> float:
    return float(np.hypot(o["x"] - xy[0], o["y"] - xy[1]))


def _resting(o: dict) -> bool:
    return abs(o["z"] - o["h"] / 2) < RESTING_WITHIN_M


# --- the tasks -----------------------------------------------------------------------------------------------------

def _box_setup(seed: int) -> Setup:
    ep = box_episode(seed)
    return Setup("box", seed, SceneSpec(box=ep.box, target_xy=ep.target_xy),
                 Goal("Pick up the white box and put it down on the blue square.", "white box", "blue square"), ep.box, ep.target_xy)


def _box_success(truth: dict) -> dict:
    s = box_score(truth)
    progress = 1.0 if s["placed"] else 0.75 if s["off_target_m"] <= PLACED_WITHIN_M else 0.5 if s["lifted"] else 0.0
    why = "placed" if s["placed"] else f"{s['off_target_m'] * 100:.1f} cm off, tilt {s['tilt_deg']} deg, resting {s['resting']}, released {s['released']}"
    return {**s, "success": s["placed"], "progress": progress, "reason": why}


def _place_on_target(kind: str) -> tuple[Callable[[int], Setup], Callable[[dict], dict]]:
    name = f"place_on_target/{kind}"

    def setup(seed: int) -> Setup:
        rng = _rng(name, seed)
        goal = MAKERS[kind](kind, (0.0, 0.0), rng)
        goal = replace(goal, **dict(zip(("x", "y"), _spot(rng, BOX_REACH_M, _footprint(goal), []))))
        taken = [(goal.x, goal.y, _footprint(goal))]
        target = _spot(rng, TARGET_REACH_M, TARGET_RADIUS_M, taken, gap=0.0, far=MIN_SEPARATION_M)
        taken.append((*target, TARGET_RADIUS_M))
        others = [k for k in ("box", "bottle", "jar") if k != CATEGORY[kind]]
        things = [goal]
        for k in [str(k) for k in rng.permutation(others)][: int(rng.integers(1, 3))]:
            t = MAKERS[k](k, (0.0, 0.0), rng)
            xy = _spot(rng, (0.16, 0.30), _footprint(t), taken, bearing=50.0)
            things.append(replace(t, x=xy[0], y=xy[1]))
            taken.append((*xy, _footprint(t)))
        what = WHAT[kind]
        return Setup(name, seed, SceneSpec(box=None, target_xy=target, things=tuple(things), goal=kind),
                     Goal(f"Pick up the {what} and put it down on the blue square.", what, "blue square"))

    def success(truth: dict) -> dict:
        objects, goal = truth["objects"], truth["objects"][truth["goal"]]
        off = _off(goal, truth["target"])
        ok = off <= PLACED_WITHIN_M and goal["tilt_deg"] <= UPRIGHT_WITHIN_DEG and _resting(goal) and not goal["touching_jaws"]
        lifted = goal["lifted_m"] >= LIFTED_AT_LEAST_M
        knocked = sorted(n for n, o in objects.items() if n != truth["goal"] and o["tilt_deg"] > UPRIGHT_WITHIN_DEG)
        progress = 1.0 if ok else 0.75 if off <= PLACED_WITHIN_M else 0.5 if lifted else 0.0
        why = "placed" if ok else f"{off * 100:.1f} cm off, tilt {goal['tilt_deg']} deg, resting {_resting(goal)}, released {not goal['touching_jaws']}"
        return {"success": ok, "progress": progress, "reason": why + (f"; knocked over {', '.join(knocked)}" if knocked else ""),
                "placed": ok, "lifted": lifted, "off_target_m": round(off, 4), "tilt_deg": goal["tilt_deg"],
                "resting": _resting(goal), "released": not goal["touching_jaws"], "knocked": knocked}

    return setup, success


def _stack_setup(seed: int) -> Setup:
    rng = _rng("stack_tower", seed)
    n = 2 + int(rng.integers(0, 2))
    side = float(rng.uniform(0.04, 0.05))
    things, taken = [], []
    for i in range(n):
        t = block(f"block{i + 1}", (0.0, 0.0), side, BLOCK_RGBA[i], rng)
        xy = _spot(rng, (0.19, 0.27), _footprint(t), taken, gap=0.04)
        things.append(replace(t, x=xy[0], y=xy[1]))
        taken.append((*xy, _footprint(t)))
    return Setup("stack_tower", seed, SceneSpec(box=None, target_xy=None, things=tuple(things), goal="block1"),
                 Goal(f"Stack the {n} blocks into one tower.", "block", "block"))


STACKED_WITHIN_M = 0.015


def _stack_success(truth: dict) -> dict:
    """The longest tower standing on the table: each block on the one under it (centres within 1.5 cm, its bottom
    on the other's top), upright, nothing in the jaws. Scored after the grader lets it stand for `settle_s`."""
    blocks = sorted((o for o in truth["objects"].values()), key=lambda o: o["z"])
    best = 0
    for base in blocks:
        if not _resting(base):
            continue
        tower, below = [base], base
        for o in blocks:
            if o is below or o in tower:
                continue
            if _off(o, (below["x"], below["y"])) <= STACKED_WITHIN_M and abs((o["z"] - o["h"] / 2) - (below["z"] + below["h"] / 2)) < RESTING_WITHIN_M:
                tower.append(o)
                below = o
        if all(o["tilt_deg"] <= UPRIGHT_WITHIN_DEG and not o["touching_jaws"] for o in tower):
            best = max(best, len(tower))
    n = len(blocks)
    lifted = any(o["lifted_m"] >= LIFTED_AT_LEAST_M for o in blocks)
    ok = best == n
    return {"success": ok, "progress": (best - 1) / (n - 1) if best > 1 else 0.5 * lifted / (n - 1),
            "reason": f"a tower of {best} of {n} blocks", "lifted": lifted, "tower": best, "blocks": n}


JAR_MARGIN_M = 0.015
CUBE_M = 0.025


def _jar_setup(seed: int) -> Setup:
    rng = _rng("drop_in_jar", seed)
    cube = block("cube", (0.0, 0.0), CUBE_M, (0.78, 0.55, 0.3, 1.0), rng)
    cube = replace(cube, names=("cube",), **dict(zip(("x", "y"), _spot(rng, (0.19, 0.26), _footprint(cube), []))))
    pot = open_jar("jar", (0.0, 0.0), CUBE_M + 2 * JAR_MARGIN_M)
    xy = _spot(rng, (0.19, 0.26), pot.w / 2, [(cube.x, cube.y, _footprint(cube))], far=MIN_SEPARATION_M)
    pot = replace(pot, x=xy[0], y=xy[1])
    return Setup("drop_in_jar", seed, SceneSpec(box=None, target_xy=None, things=(cube, pot), goal="cube"),
                 Goal("Put the wooden cube into the jar.", "wooden cube", "jar"))


def _jar_success(truth: dict) -> dict:
    """In: the cube's middle within the jar's inner radius and below its rim, the jar upright, the jaws off the cube."""
    cube, pot = truth["objects"]["cube"], truth["objects"]["jar"]
    inner = pot["w"] / 2 - 0.003
    off = _off(cube, (pot["x"], pot["y"]))
    rim = pot["z"] + pot["h"] / 2
    inside = off <= inner and cube["z"] < rim
    ok = inside and pot["tilt_deg"] <= UPRIGHT_WITHIN_DEG and not cube["touching_jaws"]
    lifted = cube["lifted_m"] >= LIFTED_AT_LEAST_M
    return {"success": ok, "progress": 1.0 if ok else 0.75 if off <= inner else 0.5 if lifted else 0.0, "lifted": lifted,
            "reason": "in the jar" if ok else f"{off * 100:.1f} cm from the jar's axis (inner radius {inner * 100:.2f}), "
                      f"{'below' if cube['z'] < rim else 'above'} the rim, jar tilt {pot['tilt_deg']} deg",
            "off_axis_m": round(off, 4)}


def _tasks() -> dict[str, Task]:
    out = {"box": Task("box", "Generalization", "the original benchmark: the white box onto the blue square, no "
                       "distractors (place_on_target's box slice, bit for bit as before the suite)", _box_setup, _box_success,
                       needs=())}
    for kind in ("box", "bottle", "jar", "clear_jar"):
        setup, success = _place_on_target(kind)
        out[f"place_on_target/{kind}"] = Task(
            f"place_on_target/{kind}", "Generalization",
            f"the {WHAT[kind]} onto the blue square among 1-2 objects of other kinds", setup, success,
            needs=("carry to a perceived destination (pan and reach)", "object size from perception, not GRASP.radius_cm",
                   "grip height from the object's height (tall bottles)") + (("perception of a see-through object",) if kind == "clear_jar" else ()))
    out["stack_tower"] = Task("stack_tower", "Precision", "2-3 wooden blocks into one tower, standing 2 s after release",
                              _stack_setup, _stack_success, settle_s=2.0,
                              needs=("place_on: a destination height from the block below", "wrist roll from the block's yaw",
                                     "a goal queue over several objects"))
    out["drop_in_jar"] = Task("drop_in_jar", "Precision", "a 2.5 cm wooden cube into an open jar with 1.5 cm to spare",
                              _jar_setup, _jar_success, settle_s=1.0,
                              needs=("carry with a release height above a rim", "grasp geometry for a small object"))
    return out


TASKS = _tasks()


def setup(task: str, seed: int) -> Setup:
    if task not in TASKS:
        raise KeyError(f"no task {task!r}; tasks: {', '.join(TASKS)}")
    return TASKS[task].setup(seed)


def success(task: str, truth: dict) -> dict:
    return TASKS[task].success(truth)
