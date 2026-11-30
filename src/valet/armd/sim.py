"""armd's MuJoCo backend: valet_sim's arm, box, target square and cameras behind the Servos, Cameras and Clock armd
drives, so `valet-armd serve --sim` runs the benchmark scene with the physics valet_sim's own tools use.

Time is the simulation's own unless `realtime`: armd's follower sleeps by stepping the physics, so a motion takes
simulated seconds at the CPU's pace, and an episode plays out the same way however long a model takes to answer.
`SimBench` is the grading side (episode reset, true state, score); no decider or skill may read it. Its `segment` is
the exception that is not truth: a perfect segmenter standing in for SAM 3 behind /segment, masks of what the camera
sees and nothing more."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Callable

import numpy as np
from PIL import Image
from valet_sim.sim import CAMERAS, MOTORS as SIM_MOTORS, Errors, Sim, SimSpec, mask_box, with_box
from valet_sim.task import episode
from valet_sim.tasks import TASKS, arm_errors, setup

from .frames import Capture, NoFrame, turned
from .kinematics import ARM, MOTORS, ROLL, Kinematics
from .segment import Instance

SUPPLY_V = 12.0
# What a prompt names, by its words, for the stand-in segmenter: SAM 3 is open-vocabulary, the sim has a few kinds of
# thing. The box task's box answers to all three words, as it always has.
NAMED = (("target", ("square", "target", "blue")), ("box", ("box", "cube", "block")))
TARGET_WORDS = NAMED[0][1]

assert SIM_MOTORS == MOTORS, "valet_sim and armd name the motors differently"


class SimClock:
    """armd's clock in the sim: sleeping steps the physics, keeping its own time so ticks do not drift by the
    physics timestep."""

    def __init__(self, sim: Sim):
        self.sim = sim
        self.t = sim.now()

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            self.t += seconds
            self.sim.advance_to(self.t)

    def restart(self) -> None:
        self.t = self.sim.now()


class SimServos:
    def __init__(self, sim: Sim):
        self.sim = sim
        self.limit = {m: float(min(-lo, hi)) for m, (lo, hi) in zip(MOTORS, sim.range) if m in ARM}

    def q(self) -> np.ndarray:
        j = self.sim.joints()
        return np.array([j[m] for m in MOTORS])

    def amps(self) -> np.ndarray:
        a = self.sim.amps()
        return np.array([a[m] for m in MOTORS])

    def voltage(self) -> np.ndarray:
        return np.full(len(MOTORS), SUPPLY_V)

    def write_goals(self, goals: dict[str, float]) -> None:
        self.sim.set_goals(goals)

    def hold(self) -> None:
        self.sim.torque(True)

    def relax(self) -> None:
        self.sim.torque(False)

    def torque_enabled(self) -> bool:
        return self.sim.torque_on()


class SimCameras:
    """Frames are rendered when asked for, so they are never stale. The wrist frame leaves upside down, as the real
    camera is mounted, and goes through armd's upright turn like a real one."""

    def __init__(self, sim: Sim):
        self.sim = sim

    def capture(self, cam: str) -> Capture:
        if cam not in CAMERAS:
            raise NoFrame(f"the sim has no camera {cam!r}")
        image = self.sim.frame(cam)
        if cam == "wrist":
            image = image.transpose(Image.Transpose.ROTATE_180)
        return Capture(image, time.time())


def _spot(kin: Kinematics, xy: np.ndarray) -> dict:
    """A table point in the arm's terms: bearing from the arm's forward axis (positive to its right) and distance from
    the pan axis, as /locate gives them."""
    rel = np.asarray(xy, float)[:2] - kin.pan_axis_xy
    return {"pan_deg": round(math.degrees(math.atan2(float(rel @ kin.forward(90.0)), float(rel @ kin.forward(0.0)))), 2),
            "reach_cm": round(float(np.linalg.norm(rel)) * 100, 2)}


class SimBench:
    """The benchmark's grading side: reset to an episode, the true state, the score."""

    def __init__(self, sim: Sim, kin: Kinematics, clock: SimClock | None, seed: int):
        self.sim = sim
        self.kin = kin
        self.clock = clock
        self.seed = seed
        self.task = "box"
        self.errors = False
        # the box task's model: its box is resized in place each episode, as before the suite, so it replays bit for bit
        self.box_spec = sim.spec

    def reset(self, seed: int, task: str = "box", errors: bool = False) -> dict:
        """Episode `seed` of `task`, on an arm with its errors on or off. The box task resets the box in place in the
        model it started with; every other task (and any change of errors) compiles its own scene."""
        s = setup(task, seed)
        e = arm_errors(seed) if errors else Errors()
        if s.box is not None:
            spec = replace(self.box_spec, errors=e)
            if self.sim.spec != spec:
                self.sim.load(spec)
            self.sim.reset(s.box, s.target_xy, seed=seed)
        else:
            self.sim.load(SimSpec(scene=s.scene, errors=e, seed=seed))
        if self.clock:
            self.clock.restart()
        self.seed, self.task, self.errors = seed, task, errors
        return {"seed": seed, "task": task, "errors": errors, "group": TASKS[task].group, "goal": s.goal.__dict__,
                "settle_s": TASKS[task].settle_s, "t_s": self.sim.now(), "realtime": self.clock is None}

    def settle(self, seconds: float) -> dict:
        if self.clock:
            self.clock.sleep(seconds)
        else:
            time.sleep(seconds)
        return {"t_s": round(self.sim.now(), 3)}

    def score(self) -> dict:
        return {"seed": self.seed, "task": self.task, "errors": self.errors, "t_s": round(self.sim.now(), 3),
                **TASKS[self.task].success(self.sim.truth())}

    def truth(self, image: bool = False, close_lift: bool = False) -> dict:
        """Everything a grader or a privileged oracle may want, in the arm's terms (cm, degrees) as well as the
        world's. `box` is the goal object (the benchmark box in the box task) and `objects` every object by id.
        `box_from_tip` is the box's middle relative to armd's grasp point (the fixed jaw's tip): `right_cm`
        across the arm's radial line through the box, toward the arm's right, `out_cm` along it, away from the base.
        `close_lift` (opt-in) plays closing the jaws and lifting 3 cm on a copy of the physics: which object stays
        held. The episode itself is untouched."""
        t = self.sim.truth()
        q = np.array([self.sim.joints()[m] for m in MOTORS])
        pose = self.kin.pose(q)
        b = t["box"]
        box_xy = np.array([b["x"], b["y"]])
        out = self.kin.forward(0.0) if np.linalg.norm(box_xy - self.kin.pan_axis_xy) < 1e-6 else (box_xy - self.kin.pan_axis_xy) / np.linalg.norm(box_xy - self.kin.pan_axis_xy)
        right = np.array([out[1], -out[0]])
        to_box = box_xy - pose.xyz[:2]
        radial_deg = math.degrees(math.atan2(out[1], out[0]))
        to_jaws = (b["yaw_deg"] - radial_deg + 45.0) % 90.0 - 45.0
        across = b["w"] * (abs(math.cos(math.radians(to_jaws))) + abs(math.sin(math.radians(to_jaws))))
        truth = {
            "seed": self.seed,
            "t_s": round(self.sim.now(), 3),
            "tip": {"pan_deg": round(pose.pan_deg, 2), "reach_cm": round(pose.reach_m * 100, 2), "height_cm": round(float(pose.xyz[2]) * 100, 2),
                    "pitch_deg": round(pose.pitch_deg, 1), "gripper_pct": round(float(q[-1]), 1)},
            "box": {**_spot(self.kin, box_xy), "x_cm": round(b["x"] * 100, 2), "y_cm": round(b["y"] * 100, 2), "z_cm": round(b["z"] * 100, 2),
                    "w_cm": round(b["w"] * 100, 2), "h_cm": round(b["h"] * 100, 2), "bottom_cm": round((b["z"] - b["h"] / 2) * 100, 2),
                    "yaw_deg": b["yaw_deg"], "to_jaws_deg": round(to_jaws, 1), "across_cm": round(across * 100, 2), "tilt_deg": b["tilt_deg"]},
            "box_from_tip": {"right_cm": round(float(to_box @ right) * 100, 2), "out_cm": round(float(to_box @ out) * 100, 2),
                             "up_cm": round((b["z"] - float(pose.xyz[2])) * 100, 2)},
            "held": t["held"],
            "touching_jaws": t["touching_jaws"],
            "lifted_cm": round(t["lifted_m"] * 100, 2),
            "score": TASKS[self.task].success(t),
            "task": self.task,
            "errors": self.errors,
            "goal": t["goal"],
            "objects": {name: {**_spot(self.kin, np.array([o["x"], o["y"]])), **o} for name, o in t["objects"].items()},
        }
        if "true_arm" in t:
            truth["true_arm"] = t["true_arm"]
        if close_lift:
            truth["close_lift"] = self.sim.close_lift()
        if t["target"] is not None:
            target = np.array(t["target"])
            to_target = target - box_xy
            truth["target"] = {**_spot(self.kin, target), "x_cm": round(target[0] * 100, 2), "y_cm": round(target[1] * 100, 2),
                               "size_cm": round(t["target_size_m"] * 100, 2)}
            truth["target_from_box"] = {"right_cm": round(float(to_target @ right) * 100, 2), "out_cm": round(float(to_target @ out) * 100, 2),
                                        "dist_cm": round(float(np.linalg.norm(to_target)) * 100, 2)}
        if image:
            roll = float(q[ROLL])
            masks = self.masks("wrist", lambda im: turned("wrist", im, None, roll))
            truth["image"] = {"box": mask_box(masks[t["goal"]]), "target": mask_box(masks["target"]),
                              **{name: mask_box(masks[name]) for name in t["objects"]}}
        return truth

    def masks(self, cam: str, upright: Callable[[Image.Image], Image.Image]) -> dict[str, np.ndarray]:
        """The sim's masks in the frame /frames serves: turned as the camera's capture is, then by `upright`."""
        out = {}
        for name, mask in self.sim.masks(cam).items():
            image = Image.fromarray(mask.astype(np.uint8) * 255)
            if cam == "wrist":
                image = image.transpose(Image.Transpose.ROTATE_180)
            out[name] = np.asarray(upright(image)) > 127
        return out

    def categories(self) -> list[tuple[str, tuple[str, ...], list[str]]]:
        """The scene's kinds of thing: (category, the nouns it answers to, its objects). A prompt gets every visible
        object of the first category whose noun it contains, the largest first, as SAM 3 gives every instance of a
        noun. Only category nouns count: colours, sizes and other attributes never pick one object out, so a
        referring expression ("the clear jar", "the tallest bottle") is not grounded here. That needs a real grounding
        model (SAM 3's own phrase grounding, Gemini Robotics-ER points or Jev boxes) choosing among the instances."""
        if self.sim.spec.scene.box is not None:
            return [("target", TARGET_WORDS, ["target"]), ("box", NAMED[1][1], ["box"])]
        out: dict[str, tuple[tuple[str, ...], list[str]]] = {}
        for t in self.sim.spec.scene.things:
            out.setdefault(t.names[0], (t.names, []))[1].append(t.id)
        return [("target", TARGET_WORDS, ["target"]), *((c, words, ids) for c, (words, ids) in out.items())]

    def segment(self, cam: str, prompts: list[str], upright: Callable[[Image.Image], Image.Image]) -> dict[str, list[Instance]]:
        """/segment's answer in the sim: each prompt's objects, by their category noun, with the masks the camera sees."""
        masks = self.masks(cam, upright)
        found: dict[str, list[Instance]] = {}
        self._hidden: dict[str, np.ndarray] = {}
        objects = [n for n in masks if n not in ("robot", "target")]
        for prompt in prompts:
            words = prompt.lower()
            ids = next((ids for _, keys, ids in self.categories() if any(k in words for k in keys)), [])
            seen = sorted((n for n in ids if n in masks and masks[n].any()), key=lambda n: -int(masks[n].sum()))
            found[prompt] = [Instance(masks[n], 1.0) for n in seen]
            # the arm can stand in front of anything; any object in front of the flat square or another object
            hidden = masks["robot"].copy()
            for n in objects:
                if n not in ids or ids == ["target"]:
                    hidden |= masks[n]
            self._hidden[prompt] = hidden
        return found

    def occluders(self, prompt: str) -> np.ndarray | None:
        """Pixels of the last segmented frame that may hide part of `prompt`'s object: the fit ignores them."""
        return getattr(self, "_hidden", {}).get(prompt)


def open_world(seed: int, realtime: bool, kin: Kinematics) -> tuple[SimServos, SimCameras, SimClock | None, SimBench]:
    ep = episode(seed)
    sim = Sim(with_box(SimSpec(seed=seed), ep.box, ep.target_xy), clock=time.monotonic if realtime else None)
    clock = None if realtime else SimClock(sim)
    return SimServos(sim), SimCameras(sim), clock, SimBench(sim, kin, clock, seed)
