from __future__ import annotations

import base64
import math
import hashlib
import io
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import ArmdError
from .fake import DEFAULT_BOX, FakeArm
from .fakecam import FakeCameras
from .frames import Cameras, FileCameras, NoFrame, encode, fresh_capture, fresh_frames, turned
from .guard import Clock, Guard, Servos
from .kinematics import ARM, GRIPPER, MOTORS, ROLL, SPOON_M, URDF_PATH, Kinematics, Unreachable
from .motion import TELEOP_TILT_AXES, TELEOP_TIP_AXES, Mover
from .poses import PoseBook
from .segment import DEFAULT_SIZE, SIZES, Segmenter, candidates, describe, edge_band, mask_stats, outlined
from .settings import Settings

POSES_FILE = Path("runs/armd/poses.json")
FAKE_POSES_FILE = Path("runs/armd/fake/poses.json")
SIM_POSES_FILE = Path("runs/armd/sim/poses.json")
BOX_FIELDS = ("x", "y", "w", "d", "h")


TELEOP_DEADMAN_S = 0.3
TELEOP_MAX_M_S = 0.2
TELEOP_MAX_DEG_S = 90.0


def _clearance(table_z: float, spoons: bool = False):
    """The gripper and camera's clearance above the desk, from the arm's MuJoCo model; None without MuJoCo."""
    try:
        from .clearance import Clearance

        return Clearance(table_z, spoons)
    except ImportError:
        return None


def _kinematics(settings: Settings) -> Kinematics:
    return Kinematics(tool_m=SPOON_M if settings.spoons else 0.0)


class Armd:
    def __init__(self, settings: Settings, servos: Servos, cameras: Cameras, kind: str, poses_path: Path,
                 clock: Clock | None = None, fake: FakeArm | None = None, sim=None):
        self.settings = settings
        self.kind = kind
        self.kin = _kinematics(settings)
        self.guard = Guard(servos, clock)
        self.poses = PoseBook(poses_path)
        self.mover = Mover(self.guard, self.kin, self.poses, settings.speed_dps, settings.table_z, _clearance(settings.table_z, settings.spoons))
        self._locator = None
        self.cameras = cameras
        self.fake = fake
        self.sim = sim
        self.segmenter = Segmenter()
        self._motion = threading.Lock()
        self._teleop_lock = threading.Lock()
        self._teleop: tuple[dict[str, float], float] = ({}, 0.0)
        self._teleop_thread: threading.Thread | None = None
        self.teleop_error: str | None = None

    def state(self) -> dict:
        r = self.guard.read()
        pose = self.kin.pose(r.q)
        return {
            "t": time.time(),
            "kind": self.kind,
            "allow_motion": self.settings.allow_motion,
            "joints": {m: round(float(v), 2) for m, v in zip(MOTORS, r.q)},
            "tip": {k: round(float(v), 4) for k, v in zip("xyz", pose.xyz)},
            "pan_deg": round(pose.pan_deg, 2),
            "reach_m": round(pose.reach_m, 4),
            "height_m": round(float(pose.xyz[2]) - self.settings.table_z, 4),
            "pitch_deg": round(pose.pitch_deg, 2),
            "roll_deg": round(pose.roll_deg, 2),
            "gripper_pct": round(float(r.q[GRIPPER]), 2),
            "grip": self.mover.grip_fact(float(r.q[GRIPPER])),
            "amps": {m: round(float(a), 3) for m, a in zip(MOTORS, r.amps)},
            "peak_amps": round(self.guard.peak_amps, 3),
            "torque": self.guard.torque(),
        }

    def locate(self, body: dict) -> dict:
        try:
            u, v, aspect = (float(body[k]) for k in ("u", "v", "aspect"))
            height = float(body.get("height_m", 0.0))
            joints = body.get("joints")
            q = self.guard.read().q if joints is None else np.array([float(joints[m]) for m in MOTORS])
        except (KeyError, TypeError, ValueError) as e:
            raise ArmdError(400, "bad_request", "body is {u, v, aspect, height_m?, joints?}: u, v in 0..1 of the upright wrist "
                            "image; joints ({motor: deg}, as /state gives them) place a recorded frame instead of the live one") from e
        if self._locator is None:
            self._locator = self._new_locator()
        return self._locator.locate(q, u, v, aspect, height)

    def _new_locator(self):
        from .locate import REAL_CAMERA, Locator

        return Locator(self.kin, self.settings.table_z, None if self.kind == "sim" else REAL_CAMERA)

    def jaws(self, body: dict) -> dict:
        """Where the two jaws (the spoons, when fitted) reach to, around the arm: at the live joints, or with the jaw
        tips at `pose` ({pan_deg, reach_m, height_m, pitch_deg, roll_deg}, as /act's `to`) and the gripper at `pct`.
        A grasp works out how wide to open and where to stand from this, since the moving jaw swings on a hinge."""
        if self.mover.clearance is None:
            raise ArmdError(501, "no_model", "the arm's MuJoCo model is not loaded (no MuJoCo)")
        q = (self.guard.goal if self.guard.goal is not None else self.guard.read().q).copy()
        try:
            pose = body.get("pose")
            if pose:
                now = self.kin.pose(q)
                pan, roll = float(pose.get("pan_deg", q[0])), float(pose.get("roll_deg", q[ROLL]))
                if abs(roll) > self.guard.limit["wrist_roll"]:
                    raise Unreachable(f"the wrist turns {self.guard.limit['wrist_roll']:.0f}° either way, not {roll:.0f}°")
                reach = float(pose.get("reach_m", now.reach_m))
                z = self.settings.table_z + float(pose["height_m"]) if "height_m" in pose else float(now.xyz[2])
                q[0], q[ROLL] = pan, roll
                q[:ROLL] = self.kin.solve(pan, reach, z, float(pose.get("pitch_deg", now.pitch_deg)), roll, q, self.guard.limit)[:ROLL]
            if "pct" in body:
                q[GRIPPER] = float(body["pct"])
        except Unreachable as e:
            raise ArmdError(422, "unreachable", str(e)) from e
        except (TypeError, ValueError) as e:
            raise ArmdError(400, "bad_request", "body is {pose?: {pan_deg, reach_m, height_m, pitch_deg, roll_deg}, pct?}") from e
        if self._locator is None:
            self._locator = self._new_locator()
        # The desk check of a move uses the same MuJoCo state: one at a time.
        with self._motion:
            fixed, moving = self.mover.clearance.jaw_ends(q)
            lowest, part = self.mover.clearance.lowest(q)
            n = self.mover.clearance.closing_normal(q)
        # The face's direction across the table, from the arm's line out to the jaws (counter-clockwise from above).
        out = fixed[:2] - self.kin.pan_axis_xy
        face_deg = math.degrees(math.atan2(n[1], n[0]) - math.atan2(out[1], out[0]))
        return {"face_deg": round((face_deg + 180) % 360 - 180, 1),"fixed": self._locator.place(fixed), "moving": self._locator.place(moving), "gap_m": round(float(np.linalg.norm(moving - fixed)), 4),
                "lowest": {"height_m": round(float(lowest), 4), "part": part}}

    def triangulate(self, body: dict) -> dict:
        if self._locator is None:
            self._locator = self._new_locator()
        try:
            return self._locator.triangulate(body["a"], body["b"])
        except (KeyError, TypeError, ValueError) as e:
            raise ArmdError(400, "bad_request", "body is {a: ray, b: ray}, each {origin_m, dir} from /locate") from e

    def act(self, motion: object) -> dict:
        if not isinstance(motion, dict):
            raise ArmdError(400, "bad_request", "body is {motion: Motion}")
        moves = motion.get("kind") != "remember"
        if moves and not self.settings.allow_motion:
            raise ArmdError(403, "motion_not_allowed", "allow_motion = false in valet.toml: only remember works")
        with self._motion:
            t0 = time.monotonic()
            before = self.state()
            outcome = self.mover.execute(motion)
            after = self.state()
        result = {"ok": outcome.ok, "before": before, "after": after, "ms": round((time.monotonic() - t0) * 1000.0)}
        if outcome.refused:
            result["refused"] = outcome.refused
        if outcome.floor is not None:
            result["floor"] = outcome.floor
        if outcome.stopped:
            result["stopped"] = outcome.stopped
        return result

    def teleop(self, body: dict) -> dict:
        """Sets the arm's velocity for the next TELEOP_DEADMAN_S (the jaw tips' side, reach and height in m/s, their
        pitch and roll in °/s, or any joint by name in °/s: see Mover.teleop), starting the
        teleop loop if it is not running. A page holding a key sends this every 100 ms; when the updates stop, the arm
        slows to a stop on its own. Refused while another motion runs."""
        if not self.settings.allow_motion:
            raise ArmdError(403, "motion_not_allowed", "allow_motion = false in valet.toml")
        want = {}
        fields = [(a, f"{a}_m_s", TELEOP_MAX_M_S) for a in TELEOP_TIP_AXES] + [(a, f"{a}_deg_s", TELEOP_MAX_DEG_S) for a in (*TELEOP_TILT_AXES, *ARM)]
        for axis, key, most in fields:
            v = body.get(key, 0.0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ArmdError(400, "bad_request", f"{key} is a number")
            want[axis] = float(np.clip(v, -most, most))
        with self._teleop_lock:
            self._teleop = (want, time.monotonic() + TELEOP_DEADMAN_S)
            if self._teleop_thread and self._teleop_thread.is_alive():
                return {"running": True}
            if not any(want.values()):
                return {"running": False}
            if not self._motion.acquire(blocking=False):
                raise ArmdError(409, "busy", "another motion is running")
            self.teleop_error = None
            self._teleop_thread = threading.Thread(target=self._run_teleop, name="teleop", daemon=True)
            self._teleop_thread.start()
        return {"running": True}

    def _teleop_command(self) -> dict[str, float]:
        with self._teleop_lock:
            want, until = self._teleop
        return want if time.monotonic() < until else {}

    def _run_teleop(self) -> None:
        try:
            self.mover.teleop(self._teleop_command)
        except Exception as e:  # the loop's thread has no caller to raise to; the next /teleop reports it
            self.teleop_error = str(e)
        finally:
            self._motion.release()

    def hold(self) -> dict:
        self.guard.interrupt("stopped by a hold request")
        with self._motion:
            self.guard.hold()
        return self.state()

    def relax(self) -> dict:
        self.guard.relax("relaxed by request")
        return self.state()

    def frames(self, cams: object, max_side: object = None) -> dict:
        if not isinstance(cams, list) or not all(isinstance(c, str) for c in cams):
            raise ArmdError(400, "bad_request", 'cams is a list of camera names, e.g. ["wrist", "side"]')
        if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16):
            raise ArmdError(400, "bad_request", "max_side is an integer of at least 16")
        return fresh_frames(self.cameras, cams, max_side, float(self.guard.read().q[ROLL]))

    def segment(self, body: dict) -> dict:
        """SAM 3 on the current frame of one camera (upright, as /frames serves it), or on `image` (a base64 JPEG
        or PNG, such as a recorded upright frame, with the `wrist_roll_deg` it was turned upright at so the
        corners the turn filled count as edge), best mask per prompt; with `candidates`, also every whole object any
        prompt found, numbered on a copy of the frame (`outlined`). Runs beside motion, never inside it: it reads the joints once, for the
        wrist's upright turn."""
        prompts, cam = body.get("prompts"), body.get("cam", "wrist")
        size, max_side, given = body.get("size", DEFAULT_SIZE), body.get("max_side"), body.get("image")
        if (not isinstance(prompts, list) or not 1 <= len(prompts) <= 8
                or not all(isinstance(p, str) and 0 < len(p.strip()) <= 200 for p in prompts)):
            raise ArmdError(400, "bad_request", 'prompts is a list of 1 to 8 short object names, e.g. ["blue bottle cap"]')
        if not isinstance(cam, str):
            raise ArmdError(400, "bad_request", 'cam is a camera name, e.g. "wrist"')
        if type(size) is not int or size not in SIZES:
            raise ArmdError(400, "bad_request", f"size is one of {list(SIZES)} (SAM 3's input side; default {DEFAULT_SIZE})")
        if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16):
            raise ArmdError(400, "bad_request", "max_side is an integer of at least 16")
        if given is not None:
            try:
                data = base64.b64decode(given, validate=True)
                image = Image.open(io.BytesIO(data)).convert("RGB")
            except (TypeError, ValueError, OSError) as e:
                raise ArmdError(400, "bad_request", f"image is a base64 JPEG or PNG ({e})") from None
            frame = {"cam": cam, "sha256": hashlib.sha256(data).hexdigest(), "width": image.width, "height": image.height,
                     "mime": "image/jpeg", "data_b64": given}
            roll = body.get("wrist_roll_deg")
            if roll is not None and (isinstance(roll, bool) or not isinstance(roll, (int, float))):
                raise ArmdError(400, "bad_request", "wrist_roll_deg is the roll the image was taken at, in degrees")
            blank = Image.new("L", image.size, 255)
            sensor = np.asarray(turned(cam, blank, None, float(roll)) if roll is not None else blank) > 127
        else:
            try:
                capture, now = fresh_capture(self.cameras, cam)
            except NoFrame as e:
                raise ArmdError(503, "no_frame", f"no {cam} frame: {e}") from None
            roll = float(self.guard.read().q[ROLL])
            frame = encode(cam, capture, now, max_side, roll)
            image = Image.open(io.BytesIO(base64.b64decode(frame["data_b64"]))).convert("RGB")
            sensor = np.asarray(turned(cam, Image.new("L", capture.image.size, 255), max_side, roll)) > 127
        prompts = list(dict.fromkeys(prompts))
        found, timing = self.segmenter.segment(image, prompts, size)
        band = edge_band(sensor)
        more = {}
        if body.get("candidates"):
            # Every whole object any prompt found, numbered on a copy of the frame, for a decision model to choose among.
            cands = candidates(found, band)
            buf = io.BytesIO()
            outlined(image, [i.mask for _, i in cands]).save(buf, "JPEG", quality=90)
            data = buf.getvalue()
            more = {"candidates": [{"n": k + 1, "prompt": p, "found": True, "score": round(i.score, 3), "count": 1, **mask_stats(i.mask, band)} for k, (p, i) in enumerate(cands)],
                    "outlined": {**{k: v for k, v in frame.items() if k != "data_b64"}, "sha256": hashlib.sha256(data).hexdigest(),
                                 "data_b64": base64.b64encode(data).decode("ascii")}}
        if not body.get("frame"):
            frame = {k: v for k, v in frame.items() if k != "data_b64"}
        return {"frame": frame, "size": size, **timing,
                "results": {p: describe(found.get(p, []), band, bool(body.get("mask"))) for p in prompts}, **more}

    def pose_book(self) -> dict:
        return self.poses.as_json()

    def fake_truth(self) -> dict:
        return self._fake().truth()

    def fake_reset(self, box: object = None) -> dict:
        fake = self._fake()
        spec = box or {}
        if not isinstance(spec, dict) or not all(isinstance(spec.get(k, 0.0), (int, float)) for k in BOX_FIELDS):
            raise ArmdError(400, "bad_request", "box is {x, y, w, d, h} in metres")
        placed = replace(DEFAULT_BOX, **{k: float(spec[k]) for k in BOX_FIELDS if k in spec})
        placed = replace(placed, z=self.settings.table_z + placed.h / 2)
        self.guard.interrupt("fake reset")
        with self._motion:
            fake.reset(placed)
            self.guard.goal = None
            self.guard.hold()
            self.mover.forget_grip()
        return fake.truth()

    def sim_truth(self) -> dict:
        return self._sim().truth()

    def sim_reset(self, body: dict) -> dict:
        """A benchmark episode by category and seed (simtask.py); the arm goes back to its start pose, holding."""
        from .simtask import CATEGORIES, episode

        world = self._sim()
        category, seed = body.get("category", CATEGORIES[0]), body.get("seed", 0)
        if category not in CATEGORIES or isinstance(seed, bool) or not isinstance(seed, int):
            raise ArmdError(400, "bad_request", f"body is {{category, seed}}: category one of {list(CATEGORIES)}, seed an integer")
        ep = episode(category, seed, world.polar)
        self.guard.interrupt("sim reset")
        with self._motion:
            world.reset(ep)
            self.guard.goal = None
            self.guard.hold()
            self.mover.forget_grip()
        return world.truth()

    def close(self) -> None:
        close = getattr(self.guard.servos, "close", None)
        if close:
            close()

    def _sim(self):
        if self.sim is None:
            raise ArmdError(404, "not_found", "sim mode only")
        return self.sim

    def _fake(self) -> FakeArm:
        if self.fake is None:
            raise ArmdError(404, "not_found", "fake mode only")
        return self.fake


def open_fake(settings: Settings, clock: Clock | None = None, poses_path: Path = FAKE_POSES_FILE) -> Armd:
    from .guard import RealClock

    clock = clock or RealClock()
    kin = Kinematics()
    arm = FakeArm(kin, clock, settings.table_z, replace(DEFAULT_BOX, z=settings.table_z + DEFAULT_BOX.h / 2))
    return Armd(settings, arm, FakeCameras(kin, arm), "fake", poses_path, clock=clock, fake=arm)


def open_sim(settings: Settings, clock: Clock | None = None, poses_path: Path = SIM_POSES_FILE, category: str = "generalization", seed: int = 0) -> Armd:
    from .guard import RealClock
    from .sim import SimSpec, open_world
    from .simscene import SceneSpec

    clock = clock or RealClock()
    world, arm, cameras = open_world(SimSpec(scene=SceneSpec(table_z=settings.table_z, spoons=settings.spoons)), clock, _kinematics(settings), category, seed)
    return Armd(settings, arm, cameras, "sim", poses_path, clock=clock, sim=world)


def open_so101(settings: Settings, poses_path: Path = POSES_FILE) -> Armd:
    from ..hardware.direct import Arm

    arm = Arm(port=settings.port, robot_id=settings.robot_id, urdf=str(URDF_PATH))
    return Armd(settings, arm, FileCameras(settings.cameras), "so101", poses_path)
