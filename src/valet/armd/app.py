from __future__ import annotations

import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .errors import ArmdError
from .fake import DEFAULT_BOX, FakeArm
from .fakecam import FakeCameras
from .frames import Cameras, FileCameras, fresh_frames
from .guard import Clock, Guard, Servos
from .kinematics import ARM, GRIPPER, MOTORS, ROLL, URDF_PATH, Kinematics
from .motion import TELEOP_TILT_AXES, TELEOP_TIP_AXES, Mover
from .poses import PoseBook
from .settings import Settings

POSES_FILE = Path("runs/armd/poses.json")
FAKE_POSES_FILE = Path("runs/armd/fake/poses.json")
BOX_FIELDS = ("x", "y", "w", "d", "h")


TELEOP_DEADMAN_S = 0.3
TELEOP_MAX_M_S = 0.2
TELEOP_MAX_DEG_S = 90.0
TELEOP_MAX_PCT_S = 60.0


def _clearance(table_z: float):
    """The gripper and camera's clearance above the desk, from the arm's MuJoCo model; None without MuJoCo."""
    try:
        from .clearance import Clearance

        return Clearance(table_z)
    except ImportError:
        return None


def _kinematics(settings: Settings) -> Kinematics:
    return Kinematics(tool_m=settings.spoon_m, tool_up_m=settings.spoon_up_m)


class Armd:
    def __init__(self, settings: Settings, servos: Servos, cameras: Cameras, kind: str, poses_path: Path,
                 clock: Clock | None = None, fake: FakeArm | None = None):
        self.settings = settings
        self.kind = kind
        self.kin = _kinematics(settings)
        self.guard = Guard(servos, clock)
        self.poses = PoseBook(poses_path)
        self.mover = Mover(self.guard, self.kin, self.poses, settings.speed_dps, settings.table_z, _clearance(settings.table_z))
        self._located = None
        self.cameras = cameras
        self.fake = fake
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

    def _locator(self):
        if self._located is None:
            from .locate import Locator

            self._located = Locator(self.kin, self.settings.table_z, fixed_tip_at=self.settings.fixed_tip_at, moving_tip_line=self.settings.moving_tip_at)
        return self._located

    def _picked(self, body: dict, height_key: str) -> tuple[float, float, float, float, np.ndarray, np.ndarray]:
        """A spot picked in a wrist picture: u, v, aspect, its height above the desk, the joints the picture was taken
        at, and the joints now."""
        try:
            u, v, aspect = (float(body[k]) for k in ("u", "v", "aspect"))
            height = float(body.get(height_key, 0.0))
            joints = body.get("joints")
            now = self.guard.read().q
            seen = now if joints is None else np.array([float(joints[m]) for m in MOTORS])
        except (KeyError, TypeError, ValueError) as e:
            raise ArmdError(400, "bad_request", f"body is {{u, v, aspect, {height_key}?, joints?}}: u, v in 0..1 of the wrist "
                            "image; joints ({motor: deg}, as /state gives them) place a recorded frame instead of the live one") from e
        return u, v, aspect, height, seen, now

    def locate(self, body: dict) -> dict:
        u, v, aspect, height, seen, _ = self._picked(body, "height_m")
        return self._locator().locate(seen, u, v, aspect, height)

    def aim(self, body: dict) -> dict:
        u, v, aspect, top, seen, now = self._picked(body, "top_m")
        out = self._locator().aim(seen, now, u, v, aspect, top, "middle" if body.get("under") == "middle" else "fixed jaw")
        width = body.get("width_m")
        if out.get("hit") and isinstance(width, (int, float)) and not isinstance(width, bool) and width > 0:
            out["opening"] = self._locator().opening_for(now, float(width))
        return out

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
        if outcome.info is not None:
            result["info"] = outcome.info
        return result

    def teleop(self, body: dict) -> dict:
        """Sets the arm's velocity for the next TELEOP_DEADMAN_S (the jaw tips' side, reach and height in m/s, their
        pitch and roll in °/s, any joint by name in °/s, the jaws' opening in %/s: see Mover.teleop), starting the
        teleop loop if it is not running. A page holding a key sends this every 100 ms; when the updates stop, the arm
        slows to a stop on its own. Refused while another motion runs."""
        if not self.settings.allow_motion:
            raise ArmdError(403, "motion_not_allowed", "allow_motion = false in valet.toml")
        want = {}
        fields = [(a, f"{a}_m_s", TELEOP_MAX_M_S) for a in TELEOP_TIP_AXES] + [(a, f"{a}_deg_s", TELEOP_MAX_DEG_S) for a in (*TELEOP_TILT_AXES, *ARM)] + [("gripper", "gripper_pct_s", TELEOP_MAX_PCT_S)]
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

    def frames(self, cams: object, max_side: object = None, plumb: object = None, grid: object = False) -> dict:
        """`plumb`: draw on the wrist frame the line straight down from each jaw tip to the desk (locate.Locator.plumb);
        true, or {ring_cm} to ring where each tip passes that height (the top of the thing it is coming down on)."""
        if not isinstance(cams, list) or not all(isinstance(c, str) for c in cams):
            raise ArmdError(400, "bad_request", 'cams is a list of camera names, e.g. ["wrist", "side"]')
        if max_side is not None and (isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 16):
            raise ArmdError(400, "bad_request", "max_side is an integer of at least 16")
        ring_cm = plumb.get("ring_cm", 0.0) if isinstance(plumb, dict) else 0.0
        if isinstance(ring_cm, bool) or not isinstance(ring_cm, (int, float)):
            raise ArmdError(400, "bad_request", "plumb is true or {ring_cm: number}")
        lines = self._locator().plumb(self.guard.read().q, float(ring_cm) / 100.0) if plumb else None
        return fresh_frames(self.cameras, cams, max_side, plumb=lines, grid=grid is True)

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

    def close(self) -> None:
        close = getattr(self.guard.servos, "close", None)
        if close:
            close()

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


def open_so101(settings: Settings, poses_path: Path = POSES_FILE) -> Armd:
    from ..hardware.direct import Arm

    arm = Arm(port=settings.port, robot_id=settings.robot_id, urdf=str(URDF_PATH))
    return Armd(settings, arm, FileCameras(settings.cameras), "so101", poses_path)
