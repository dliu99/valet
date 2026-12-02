"""Deltas start from the goal armd last commanded, not the present position, so sag under load
is not compounded."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .errors import ArmdError
from .guard import ARM_JOINTS, Guard, Reading
from .kinematics import ARM, GRIPPER, PAN, ROLL, Kinematics, Unreachable
from .poses import PoseBook

EASED_PEAK_OVER_MEAN_SPEED = 1.5
OPEN_PCT = 60.0
GRIP_STEP_PCT = 2.0
GRIP_STALL_AMPS = 0.9
GRIP_STALL_LAG_PCT = 8.0
SQUEEZE_PCT = 3.0
EMPTY_AT_OR_BELOW_PCT = 4.0
JAMMED_IF_CLOSED_LESS_THAN_PCT = 5.0
GRIP_MOVED_SINCE_PCT = 6.0
DROPPED_IF_CLOSED_FURTHER_PCT = 1.5
<<<<<<< HEAD
SHORT_OF_TARGET_M = 0.03
# Moving in joint space, the jaws can arc a little past the straight line between two in-bounds points.
PATH_SLACK_M = 0.003
=======
>>>>>>> origin/main
LAST_GRASP_POSE = "last_grasp"
DELTA_FIELDS = ("pan_deg", "reach_m", "height_m", "pitch_deg", "roll_deg")
TELEOP_TIP_AXES = ("side", "reach", "height")
TELEOP_TILT_AXES = ("pitch", "roll")
TELEOP_ACCEL_M_S2 = 0.6
TELEOP_ACCEL_DEG_S2 = 300.0
TELEOP_IDLE_S = 1.0
TELEOP_MAX_JOINT_STEP_DEG = 10.0
TELEOP_PITCH_GIVE_DEG = (5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 40, -40)


@dataclass(frozen=True)
class Outcome:
    ok: bool
    refused: str | None = None
    stopped: str | None = None


@dataclass(frozen=True)
class GripStop:
    command: str
    started_pct: float
    stopped_pct: float


def _smoothstep(s: float) -> float:
    return s * s * (3 - 2 * s)


def _number(motion: dict, key: str) -> float:
    v = motion.get(key, 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ArmdError(400, "bad_request", f"{key} must be a number")
    return float(v)


class Mover:
    def __init__(self, guard: Guard, kin: Kinematics, poses: PoseBook, max_speed_dps: float, table_z: float = 0.0,
                 min_jaw_height_m: float = 0.01, max_reach_m: float = 0.42):
        self.guard = guard
        self.table_z = table_z
        self.floor_z = table_z + min_jaw_height_m
        self.max_reach_m = max_reach_m
        self.kin = kin
        self.poses = poses
        self.max_speed_dps = max_speed_dps
        self._grip: GripStop | None = None

    def execute(self, motion: dict) -> Outcome:
        kind = motion.get("kind")
        if kind == "delta":
            return self.delta(motion)
        if kind == "to":
            return self.to(motion)
        if kind == "pose":
            return self.goto(motion.get("name"))
        if kind == "grip":
            return self.grip(motion.get("to"), motion.get("pct"))
        if kind == "remember":
            return self.remember(motion.get("name"))
        raise ArmdError(400, "bad_request", f"unknown motion kind {kind!r}: delta, to, pose, grip or remember")

    def delta(self, motion: dict) -> Outcome:
        d = dict(zip(DELTA_FIELDS, (_number(motion, k) for k in DELTA_FIELDS)))
        speed = _number(motion, "speed_dps") or self.max_speed_dps
        start = self._engaged_goal()
        target = start.copy()
        target[PAN] += d["pan_deg"]
        target[ROLL] += d["roll_deg"]
        if d["reach_m"] or d["height_m"] or d["pitch_deg"]:
            now = self.kin.pose(start)
            target = self._clamped(target)
            reach, z = now.reach_m + d["reach_m"], now.xyz[2] + d["height_m"]
            try:
                target[:ARM_JOINTS] = self.kin.solve(target[PAN], reach, z, now.pitch_deg + d["pitch_deg"], target[ROLL], start, self.guard.limit)
            except Unreachable as e:
                raise self._unreachable(e, target[PAN], reach, z, target[ROLL], start) from e
        return self.move_joints(target, speed, bool(motion.get("stop_on_contact")))

    def to(self, motion: dict) -> Outcome:
        start = self._engaged_goal()
        now = self.kin.pose(start)
        given = {k: _number(motion, k) for k in DELTA_FIELDS if k in motion}
        target = start.copy()
        target[PAN] = given.get("pan_deg", start[PAN])
        target[ROLL] = given.get("roll_deg", start[ROLL])
        target = self._clamped(target)
        z = self.table_z + given["height_m"] if "height_m" in given else now.xyz[2]
        reach = given.get("reach_m", now.reach_m)
        try:
            target[:ARM_JOINTS] = self.kin.solve(target[PAN], reach, z, given.get("pitch_deg", now.pitch_deg), target[ROLL], start, self.guard.limit)
        except Unreachable as e:
            raise self._unreachable(e, target[PAN], reach, z, target[ROLL], start) from e
        return self.move_joints(target, _number(motion, "speed_dps") or self.max_speed_dps, bool(motion.get("stop_on_contact")))

    def teleop(self, command: Callable[[], dict[str, float]]) -> Outcome:
        """Drives the arm at the velocities `command()` gives each tick, as a game pad would. The jaw tips: `side` toward
        the arm's right, `reach` away from the base and `height` up, in m/s; `pitch` (tilting the jaws down) and `roll`,
        in °/s; tilt and roll are held while only the tips move, and where the held tilt cannot reach, up to 40° of it
        gives. Or each joint directly, by its name (`shoulder_lift`...), in °/s. Velocities ease at TELEOP_ACCEL_*, so
        any mix can be held and swapped freely. An empty command (the person let go, or stopped sending) slows to a
        stop, and after TELEOP_IDLE_S stopped, it ends. Joints stay inside their limits; a /hold ends it at once."""
        start = self._engaged_goal()
        axes = (*TELEOP_TIP_AXES, *TELEOP_TILT_AXES, *ARM)

        def solve(pan: float, reach: float, z: float, pitch: float, roll: float, seed: np.ndarray) -> np.ndarray:
            for give in (0, *TELEOP_PITCH_GIVE_DEG):
                try:
                    return self.kin.solve(pan, reach, z, pitch + give, roll, seed, self.guard.limit)
                except Unreachable:
                    pass
            raise Unreachable("out of reach at any tilt near the held one")

        def path():
            q, dt = start.copy(), self.guard.tick_s
            tip = None  # pan, reach, z, pitch, roll the tip moves hold; re-read from the joints after a joint move
            cur = dict.fromkeys(axes, 0.0)
            idle = 0.0
            while True:
                want = command()
                for k in axes:
                    step = (TELEOP_ACCEL_M_S2 if k in TELEOP_TIP_AXES else TELEOP_ACCEL_DEG_S2) * dt
                    cur[k] += float(np.clip(want.get(k, 0.0) - cur[k], -step, step))
                moving = any(cur.values())
                idle = 0.0 if moving or any(want.values()) else idle + dt
                if idle >= TELEOP_IDLE_S:
                    return
                if any(cur[j] for j in ARM):
                    q = self._clamped(q + np.array([cur[j] for j in ARM] + [0.0]) * dt)
                    tip = None
                elif moving:
                    if tip is None:
                        p = self.kin.pose(q)
                        tip = [float(q[PAN]), p.reach_m, float(p.xyz[2]), p.pitch_deg, float(q[ROLL])]
                    pan, reach, z, pitch, roll = tip
                    reach += cur["reach"] * dt
                    z += cur["height"] * dt
                    pan += math.degrees(cur["side"] * dt / max(reach, 0.05))
                    pitch += cur["pitch"] * dt
                    roll += cur["roll"] * dt
                    nxt = q.copy()
                    nxt[PAN], nxt[ROLL] = pan, roll
                    try:
                        if np.any(self._clamped(nxt)[[PAN, ROLL]] != nxt[[PAN, ROLL]]):
                            raise Unreachable("pan or roll limit")
                        nxt[:ARM_JOINTS] = solve(pan, reach, z, pitch, roll, q)
                        if float(np.max(np.abs(nxt - q)[:ARM_JOINTS])) > TELEOP_MAX_JOINT_STEP_DEG:
                            raise Unreachable("a joint would swing too far in one tick")
                        q, tip = nxt, [pan, reach, z, pitch, roll]
                    except Unreachable:
                        for k in (*TELEOP_TIP_AXES, *TELEOP_TILT_AXES):
                            cur[k] = 0.0
                yield q

        followed = self.guard.follow(path())
        return Outcome(followed.stopped is None, stopped=followed.stopped)

    def _unreachable(self, e: Unreachable, pan: float, reach: float, z: float, roll: float, seed: np.ndarray) -> ArmdError:
        ok = self.kin.pitches(pan, reach, z, roll, seed, self.guard.limit)
        hint = f"; there, pitches {ok[0]:.0f} to {ok[-1]:.0f}° are reachable" if ok else "; no pitch reaches that point"
        return ArmdError(422, "unreachable", f"{e}{hint}")

    def goto(self, name: object) -> Outcome:
        joints = self.poses.get(name) if isinstance(name, str) else None
        if joints is None:
            raise ArmdError(404, "not_found", f"no remembered pose named {name!r}")
        target = self._engaged_goal().copy()
        target[:ARM_JOINTS] = joints
        return self.move_joints(target, self.max_speed_dps)

    def remember(self, name: object) -> Outcome:
        source = self.guard.goal if self.guard.goal is not None else self.guard.read().q
        try:
            self.poses.remember(name, source[:ARM_JOINTS])
        except ValueError as e:
            raise ArmdError(400, "bad_request", str(e)) from e
        return Outcome(True)

    def move_joints(self, target: np.ndarray, speed_dps: float, stop_on_contact: bool = False) -> Outcome:
        """Eases every joint to `target` (kept inside the joint limits) at up to `speed_dps`. With `stop_on_contact`
        (the skills ask for it), a joint falling behind its goal, as when the arm presses on something, stops it."""
        start = self._engaged_goal()
        speed = min(abs(speed_dps), self.max_speed_dps) or self.max_speed_dps
        target = self._clamped(np.asarray(target, float))
        biggest = float(np.max(np.abs(target - start)[:ARM_JOINTS]))
        n = max(1, math.ceil(EASED_PEAK_OVER_MEAN_SPEED * biggest / speed / self.guard.tick_s))
        path = [start + (target - start) * _smoothstep(k / n) for k in range(1, n + 1)]
<<<<<<< HEAD
        self._refuse_out_of_bounds(start, path)
        followed = self.guard.follow(path)
        clamped = "clamped at the joint limits" if np.max(np.abs(target - wanted)) > 0.01 else None
        short = float(np.linalg.norm(self.kin.pose(followed.final.q).xyz - self.kin.pose(target).xyz))
        blocked = f"ended {short * 100:.1f} cm from the target (blocked)" if short > SHORT_OF_TARGET_M else None
        stopped = followed.stopped or clamped or blocked
        return Outcome(stopped is None, stopped=stopped)
=======
        followed = self.guard.follow(path, stop_on_lag=stop_on_contact)
        return Outcome(followed.stopped is None, stopped=followed.stopped)
>>>>>>> origin/main

    def grip(self, to: object, pct: object = None) -> Outcome:
        if to not in ("open", "close"):
            raise ArmdError(400, "bad_request", "grip `to` is open or close")
        start = self._engaged_goal()
        from_pct = float(self.guard.read().q[GRIPPER])
        if to == "open":
            wide = OPEN_PCT if pct is None else min(100.0, max(0.0, float(pct)))
            followed = self.guard.follow(self._gripper_path(start, from_pct, wide))
            self._grip = GripStop("open", from_pct, float(followed.final.q[GRIPPER]))
            return Outcome(followed.stopped is None, stopped=followed.stopped)

        def stalled(r: Reading, goal: np.ndarray) -> bool:
            return abs(r.amps[GRIPPER]) > GRIP_STALL_AMPS or r.q[GRIPPER] - goal[GRIPPER] > GRIP_STALL_LAG_PCT

        followed = self.guard.follow(self._gripper_path(start, from_pct, 0.0), stall=stalled)
        if followed.stopped:
            return Outcome(False, stopped=followed.stopped)
        stopped_pct = float((followed.stalled or followed.final).q[GRIPPER])
        if followed.stalled:
            squeeze = self.guard.goal.copy()
            squeeze[GRIPPER] = max(0.0, stopped_pct - SQUEEZE_PCT)
            settled = self.guard.follow([squeeze])
            if settled.stopped:
                return Outcome(False, stopped=settled.stopped)
            stopped_pct = float(settled.final.q[GRIPPER])
        self._grip = GripStop("close", from_pct, stopped_pct)
        if self.grip_fact(stopped_pct) == "holding":
            self.poses.remember(LAST_GRASP_POSE, self.guard.goal[:ARM_JOINTS])
        return Outcome(True)

    def grip_fact(self, gripper_pct: float) -> str:
        g = self._grip
        if g is None or abs(gripper_pct - g.stopped_pct) > GRIP_MOVED_SINCE_PCT:
            return "unknown"
        if g.command == "open":
            return "open"
        if g.stopped_pct <= EMPTY_AT_OR_BELOW_PCT:
            return "empty"
        if g.started_pct - g.stopped_pct < JAMMED_IF_CLOSED_LESS_THAN_PCT:
            return "jammed"
        if gripper_pct < g.stopped_pct - DROPPED_IF_CLOSED_FURTHER_PCT:
            return "dropped"
        return "holding"

    def forget_grip(self) -> None:
        self._grip = None

    def _refuse_out_of_bounds(self, start: np.ndarray, path: list[np.ndarray]) -> None:
        """Refuses, before anything moves, a path that takes the jaws below the floor or past the reach limit.
        Refused rather than clamped: a clamped move ends somewhere the caller did not ask for and goes on planning
        from. A path that starts out of bounds may still head back in, as long as it goes no further out."""
        here, end = self.kin.pose(start), self.kin.pose(path[-1])
        z0, z1 = float(here.xyz[2]), float(end.xyz[2])
        if z1 < self.floor_z and z1 < z0:
            raise ArmdError(422, "out_of_bounds", f"the jaws would end {self._above(z1)} above the table, below the {self._above(self.floor_z)} floor; nothing moved")
        if end.reach_m > self.max_reach_m and end.reach_m > here.reach_m:
            raise ArmdError(422, "out_of_bounds", f"the jaws would end {end.reach_m * 100:.1f} cm from the base, past the {self.max_reach_m * 100:.0f} cm limit; nothing moved")
        lowest, farthest = min(self.floor_z, z0, z1) - PATH_SLACK_M, max(self.max_reach_m, here.reach_m, end.reach_m) + PATH_SLACK_M
        for q in path:
            p = self.kin.pose(q)
            if p.xyz[2] < lowest or p.reach_m > farthest:
                where = f"{self._above(float(p.xyz[2]))} above the table" if p.xyz[2] < lowest else f"{p.reach_m * 100:.1f} cm from the base"
                raise ArmdError(422, "out_of_bounds", f"on the way the jaws would pass {where}, out of bounds; nothing moved")

    def _above(self, z: float) -> str:
        return f"{(z - self.table_z) * 100:.1f} cm"

    def _engaged_goal(self) -> np.ndarray:
        """The goal armd last commanded; with the arm limp or armd just started, torque goes on where the arm is."""
        if self.guard.goal is None:
            self.guard.hold()
        return self.guard.goal.copy()

    def _clamped(self, q: np.ndarray) -> np.ndarray:
        lim = np.array([self.guard.limit[m] for m in ARM])
        out = np.asarray(q, float).copy()
        out[:ARM_JOINTS] = np.clip(out[:ARM_JOINTS], -lim, lim)
        out[GRIPPER] = float(np.clip(out[GRIPPER], 0.0, 100.0))
        return out

    def _gripper_path(self, start: np.ndarray, from_pct: float, to_pct: float) -> list[np.ndarray]:
        steps = max(1, math.ceil(abs(to_pct - from_pct) / GRIP_STEP_PCT))
        path = []
        for k in range(1, steps + 1):
            goal = start.copy()
            goal[GRIPPER] = from_pct + (to_pct - from_pct) * k / steps
            path.append(goal)
        return path
