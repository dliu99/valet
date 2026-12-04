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
LAST_GRASP_POSE = "last_grasp"
# pinch: a gentle close for soft things. How fast the jaws close while feeling for it; how many ticks at the start
# show the lag they have in free air at that speed; how much more lag than that is a touch (bread held the moving
# spoon 0.6-2% back, free air under 0.2%: on the arm, 2026-12-02); and what counts as not giving when
# squeezed: bread gave 58-70% of the squeeze, the two spoons pressed on each other gave 32% (they flex).
# A relative move marked `touch` (a slow descent, a step at a time, that stops when a step makes no headway) may bring
# the gripper this far below where the model has the desk: the model's desk is good to a few millimetres, and jaws
# that stop 3 mm above a plate slide over a slice lying on it instead of pressing on it.
TOUCH_FLOOR_M = -0.008
PINCH_RATE_PCT_S = 8.0
PINCH_FREE_TICKS = 4
PINCH_TOUCH_PCT = 0.6
PINCH_HARD_GAVE_FRACTION = 0.45
PINCH_BACK_OFF_PCT = 1.5
# With `firm_pct`, the pinch is by force, not distance: it goes on closing past the first touch until the jaw is held
# this much further back (grips that carried a slice were held 1.3-1.7% apart; one that only slid it across the towel
# to the other spoon, then squeezed a set 5%, carried it loose), giving up `past_touch_pct` beyond the first touch.
PINCH_PAST_TOUCH_PCT = 9.0
# A move that watches the grip: jaws that were held this far from where they were sent are holding something, and
# they have lost it when they come within this much of it for this many ticks. Not a share of the first gap: a slice
# lifted free of what it lay on bends between the spoons and pushes back far less (4.5% fell to 1.0%, still held).
HELD_APART_PCT = 0.5
SLIPPED_WITHIN_PCT = 0.3
SLIPPED_TICKS = 5
DELTA_FIELDS = ("pan_deg", "reach_m", "height_m", "pitch_deg", "roll_deg")
TELEOP_TIP_AXES = ("side", "reach", "height")
TELEOP_TILT_AXES = ("pitch", "roll")
# The jaws, in % of their travel a second. Closing, the goal runs at most this far ahead of where the moving jaw is:
# on something, the squeeze builds the longer the key is held, up to this, and holds there when it is let go.
TELEOP_GRIP_AXIS = "gripper"
TELEOP_GRIP_LEAD_PCT = 12.0
TELEOP_ACCEL_PCT_S2 = 400.0
TELEOP_ACCEL_M_S2 = 0.6
TELEOP_ACCEL_DEG_S2 = 300.0
TELEOP_IDLE_S = 1.0
TELEOP_MAX_JOINT_STEP_DEG = 10.0
TELEOP_PITCH_GIVE_DEG = (5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 40, -40)
# A straight move solves the joints every STRAIGHT_STEP_M of jaw-tip travel (or STRAIGHT_STEP_DEG of tilt and turn).
STRAIGHT_STEP_M = 0.005
STRAIGHT_STEP_DEG = 5.0
# Waypoints this far apart in any joint mean the solver jumped to another way of holding the arm: not a straight move.
STRAIGHT_MAX_JUMP_DEG = 20.0
# The tilts a refusal at the desk reports the lowest jaw-tip height for, besides the one asked.
FLOOR_PITCHES = (-10, 0, 10, 20, 30, 45, 60, 75, 90)


@dataclass(frozen=True)
class Outcome:
    ok: bool
    refused: str | None = None
    stopped: str | None = None
    # With a refusal at the desk: the lowest the jaw tips may come at the goal, by tilt ({pitch_deg, height_m}).
    floor: list[dict] | None = None
    # What a pinch met, or how far the jaws were held apart through a move that watched the grip.
    info: dict | None = None


@dataclass(frozen=True)
class GripStop:
    command: str
    started_pct: float
    stopped_pct: float


def _smoothstep(s: float) -> float:
    return s * s * (3 - 2 * s)


def _floor_words(floor: list[dict], reach_m: float) -> str:
    """'there (28 cm out) the jaw tips may come down to 3.4 cm at pitch 0°, 1.8 cm at 10°, 1.0 cm at 20-90°'."""
    if not floor:
        return f"no tilt brings the jaw tips low there ({reach_m * 100:.0f} cm out)"
    groups: list[list] = []
    for f in floor:
        h = round(f["height_m"] * 100, 1)
        if groups and groups[-1][2] == h:
            groups[-1][1] = f["pitch_deg"]
        else:
            groups.append([f["pitch_deg"], f["pitch_deg"], h])
    said = ", ".join(f"{h:.1f} cm at {a:.0f}°" if a == b else f"{h:.1f} cm at {a:.0f}-{b:.0f}°" for a, b, h in groups)
    return f"there ({reach_m * 100:.0f} cm out) the jaw tips may come down to: {said} pitch"


def _number(motion: dict, key: str) -> float:
    v = motion.get(key, 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ArmdError(400, "bad_request", f"{key} must be a number")
    return float(v)


class Mover:
    def __init__(self, guard: Guard, kin: Kinematics, poses: PoseBook, max_speed_dps: float, table_z: float = 0.0, clearance=None):
        self.guard = guard
        self.table_z = table_z
        # How low the gripper, jaws and wrist camera come for a joint reading (clearance.Clearance); None skips the check.
        self.clearance = clearance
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
        if kind == "pinch":
            return self.pinch(motion)
        if kind == "remember":
            return self.remember(motion.get("name"))
        raise ArmdError(400, "bad_request", f"unknown motion kind {kind!r}: delta, to, pose, grip, pinch or remember")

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
        return self.move_joints(target, speed, bool(motion.get("stop_on_contact")), motion.get("contact_deg"), straight=True, watch_grip=bool(motion.get("watch_grip")), explain=bool(motion.get("explain")),
                                floor_m=TOUCH_FLOOR_M if motion.get("touch") else None)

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
        return self.move_joints(target, _number(motion, "speed_dps") or self.max_speed_dps, bool(motion.get("stop_on_contact")), motion.get("contact_deg"), straight=True, watch_grip=bool(motion.get("watch_grip")), explain=bool(motion.get("explain")))

    def teleop(self, command: Callable[[], dict[str, float]]) -> Outcome:
        """Drives the arm at the velocities `command()` gives each tick, as a game pad would. The jaw tips: `side` toward
        the arm's right, `reach` away from the base and `height` up, in m/s; `pitch` (tilting the jaws down) and `roll`,
        in °/s; tilt and roll are held while only the tips move, and where the held tilt cannot reach, up to 40° of it
        gives. Or each joint directly, by its name (`shoulder_lift`...), in °/s. Velocities ease at TELEOP_ACCEL_*, so
        any mix can be held and swapped freely. An empty command (the person let go, or stopped sending) slows to a
        stop, and after TELEOP_IDLE_S stopped, it ends. Joints stay inside their limits; a /hold ends it at once.
        `gripper`, in %/s, opens (positive) or closes the jaws alongside any of these."""
        start = self._engaged_goal()
        axes = (*TELEOP_TIP_AXES, *TELEOP_TILT_AXES, *ARM, TELEOP_GRIP_AXIS)
        latest: list[Reading | None] = [None]

        def seen(r: Reading, goal: np.ndarray) -> bool:
            latest[0] = r
            return False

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
                    step = (TELEOP_ACCEL_M_S2 if k in TELEOP_TIP_AXES else TELEOP_ACCEL_PCT_S2 if k == TELEOP_GRIP_AXIS else TELEOP_ACCEL_DEG_S2) * dt
                    cur[k] += float(np.clip(want.get(k, 0.0) - cur[k], -step, step))
                moving = any(v for k, v in cur.items() if k != TELEOP_GRIP_AXIS)
                idle = 0.0 if any(cur.values()) or any(want.values()) else idle + dt
                if cur[TELEOP_GRIP_AXIS]:
                    g = q[GRIPPER] + cur[TELEOP_GRIP_AXIS] * dt
                    if latest[0] is not None:
                        at = float(latest[0].q[GRIPPER])
                        g = min(max(g, at - TELEOP_GRIP_LEAD_PCT), at + TELEOP_GRIP_LEAD_PCT)
                    q = q.copy()
                    q[GRIPPER] = float(np.clip(g, 0.0, 100.0))
                if idle >= TELEOP_IDLE_S:
                    return
                if any(cur[j] for j in ARM):
                    nxt = self._clamped(q + np.array([cur[j] for j in ARM] + [0.0]) * dt)
                    if self._into_desk(q, [nxt]):
                        for j in ARM:
                            cur[j] = 0.0
                    else:
                        q = nxt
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
                        if self._into_desk(q, [nxt]):
                            raise Unreachable("into the desk")
                        q, tip = nxt, [pan, reach, z, pitch, roll]
                    except Unreachable:
                        for k in (*TELEOP_TIP_AXES, *TELEOP_TILT_AXES):
                            cur[k] = 0.0
                yield q

        followed = self.guard.follow(path(), stall=seen)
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

    def move_joints(self, target: np.ndarray, speed_dps: float, stop_on_contact: bool = False, contact_deg=None, straight: bool = False, watch_grip: bool = False, explain: bool = False,
                    floor_m: float | None = None) -> Outcome:
        """Eases every joint to `target` (kept inside the joint limits) at up to `speed_dps`. With `stop_on_contact`
        (the skills ask for it), a joint falling behind its goal, as when the arm presses on something, stops it.
        Easing the joints swings the jaws along a curve that can dip below both ends; with `straight`, a move whose
        curve would reach the desk takes the jaw tips along the straight line instead, and a goal that is itself too
        low is refused (with `explain`, saying how low the tips may come there at each tilt: that search takes
        seconds, so a caller that only needs to know it cannot go lower leaves it out)."""
        start = self._engaged_goal()
        speed = min(abs(speed_dps), self.max_speed_dps) or self.max_speed_dps
        target = self._clamped(np.asarray(target, float))
        path = self._eased(start, [target], speed)
        hit = self._into_desk(start, path, floor_m)
        if hit and straight:
            line = self._straight_line(start, target)
            if line is not None and not self._into_desk(start, eased := self._eased(start, line, speed), floor_m):
                path, hit = eased, None
        if hit:
            if not straight or not explain:
                return Outcome(False, refused=hit)
            if self._into_desk(start, [target]) is None:
                return Outcome(False, refused=f"{hit} on the way there; the goal itself is clear of the desk, so go up first, then across and down")
            goal = self.kin.pose(target)
            floor = self._floor(float(target[PAN]), goal.reach_m, goal.pitch_deg, float(target[ROLL]), target)
            return Outcome(False, refused=f"{hit}; {_floor_words(floor, goal.reach_m)}", floor=floor)
        if contact_deg is not None and (isinstance(contact_deg, bool) or not isinstance(contact_deg, (int, float)) or contact_deg <= 0):
            raise ArmdError(400, "bad_request", "contact_deg is how many degrees of extra lag count as touching, above 0")
        if not watch_grip:
            followed = self.guard.follow(path, stop_on_lag=stop_on_contact, lag_deg=None if contact_deg is None else float(contact_deg))
            return Outcome(followed.stopped is None, stopped=followed.stopped)
        # Jaws pinching something soft are held apart from where they were sent; when it slips out they close onto
        # it. Watched every tick, so a lift that has lost its load stops within a few ticks instead of at the top.
        first = self.guard.read()
        apart0 = float(first.q[GRIPPER] - start[GRIPPER])
        run = [0]

        def slipped(r: Reading, goal: np.ndarray) -> bool:
            run[0] = run[0] + 1 if r.q[GRIPPER] - goal[GRIPPER] < SLIPPED_WITHIN_PCT else 0
            return run[0] >= SLIPPED_TICKS

        holding = apart0 >= HELD_APART_PCT
        followed = self.guard.follow(path, stall=slipped if holding else None, stop_on_lag=stop_on_contact, lag_deg=None if contact_deg is None else float(contact_deg))
        last = followed.stalled or followed.final
        info = {"held_apart_start_pct": round(apart0, 2), "held_apart_end_pct": round(float(last.q[GRIPPER] - self.guard.goal[GRIPPER]), 2), "holding_at_start": holding}
        if followed.stopped:
            return Outcome(False, stopped=followed.stopped, info=info)
        if followed.stalled is not None:
            return Outcome(False, stopped=f"slip: the jaws closed onto where they were sent ({float(last.q[GRIPPER]):.1f}%): what they held has slipped out", info=info)
        return Outcome(True, info=info)

    def _eased(self, start: np.ndarray, waypoints: list[np.ndarray], speed: float) -> list[np.ndarray]:
        """Ticks from `start` through each waypoint in turn, slow at both ends, no joint faster than `speed` on
        average."""
        points = [start, *waypoints]
        travel = float(np.max(np.sum([np.abs(b - a) for a, b in zip(points, points[1:])], axis=0)[:ARM_JOINTS]))
        n = max(1, math.ceil(EASED_PEAK_OVER_MEAN_SPEED * travel / speed / self.guard.tick_s))
        segs = len(waypoints)
        path = []
        for k in range(1, n + 1):
            at = _smoothstep(k / n) * segs
            i = min(int(at), segs - 1)
            path.append(points[i] + (points[i + 1] - points[i]) * (at - i))
        return path

    def _straight_line(self, start: np.ndarray, target: np.ndarray) -> list[np.ndarray] | None:
        """Joint waypoints that take the jaw tips evenly to `target` (height, reach and pan, tilt and roll each
        changing at a steady rate, so the height never dips below both ends); None where that leaves the arm's reach."""
        a, b = self.kin.pose(start), self.kin.pose(target)
        across = math.radians(float(target[PAN] - start[PAN])) * max(a.reach_m, b.reach_m)
        travel = math.hypot(b.reach_m - a.reach_m, float(b.xyz[2] - a.xyz[2]), across)
        steps = max(1, math.ceil(max(travel / STRAIGHT_STEP_M, abs(b.pitch_deg - a.pitch_deg) / STRAIGHT_STEP_DEG,
                                     abs(float(target[ROLL] - start[ROLL])) / STRAIGHT_STEP_DEG)))
        out, seed = [], start
        for k in range(1, steps):
            s = k / steps
            q = start + (target - start) * s
            try:
                q[:ARM_JOINTS] = self.kin.solve(float(q[PAN]), a.reach_m + (b.reach_m - a.reach_m) * s, float(a.xyz[2] + (b.xyz[2] - a.xyz[2]) * s),
                                                a.pitch_deg + (b.pitch_deg - a.pitch_deg) * s, float(q[ROLL]), seed, self.guard.limit)
            except Unreachable:
                return None
            if float(np.max(np.abs(q - seed)[:ARM_JOINTS])) > STRAIGHT_MAX_JUMP_DEG:
                return None
            out.append(q)
            seed = q
        return [*out, target]

    def _floor(self, pan: float, reach: float, pitch: float, roll: float, like: np.ndarray) -> list[dict]:
        """How low the jaw tips may come at this pan and reach (every part kept off the desk), for each tilt that
        reaches down there: [{pitch_deg, height_m}], lowest first by tilt."""
        from .clearance import FLOOR_M

        def clear(h: float, p: float) -> bool:
            try:
                q = like.copy()
                q[:ARM_JOINTS] = self.kin.solve(pan, reach, self.table_z + h, p, roll, like, self.guard.limit)
            except Unreachable:
                return False
            return self._lowest(q)[0] >= FLOOR_M

        out = []
        for p in sorted({*FLOOR_PITCHES, round(pitch)}):
            lo, hi = 0.0, None
            for h in (0.015, 0.03, 0.05, 0.08, 0.12, 0.16):
                if clear(h, p):
                    hi = h
                    break
                lo = h
            if hi is None:
                continue
            for _ in range(5):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if clear(mid, p) else (mid, hi)
            out.append({"pitch_deg": float(p), "height_m": round(hi, 3)})
        return out

    def _lowest(self, q: np.ndarray) -> tuple[float, str]:
        """How high above the desk the hand's lowest point is, and which part it is. Spoons taped to the jaws are not
        in the arm's model, so their tips (the point the kinematics place) are counted here."""
        low = self.clearance.lowest(q)
        if self.kin.tool_m > 0:
            low = min(low, (float(self.kin.pose(q).xyz[2]) - self.table_z, "the spoon tips"))
        return low

    def _into_desk(self, start: np.ndarray, path: list[np.ndarray], floor_m: float | None = None) -> str | None:
        """Why the path would drive part of the gripper or the camera into the desk, or None. A path that starts that
        low may go no lower. The pose checked is the goal: the servos are sent it plus the Guard's correction for
        sag, but the arm ends near the goal, and checking the corrected pose too refused descents 2 cm above the desk.
        `floor_m` replaces the usual clearance, for a slow descent that is meant to end on the surface."""
        if self.clearance is None:
            return None
        from .clearance import FLOOR_M

        lowest = self._lowest

        start_z, _ = lowest(start)
        floor = min(FLOOR_M if floor_m is None else floor_m, start_z - 0.001)
        for q in path[::2] + [path[-1]]:
            z, part = lowest(q)
            if z < floor:
                return f"{part} would come down to {z * 100:.1f} cm from the desk (it may not go below {floor * 100:.1f} cm)"
        return None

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

    def pinch(self, motion: dict) -> Outcome:
        """Closes the jaws slowly from where they are until the moving jaw falls behind its goal by more than it does
        in free air (it is pressing on something), then closes `squeeze_pct` further and holds. Meeting nothing within
        `max_close_pct`, it opens back to where it started. Something that does not give when squeezed is hard (glass,
        the other jaw): it backs off. `info` says which: met nothing | soft | hard, with the openings."""
        max_close = float(np.clip(_number(motion, "max_close_pct") or 10.0, 1.0, 100.0))
        squeeze = float(np.clip(motion.get("squeeze_pct", 4.0), 0.0, 20.0))
        touch = float(np.clip(_number(motion, "touch_pct") or PINCH_TOUCH_PCT, 0.2, 5.0))
        if motion.get("firm_pct") is not None:
            return self._pinch_firm(max_close, touch, float(np.clip(_number(motion, "firm_pct"), touch, 15.0)),
                                    float(np.clip(_number(motion, "past_touch_pct") or PINCH_PAST_TOUCH_PCT, 1.0, 100.0)))
        start = self._engaged_goal()
        from_pct = float(self.guard.read().q[GRIPPER])
        step = PINCH_RATE_PCT_S * self.guard.tick_s
        path = []
        for k in range(1, max(1, math.ceil(max_close / step)) + 1):
            goal = start.copy()
            goal[GRIPPER] = max(0.0, from_pct - min(max_close, k * step))
            path.append(goal)
        free: list[float] = []

        def touching(r: Reading, goal: np.ndarray) -> bool:
            lag = float(r.q[GRIPPER] - goal[GRIPPER])
            if len(free) < PINCH_FREE_TICKS:
                free.append(lag)
                return False
            return lag - max(free) > touch

        followed = self.guard.follow(path, stall=touching)
        if followed.stopped:
            return Outcome(False, stopped=followed.stopped)
        if followed.stalled is None:
            back = self.guard.follow(self._gripper_path(self.guard.goal.copy(), float(self.guard.goal[GRIPPER]), from_pct))
            self._grip = GripStop("open", from_pct, float(back.final.q[GRIPPER]))
            return Outcome(back.stopped is None, stopped=back.stopped, info={"met": "nothing", "from_pct": round(from_pct, 1), "closed_pct": round(max_close, 1)})
        touched_pct = float(followed.stalled.q[GRIPPER])
        sent_pct = max(0.0, touched_pct - squeeze)
        held = self.guard.follow(self._gripper_path(self.guard.goal.copy(), float(self.guard.goal[GRIPPER]), sent_pct))
        if held.stopped:
            return Outcome(False, stopped=held.stopped)
        held_pct = float(held.final.q[GRIPPER])
        info = {"from_pct": round(from_pct, 1), "touched_pct": round(touched_pct, 1), "sent_pct": round(sent_pct, 1), "held_pct": round(held_pct, 1)}
        if squeeze > 0 and touched_pct - held_pct < squeeze * PINCH_HARD_GAVE_FRACTION:
            off = min(100.0, touched_pct + PINCH_BACK_OFF_PCT)
            back = self.guard.follow(self._gripper_path(self.guard.goal.copy(), float(self.guard.goal[GRIPPER]), off))
            self._grip = GripStop("open", from_pct, float(back.final.q[GRIPPER]))
            return Outcome(back.stopped is None, stopped=back.stopped, info={**info, "met": "hard", "backed_off_pct": round(off, 1)})
        self._grip = GripStop("close", from_pct, held_pct)
        return Outcome(True, info={**info, "met": "soft"})

    def _pinch_firm(self, max_close: float, touch: float, firm: float, past_touch: float) -> Outcome:
        """Closes slowly until the moving jaw is held `firm` further back than in free air, and holds there: the goal
        stays that far past the jaw, so the squeeze is a force, the same whatever slid before it built up. `info.met`:
        nothing (opened back), firm, or weak (closed `past_touch` beyond the first touch without it building up:
        opened back, since a jaw sliding over a soft thing feels like that)."""
        start = self._engaged_goal()
        from_pct = float(self.guard.read().q[GRIPPER])
        step = PINCH_RATE_PCT_S * self.guard.tick_s
        free: list[float] = []
        touched: list[float] = []
        firm_at: list[float] = []

        def held(r: Reading, goal: np.ndarray) -> bool:
            lag = float(r.q[GRIPPER] - goal[GRIPPER])
            if len(free) < PINCH_FREE_TICKS:
                free.append(lag)
                return False
            over = lag - max(free)
            if not touched and over > touch:
                touched.append(float(r.q[GRIPPER]))
            if touched and over >= firm:
                firm_at.append(float(r.q[GRIPPER]))
                return True
            return bool(touched) and touched[0] - float(r.q[GRIPPER]) > past_touch

        path = []
        for k in range(1, max(1, math.ceil((max_close + past_touch) / step)) + 1):
            goal = start.copy()
            goal[GRIPPER] = max(0.0, from_pct - k * step)
            path.append(goal)
        followed = self.guard.follow(path, stall=held)
        if followed.stopped:
            return Outcome(False, stopped=followed.stopped)
        now_pct = float((followed.stalled or followed.final).q[GRIPPER])
        if firm_at:
            self._grip = GripStop("close", from_pct, now_pct)
            return Outcome(True, info={"met": "firm", "from_pct": round(from_pct, 1), "touched_pct": round(touched[0], 1), "held_pct": round(now_pct, 1), "sent_pct": round(float(self.guard.goal[GRIPPER]), 1)})
        back = self.guard.follow(self._gripper_path(self.guard.goal.copy(), float(self.guard.goal[GRIPPER]), from_pct))
        self._grip = GripStop("open", from_pct, float(back.final.q[GRIPPER]))
        info = {"met": "weak", "touched_pct": round(touched[0], 1), "closed_to_pct": round(now_pct, 1)} if touched else {"met": "nothing", "closed_pct": round(from_pct - now_pct, 1)}
        return Outcome(back.stopped is None, stopped=back.stopped, info={**info, "from_pct": round(from_pct, 1)})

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
