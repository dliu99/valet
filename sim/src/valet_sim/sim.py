"""The simulated SO-101: joint goals in, physics, joint readings and camera frames out.

Joints are LeRobot calibrated degrees, as the real arm reads them (`so101_new_calib` takes them as radians);
the gripper's 0-100 is taken as degrees, which spans the model's jaw range. Goals are approached at the servo's
speed limit, as a real STS3215 does, and the servos are softer than Menagerie's (see ServoModel)."""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from .scene import GRASP_SITE, MOTORS, SIDE_CAMERA, WRIST_CAMERA, BoxSpec, SceneSpec, build, mujoco

START_JOINTS = {"shoulder_pan": 0.0, "shoulder_lift": -27.2, "elbow_flex": -1.0, "wrist_flex": 88.2, "wrist_roll": -90.0, "gripper": 60.0}
CAMERAS = {"wrist": WRIST_CAMERA, "side": SIDE_CAMERA}
MAX_CATCH_UP_S = 2.0
CURRENT_FILTER_S = 0.08
STILL_M_PER_S = 0.01


@dataclass(frozen=True)
class ServoModel:
    """Menagerie's kp 998 tracks within 0.03 deg but pulls 1.6-2.7 A on every goal step; the real arm read
    0.1-0.25 A moving at 8-25 deg/s. Current is the torque beyond the joint's damping: that damping stands for the
    motor's back-EMF, which costs no current, and counting it read 0.7 A on a freely closing jaw, so armd's 0.9 A
    grip stop tripped at first touch instead of on a squeeze."""

    kp: float = 80.0
    kv: float = 1.5
    max_speed_dps: float = 60.0
    amps_per_nm: float = 0.9
    idle_amps: float = 0.08


@dataclass(frozen=True)
class Optics:
    """What the real wrist camera does that MuJoCo's rasterizer does not."""

    barrel_k1: float = -0.205
    gain: tuple[float, float, float] = (0.96, 0.98, 1.03)
    blur_px: float = 0.6
    noise_sd: float = 0.012
    vignette: float = 0.15


@dataclass(frozen=True)
class Errors:
    """What the real arm gets wrong that its model does not (from dliu99/valet#11). All off by default, so the sim's
    kinematics and camera are exact unless a run asks otherwise.

    - `joint_offsets_deg` (one per motor): a mis-zeroed servo. Readings are the true angle plus the offset, and goals
      are taken the same way, so the arm agrees with itself but not with the world. The real arm's are about 5 deg.
    - `compliance_deg_per_nm`: each arm joint (not the gripper) bends past where its encoder reads by its load
      torque times this (gear backlash and link flex, which a servo cannot see). 4.0 sags the grasp point ~1.5 cm
      at the far edge of the task area, as the real arm does.
    - `mount_shift_m`, `mount_tilt_deg`: the wrist camera sits this far off the pose in `Look`, in the camera's own
      frame (x right, y up, z back out of the lens); the tilt is a rotation vector in degrees. `Sim.model` then holds
      the true mount (it renders the frames), so a policy must take its camera model from `build(SceneSpec())`."""

    joint_offsets_deg: tuple[float, ...] = (0.0,) * len(MOTORS)
    compliance_deg_per_nm: float = 0.0
    mount_shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mount_tilt_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def on(self) -> bool:
        return bool(any(self.joint_offsets_deg) or self.compliance_deg_per_nm or any(self.mount_shift_m) or any(self.mount_tilt_deg))


@dataclass(frozen=True)
class SimSpec:
    scene: SceneSpec = field(default_factory=SceneSpec)
    servo: ServoModel = field(default_factory=ServoModel)
    optics: Optics = field(default_factory=Optics)
    errors: Errors = field(default_factory=Errors)
    start: dict[str, float] = field(default_factory=lambda: dict(START_JOINTS))
    image_size: tuple[int, int] = (640, 360)
    seed: int = 0


@dataclass
class _Object:
    body: int
    geoms: np.ndarray
    qadr: int
    kind: str
    size: tuple[float, float, float]  # w, d, h


class Sim:
    """One arm and the objects of a scene. Drive it with `step(seconds)` (simulated time), or pass `clock` to have
    physics keep up with that clock on every call (what the HTTP server does). Safe to call from several threads."""

    def __init__(self, spec: SimSpec = SimSpec(), clock: Callable[[], float] | None = None):
        self.clock = clock
        self.lock = threading.RLock()
        self.renderer: _RenderThread | None = None
        self.load(spec)

    def load(self, spec: SimSpec) -> None:
        """Compiles `spec` afresh and starts it: another task's objects, or the arm's errors switched on or off."""
        with self.lock:
            if self.renderer is not None:
                self.renderer.close()
            self.spec = spec
            self.model = build(spec.scene)
            self.data = mujoco.MjData(self.model)
            m = self.model
            jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in MOTORS]
            self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
            self.range = np.degrees(m.jnt_range[jid])
            self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in MOTORS])
            self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
            self.damping = m.dof_damping[self.dadr].copy()
            for a in self.act:
                m.actuator_gainprm[a, 0] = spec.servo.kp
                m.actuator_biasprm[a, 1:3] = [-spec.servo.kp, -spec.servo.kv]
            self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, GRASP_SITE)
            scene = spec.scene
            sizes = {t.id: (t.w, t.w if t.kind != "box" else t.d, t.h) for t in scene.things}
            kinds = {t.id: t.kind for t in scene.things}
            if scene.box is not None:
                sizes["box"], kinds["box"] = (scene.box.w, scene.box.d, scene.box.h), "box"
            self.objects: dict[str, _Object] = {}
            for name in sizes:
                body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
                self.objects[name] = _Object(body, np.flatnonzero(m.geom_bodyid == body), int(m.jnt_qposadr[m.body_jntadr[body]]),
                                             kinds[name], sizes[name])
            self.goal_id = scene.goal if scene.goal in self.objects else next(iter(self.objects), None)
            self.of_body = {o.body: name for name, o in self.objects.items()}
            self.target_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target")
            self.jaws = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("gripper", "moving_jaw_so101_v1")}
            self.robot_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and m.geom_bodyid[g] not in self.of_body])
            self.camera = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
            self.offset = np.radians(np.asarray(spec.errors.joint_offsets_deg, float))
            self.compliance = np.radians(spec.errors.compliance_deg_per_nm) * (np.arange(len(MOTORS)) < MOTORS.index("gripper"))
            _shift_camera(m, self.camera, spec.errors)
            self.kin = mujoco.MjData(m)
            self.rng = np.random.default_rng(spec.seed)
            self.renderer = _RenderThread(self, spec.image_size)
            self.reset(scene.box, scene.target_xy)

    @property
    def box(self) -> BoxSpec | None:
        return self._box

    def reset(self, box: BoxSpec | None = None, target_xy: tuple[float, float] | None = None, seed: int | None = None) -> None:
        """A fresh episode in the same model. `seed` restarts the camera noise, so an episode's frames repeat. `box`
        resizes the benchmark box in place; other objects start where the scene put them."""
        with self.lock:
            m, d = self.model, self.data
            has_box = "box" in self.objects and self.spec.scene.box is not None
            box = (box or self.spec.scene.box) if has_box else None
            if box is not None:
                self._resize_box(box)
            mujoco.mj_resetData(m, d)
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            if box is not None:
                yaw = np.radians(box.yaw_deg)
                q = self.objects["box"].qadr
                d.qpos[q:q + 7] = [box.x, box.y, box.h / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                self.objects["box"].size = (box.w, box.d, box.h)
            if target_xy is not None and self.target_geom >= 0:
                m.geom_pos[self.target_geom][:2] = target_xy
            start = np.radians([self.spec.start[j] for j in MOTORS])
            d.qpos[self.qadr] = start - self.offset
            d.ctrl[self.act] = start - self.offset
            self.goal = start.copy()
            self.bend = np.zeros(len(MOTORS))
            self._box = box
            self.torque_avg = np.zeros(len(MOTORS))
            self.lifted = {name: 0.0 for name in self.objects}
            m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
            mujoco.mj_forward(m, d)
            self._t0 = self.clock() if self.clock else 0.0

    def _resize_box(self, box: BoxSpec) -> None:
        """Gives the compiled box another size, mass and friction, with the collision bounds and inertia that
        compiling the scene afresh would give: a box larger than its compiled bounds would pass through the jaws."""
        m = self.model
        o = self.objects["box"]
        g = int(o.geoms[0])
        half = np.array([box.w, box.d, box.h]) / 2
        m.geom_size[g] = half
        m.geom_rbound[g] = float(np.linalg.norm(half))
        m.geom_aabb[g] = [0.0, 0.0, 0.0, *half]
        m.geom_friction[g][0] = box.friction
        m.body_mass[o.body] = box.mass_kg
        hx, hy, hz = half ** 2
        m.body_inertia[o.body] = box.mass_kg / 3 * np.array([hy + hz, hx + hz, hx + hy])
        mujoco.mj_setConst(m, self.data)

    def step(self, seconds: float) -> None:
        with self.lock:
            self._run_until(self.data.time + seconds)

    def advance_to(self, t: float) -> None:
        """Steps the physics until simulated time reaches `t` (within one timestep)."""
        with self.lock:
            self._run_until(t)

    def now(self) -> float:
        with self.lock:
            self.sync()
            return float(self.data.time)

    def sync(self) -> None:
        if self.clock is None:
            return
        with self.lock:
            behind = self.clock() - self._t0 - self.data.time
            if behind > MAX_CATCH_UP_S:
                self._t0 += behind - MAX_CATCH_UP_S
            self._run_until(self.clock() - self._t0)

    def set_goals(self, goals: dict[str, float]) -> None:
        with self.lock:
            self.sync()
            for name, deg in goals.items():
                i = MOTORS.index(name)
                lo, hi = self.range[i]
                self.goal[i] = np.radians(np.clip(float(deg), lo, hi))

    def torque(self, on: bool) -> None:
        with self.lock:
            self.sync()
            if on:
                self.goal = self._reading()
                self.data.ctrl[self.act] = self.goal - self.offset - self.bend
                self.model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
            else:
                self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)

    def joints(self) -> dict[str, float]:
        with self.lock:
            self.sync()
            return dict(zip(MOTORS, (float(v) for v in np.degrees(self._reading()))))

    def torque_on(self) -> bool:
        return not (self.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION))

    def amps(self) -> dict[str, float]:
        with self.lock:
            self.sync()
            return dict(zip(MOTORS, (float(a) for a in self._amps())))

    def _amps(self) -> np.ndarray:
        if not self.torque_on():
            return np.zeros(len(MOTORS))
        return self.spec.servo.idle_amps + self.spec.servo.amps_per_nm * self.torque_avg

    def state(self) -> dict:
        with self.lock:
            self.sync()
            d = self.data
            return {
                "t": round(float(d.time), 3),
                "joints": {j: round(float(v), 2) for j, v in zip(MOTORS, np.degrees(self._reading()))},
                "goals": {j: round(float(v), 2) for j, v in zip(MOTORS, np.degrees(self.goal))},
                "amps": {j: round(float(a), 3) for j, a in zip(MOTORS, self._amps())},
                "torque": self.torque_on(),
                "grasp_point": [round(float(v), 4) for v in self._grasp_point()],
            }

    def truth(self) -> dict:
        """What only a simulator knows: for scoring, never for a policy to act on. `box`, `held`, `touching_jaws` and
        `lifted_m` are the goal object's (the benchmark box in the box task); `objects` has every object by id."""
        with self.lock:
            self.sync()
            touches = self._touches()
            objects = {name: self._object_truth(name, touches[name]) for name in self.objects}
            target = self.model.geom_pos[self.target_geom][:2] if self.target_geom >= 0 else None
            out: dict = {}
            if self.goal_id is not None:
                g = objects[self.goal_id]
                out = {
                    "box": {k: g[k] for k in ("x", "y", "z", "yaw_deg", "tilt_deg", "w", "d", "h")},
                    "held": g["held"],
                    "touching_jaws": g["touching_jaws"],
                    "lifted_m": g["lifted_m"],
                }
            out |= {
                "target": None if target is None else [round(float(v), 4) for v in target],
                "target_size_m": self.spec.scene.target_size_m,
                "goal": self.goal_id,
                "objects": objects,
            }
            if self.spec.errors.on():
                d = self.data
                out["true_arm"] = {"joints": {j: round(float(v), 3) for j, v in zip(MOTORS, np.degrees(d.qpos[self.qadr]))},
                                   "grasp_point": [round(float(v), 5) for v in d.site_xpos[self.site]],
                                   "believed_grasp_point": [round(float(v), 5) for v in self._grasp_point()]}
            return out

    def _object_truth(self, name: str, touching: set[int]) -> dict:
        o, d = self.objects[name], self.data
        pos = d.xpos[o.body]
        rot = d.xmat[o.body].reshape(3, 3)
        up = rot[:, 2]
        w, dd, h = o.size
        speed = float(np.linalg.norm(d.qvel[self.model.jnt_dofadr[self.model.body_jntadr[o.body]]:][:3]))
        on = sorted({"table" if b == 0 else "jaws" if b in self.jaws else self.of_body.get(b, "arm") for b in touching})
        return {
            "kind": o.kind,
            "x": round(float(pos[0]), 4), "y": round(float(pos[1]), 4), "z": round(float(pos[2]), 4),
            "yaw_deg": round(math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0]))), 1),
            "tilt_deg": round(float(np.degrees(np.arccos(np.clip(abs(up[2]), 0, 1)))), 1),
            "w": w, "d": dd, "h": h,
            "held": bool(self.jaws <= touching and self._bottom_m(name) > 0.003),
            "touching_jaws": bool(self.jaws & touching),
            "lifted_m": round(self.lifted[name], 4),
            "still": speed < STILL_M_PER_S,
            "touching": on,
        }

    def close_lift(self, lift_m: float = 0.03) -> dict:
        """What closing the jaws here and lifting `lift_m` would do, played on a copy of the physics: which object
        rises with the jaws. The live episode is untouched (its state, goals, filters and lift records are put back).
        A grader's label for close and descend steps, never a policy's input."""
        with self.lock:
            self.sync()
            live = (self.data, self.goal.copy(), self.torque_avg.copy(), dict(self.lifted), self.bend.copy())
            fork = mujoco.MjData(self.model)
            mujoco.mj_copyData(fork, self.model, self.data)
            self.data = fork
            try:
                return self._close_lift(lift_m)
            finally:
                self.data, self.goal, self.torque_avg, self.lifted, self.bend = live

    def _close_lift(self, lift_m: float) -> dict:
        m, d = self.model, self.data
        t0 = float(d.time)
        g = MOTORS.index("gripper")
        self.goal[g] = np.radians(self.range[g][0])
        last = float(self._reading()[g])
        for _ in range(60):
            self._run_until(d.time + 0.05)
            now = float(self._reading()[g])
            if abs(now - last) < np.radians(0.05):
                break
            last = now
        self.goal[g] = max(np.radians(self.range[g][0]), now - np.radians(3.0))
        self._run_until(d.time + 0.3)
        closed_pct = float(np.degrees(self._reading()[g]))
        z0 = {name: float(d.xpos[o.body][2]) for name, o in self.objects.items()}
        tip0 = d.site_xpos[self.site].copy()
        aim = tip0 + [0.0, 0.0, lift_m]
        # the joints that raise the grasp point straight up, hand held at its angle: solved on a kinematic copy
        arm = np.arange(g)
        k = mujoco.MjData(m)
        k.qpos[:] = d.qpos
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(20):
            mujoco.mj_kinematics(m, k)
            mujoco.mj_comPos(m, k)
            err = np.concatenate([aim - k.site_xpos[self.site], np.zeros(3)])
            if np.linalg.norm(err[:3]) < 0.0005:
                break
            mujoco.mj_jacSite(m, k, jacp, jacr, self.site)
            jac = np.vstack([jacp, jacr])[:, self.dadr[arm]]
            k.qpos[self.qadr[arm]] += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
        self.goal[arm] += k.qpos[self.qadr[arm]] - d.qpos[self.qadr[arm]]
        self._run_until(d.time + 1.5)
        touches = self._touches()
        rose = {name: round((float(d.xpos[o.body][2]) - z0[name]) * 100, 2) for name, o in self.objects.items()}
        tip_rose = float(d.site_xpos[self.site][2] - tip0[2])
        riders = [n for n, o in self.objects.items() if self.jaws <= touches[n] and rose[n] / 100 >= 0.5 * tip_rose > 0.005]
        return {"held": bool(riders), "object": riders[0] if riders else None, "rose_cm": rose,
                "tip_rose_cm": round(tip_rose * 100, 2), "closed_pct": round(closed_pct, 1), "sim_s": round(float(d.time) - t0, 2)}

    def frame(self, cam: str = "wrist") -> Image.Image:
        """The upright frame: for the wrist camera, what the real pipeline delivers after turning the raw image."""
        image = Image.fromarray(self.renderer.render(CAMERAS[cam]))
        return develop(image, self.spec.optics, self.rng) if cam == "wrist" else image

    def masks(self, cam: str = "wrist") -> dict[str, np.ndarray]:
        """Each object's (by id), the target square's and the arm's own visible pixels in the frame `frame(cam)`
        delivers, from MuJoCo's segmentation render put through the same lens. A perfect segmenter's answer: what
        SAM 3 approximates on the real arm, never pose truth."""
        seg = self.renderer.render(CAMERAS[cam], segmentation=True)
        ids, kinds = seg[..., 0], seg[..., 1]
        if cam == "wrist" and self.spec.optics.barrel_k1:
            sy, sx = barrel_map(*ids.shape, self.spec.optics.barrel_k1)
            ids, kinds = ids[sy, sx], kinds[sy, sx]
        geom = kinds == int(mujoco.mjtObj.mjOBJ_GEOM)
        out = {name: geom & np.isin(ids, o.geoms) for name, o in self.objects.items()}
        out["target"] = geom & (ids == self.target_geom) if self.target_geom >= 0 else np.zeros(ids.shape, bool)
        out["robot"] = geom & np.isin(ids, self.robot_geoms)
        return out

    def image_boxes(self, cam: str = "wrist") -> dict:
        """Where each object and the target square show in `frame(cam)`: bounding boxes in 0..1, None when out of sight."""
        return {name: mask_box(m) for name, m in self.masks(cam).items() if name != "robot"}

    def grasp_point(self) -> np.ndarray:
        """Where the arm believes its grasp point is: forward kinematics of its readings (exact without `Errors`)."""
        with self.lock:
            self.sync()
            return self._grasp_point()

    def _reading(self) -> np.ndarray:
        return self.data.qpos[self.qadr] + self.bend + self.offset

    def _grasp_point(self) -> np.ndarray:
        if not self.offset.any() and not self.compliance.any():
            return self.data.site_xpos[self.site].copy()
        self.kin.qpos[self.qadr] = self._reading()
        mujoco.mj_kinematics(self.model, self.kin)
        return self.kin.site_xpos[self.site].copy()

    def _run_until(self, t: float) -> None:
        m, d, servo = self.model, self.data, self.spec.servo
        dt = m.opt.timestep
        max_step = np.radians(servo.max_speed_dps) * dt
        alpha = dt / CURRENT_FILTER_S
        bends = bool(self.compliance.any())
        while d.time < t:
            # ctrl is where the servo drives the joint: its goal less its zero error, less the bend under load
            motor = d.ctrl[self.act] + self.bend
            motor += np.clip(self.goal - self.offset - motor, -max_step, max_step)
            if bends:
                self.bend += alpha * (self.compliance * d.actuator_force[self.act] - self.bend)
            d.ctrl[self.act] = motor - self.bend
            mujoco.mj_step(m, d)
            load = d.actuator_force[self.act] - self.damping * d.qvel[self.dadr]
            self.torque_avg += alpha * (np.abs(load) - self.torque_avg)
            for name, bodies in self._touches().items():
                if self.jaws <= bodies:
                    self.lifted[name] = max(self.lifted[name], self._bottom_m(name))

    def _bottom_m(self, name: str) -> float:
        return float(self.data.xpos[self.objects[name].body][2] - self.objects[name].size[2] / 2)

    def _touches(self) -> dict[str, set[int]]:
        """For each object, the bodies in contact with it."""
        out: dict[str, set[int]] = {name: set() for name in self.objects}
        body = self.model.geom_bodyid
        for c in self.data.contact[: self.data.ncon]:
            b1, b2 = int(body[c.geom1]), int(body[c.geom2])
            if b1 in self.of_body:
                out[self.of_body[b1]].add(b2)
            if b2 in self.of_body:
                out[self.of_body[b2]].add(b1)
        return out


class _RenderThread:
    """GL contexts belong to one thread; a context used from a second HTTP thread hangs."""

    def __init__(self, sim: Sim, size: tuple[int, int]):
        self.sim = sim
        self.size = size
        self.model = sim.model
        self.jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._serve, daemon=True, name="valet-sim-render").start()

    def render(self, camera: str, segmentation: bool = False) -> np.ndarray:
        done: queue.Queue = queue.Queue(maxsize=1)
        self.jobs.put((camera, segmentation, done))
        ok, out = done.get(timeout=10)
        if not ok:
            raise RuntimeError(f"render failed: {out}")
        return out

    def close(self) -> None:
        self.jobs.put(None)

    def _serve(self) -> None:
        w, h = self.size
        renderer = None
        while True:
            job = self.jobs.get()
            if job is None:
                if renderer is not None:
                    renderer.close()
                return
            camera, segmentation, done = job
            try:
                # made on first use, so a sim that never renders (the scripted expert) opens no GL context
                renderer = renderer or mujoco.Renderer(self.model, h, w)
                if segmentation:
                    renderer.enable_segmentation_rendering()
                with self.sim.lock:
                    self.sim.sync()
                    renderer.update_scene(self.sim.data, camera=camera)
                done.put((True, renderer.render().copy()))
            except Exception as e:
                done.put((False, f"{type(e).__name__}: {e}"))
            finally:
                if segmentation and renderer is not None:
                    renderer.disable_segmentation_rendering()


def mask_box(mask: np.ndarray) -> dict | None:
    """A mask's bounding box in 0..1 of its frame, and which frame edges it reaches; None when it is empty."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    touches = [side for side, at in (("left", x0 == 0), ("right", x1 == w - 1), ("top", y0 == 0), ("bottom", y1 == h - 1)) if at]
    return {"left": round(x0 / w, 4), "top": round(y0 / h, 4), "right": round((x1 + 1) / w, 4),
            "bottom": round((y1 + 1) / h, 4), "area": round(len(xs) / (w * h), 5), "touches": touches}


@lru_cache(maxsize=4)
def barrel_map(h: int, w: int, k1: float) -> tuple[np.ndarray, np.ndarray]:
    """For each pixel of the distorted frame, the row and column of the rendered one it shows."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (w / 2)
    scale = 1.0 + k1 * (nx * nx + ny * ny)
    return (np.clip(ny * scale * (w / 2) + h / 2, 0, h - 1).astype(int), np.clip(nx * scale * (w / 2) + w / 2, 0, w - 1).astype(int))


def develop(image: Image.Image, optics: Optics, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(image, np.float32) / 255.0
    h, w = a.shape[:2]
    if optics.barrel_k1:
        sy, sx = barrel_map(h, w, optics.barrel_k1)
        a = a[sy, sx]
    if optics.vignette:
        yy, xx = np.mgrid[0:h, 0:w]
        a = a * (1.0 - optics.vignette * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (w / 2)) ** 2))[..., None]
    a = np.clip(a * np.array(optics.gain, np.float32), 0, 1)
    if optics.noise_sd:
        a = a + rng.normal(0, optics.noise_sd, a.shape).astype(np.float32)
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(optics.blur_px)) if optics.blur_px else out


def _shift_camera(m: mujoco.MjModel, cam: int, errors: Errors) -> None:
    shift, tilt = np.asarray(errors.mount_shift_m, float), np.radians(np.asarray(errors.mount_tilt_deg, float))
    if not shift.any() and not tilt.any():
        return
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.cam_quat[cam])
    m.cam_pos[cam] += rot.reshape(3, 3) @ shift
    turn, out = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(turn, tilt / (np.linalg.norm(tilt) or 1.0), float(np.linalg.norm(tilt)))
    mujoco.mju_mulQuat(out, m.cam_quat[cam], turn)
    m.cam_quat[cam] = out


def realtime(spec: SimSpec = SimSpec()) -> Sim:
    return Sim(spec, clock=time.monotonic)


def with_box(spec: SimSpec, box: BoxSpec, target_xy: tuple[float, float] | None) -> SimSpec:
    return replace(spec, scene=replace(spec.scene, box=box, target_xy=target_xy))
