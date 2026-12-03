"""armd's MuJoCo backend: the Servos and Cameras armd drives, backed by physics instead of the serial bus.

Joint values are LeRobot calibrated degrees, as on the real arm; the Menagerie model takes them as radians.
The gripper's 0-100 is taken as degrees too, which spans the model's jaw range."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from .frames import Capture, NoFrame
from .guard import Clock
from .kinematics import ARM, MOTORS, Kinematics
from .simscene import BOXES, FOODS, PARKED_XY, SIDE_CAMERA, WRIST_CAMERA, BoxSpec, SceneSpec, box_name, build, mujoco
from .simtask import CATEGORIES, Episode, Polar, episode, sandwich_score, score

START_JOINTS = (0.0, -27.2, -1.0, 88.2, -90.0, 60.0)
AMPS_PER_NM = 0.9
IDLE_AMPS = 0.08
SUPPLY_V = 5.4
MAX_CATCH_UP_S = 2.0
CURRENT_FILTER_S = 0.08
RENDER_SIZE = (640, 360)
RENDER_TIMEOUT_S = 5.0
TRACK_EVERY_STEPS = 10


@dataclass(frozen=True)
class Optics:
    """What the real camera does to light that MuJoCo's rasterizer does not."""

    turn_raw_deg: float = 180.0
    barrel_k1: float = -0.205
    gain: tuple[float, float, float] = (0.96, 0.98, 1.03)
    gamma: float = 1.0
    blur_px: float = 0.6
    noise_sd: float = 0.012
    vignette: float = 0.15


@dataclass(frozen=True)
class ServoModel:
    """Menagerie's kp 998 tracks within 0.03° but spikes 1.6 A on every 30 Hz goal step; the real arm read
    0.1-0.25 A while moving, which kp near 80 reproduces."""

    kp: float = 80.0
    kv: float = 1.5


@dataclass(frozen=True)
class SimSpec:
    scene: SceneSpec = field(default_factory=SceneSpec)
    optics: Optics = field(default_factory=Optics)
    servo: ServoModel = field(default_factory=ServoModel)
    start_joints: tuple[float, ...] = START_JOINTS


class SimWorld:
    """One MjModel and MjData behind one lock; physics catches up to the clock on every touch. The model is built
    once with BOXES boxes and the target square; an episode moves, resizes and recolours them."""

    def __init__(self, spec: SimSpec, clock: Clock, kin: Kinematics, episode: Episode):
        self.spec = spec
        self.clock = clock
        self.polar = Polar(kin)
        self.lock = threading.RLock()
        m = self.model = build(spec.scene)
        self.data = mujoco.MjData(m)
        jid = {j: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in MOTORS}
        self.qadr = np.array([m.jnt_qposadr[jid[j]] for j in MOTORS])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in MOTORS])
        self.box_body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, box_name(i)) for i in range(BOXES)]
        self.box_geom = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, box_name(i)) for i in range(BOXES)]
        self.box_qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, box_name(i))] for i in range(BOXES)]
        self.target_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target")
        self.food_mat = {f: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, f) for f in FOODS}
        for a in self.act:
            m.actuator_gainprm[a, 0] = spec.servo.kp
            m.actuator_biasprm[a, 1:3] = [-spec.servo.kp, -spec.servo.kv]
        self.jaw_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "moving_jaw_so101_v1")}
        self.hand_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n): n for n in ("gripper", "moving_jaw_so101_v1", "camera_mount")}
        self.tip_geoms = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{k}_jaw_sph_tip1") for k in ("fixed", "moving")}
        self.reset(episode)

    def reset(self, ep: Episode) -> None:
        m, d, tz = self.model, self.data, self.spec.scene.table_z
        with self.lock:
            mujoco.mj_resetData(m, d)
            for i in range(BOXES):
                b = ep.boxes[i] if i < len(ep.boxes) else BoxSpec(x=PARKED_XY[0] + 0.2 * i, y=PARKED_XY[1])
                g = self.box_geom[i]
                m.geom_size[g] = [b.w / 2, b.d / 2, b.h / 2]
                m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
                m.geom_aabb[g] = [0, 0, 0, *m.geom_size[g]]
                m.geom_rgba[g] = (1, 1, 1, 1) if b.food else b.rgba
                m.geom_matid[g] = self.food_mat[b.food] if b.food else -1
                m.geom_friction[g][0] = b.friction
                body = self.box_body[i]
                m.body_mass[body] = b.mass_kg
                m.body_inertia[body] = [b.mass_kg / 12 * (b.d ** 2 + b.h ** 2), b.mass_kg / 12 * (b.w ** 2 + b.h ** 2), b.mass_kg / 12 * (b.w ** 2 + b.d ** 2)]
                yaw = np.radians(b.yaw_deg)
                d.qpos[self.box_qadr[i]:self.box_qadr[i] + 7] = [b.x, b.y, tz + b.h / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            half = ep.target_size_m / 2
            m.geom_size[self.target_geom] = [half, half, 0.0005]
            m.geom_rbound[self.target_geom] = float(np.linalg.norm(m.geom_size[self.target_geom]))
            m.geom_aabb[self.target_geom] = [0, 0, 0, half, half, 0.0005]
            m.geom_pos[self.target_geom][:2] = ep.target_xy
            q = np.radians(self.spec.start_joints)
            d.qpos[self.qadr] = q
            d.ctrl[self.act] = q
            m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
            mujoco.mj_forward(m, d)
            self.episode = ep
            self.torque_avg = np.zeros(len(MOTORS))
            self.lifted_m = np.zeros(BOXES)
            self.grasped = np.zeros(BOXES, bool)
            self._t0 = self.clock.now()

    def advance(self) -> None:
        with self.lock:
            behind = self.clock.now() - self._t0 - self.data.time
            if behind > MAX_CATCH_UP_S:
                self._t0 += behind - MAX_CATCH_UP_S
            alpha = self.model.opt.timestep / CURRENT_FILTER_S
            k = 0
            while self.data.time < self.clock.now() - self._t0:
                mujoco.mj_step(self.model, self.data)
                self.torque_avg += alpha * (np.abs(self.data.actuator_force[self.act]) - self.torque_avg)
                k += 1
                if k % TRACK_EVERY_STEPS == 0:
                    self._track()
            if k:
                self._track()

    def _track(self) -> None:
        touches = self.touches()
        for i in range(len(self.episode.boxes)):
            if self.jaw_bodies <= touches[i]:
                self.grasped[i] = True
                self.lifted_m[i] = max(self.lifted_m[i], self._bottom_m(i))

    def _bottom_m(self, i: int) -> float:
        return float(self.data.xpos[self.box_body[i]][2] - self.spec.scene.table_z - self.model.geom_size[self.box_geom[i]][2])

    def touches(self) -> list[set[int]]:
        """For each box, the bodies in contact with it."""
        out: list[set[int]] = [set() for _ in range(BOXES)]
        index = {g: i for i, g in enumerate(self.box_geom)}
        for c in self.data.contact[: self.data.ncon]:
            for mine, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if mine in index:
                    out[index[mine]].add(int(self.model.geom_bodyid[other]))
        return out

    def hand_contacts(self, i: int) -> list[dict]:
        """Where the gripper touches box i: which body and geom, the point's height above the box's bottom and its
        offset from the box's centre in the table plane, and how hard it presses (N)."""
        d, m, out = self.data, self.model, []
        g_box, body = self.box_geom[i], self.box_body[i]
        bottom = d.xpos[body][2] - m.geom_size[g_box][2]
        force = np.zeros(6)
        for k, c in enumerate(d.contact[: d.ncon]):
            other = c.geom2 if c.geom1 == g_box else c.geom1 if c.geom2 == g_box else -1
            if other < 0 or int(m.geom_bodyid[other]) not in self.hand_bodies:
                continue
            mujoco.mj_contactForce(m, d, k, force)
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or f"mesh{other}"
            out.append({"body": self.hand_bodies[int(m.geom_bodyid[other])], "geom": name,
                        "up_cm": round(float(c.pos[2] - bottom) * 100, 2),
                        "dx_cm": round(float(c.pos[0] - d.xpos[body][0]) * 100, 2), "dy_cm": round(float(c.pos[1] - d.xpos[body][1]) * 100, 2),
                        "n": round(float(abs(force[0])), 2)})
        return out

    def truth(self) -> dict:
        """What only a simulator knows: for scoring, never for a policy to act on."""
        with self.lock:
            self.advance()
            ep, d, tz = self.episode, self.data, self.spec.scene.table_z
            touches = self.touches()
            objects = []
            for i, name in enumerate(ep.names):
                p = d.xpos[self.box_body[i]]
                up = d.xmat[self.box_body[i]].reshape(3, 3)[:, 2]
                pan, reach = self.polar.of(float(p[0]), float(p[1]))
                w, dd, h = (2 * self.model.geom_size[self.box_geom[i]]).tolist()
                objects.append({
                    "name": name, "x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "z": round(float(p[2]), 4),
                    "pan_deg": round(pan, 2), "reach_m": round(reach, 4), "w": round(w, 4), "d": round(dd, 4), "h": round(h, 4),
                    "tilt_deg": round(float(np.degrees(np.arccos(np.clip(abs(up[2]), 0, 1)))), 1),
                    "yaw_to_arm_deg": round(float((np.degrees(np.arctan2(d.xmat[self.box_body[i]][3], d.xmat[self.box_body[i]][0]) - np.degrees(self.polar.fwd0)) + pan + 45) % 90 - 45), 1),
                    "touching_jaws": bool(self.jaw_bodies & touches[i]),
                    "held": bool(self.jaw_bodies <= touches[i] and self._bottom_m(i) > 0.003),
                    "grasped": bool(self.grasped[i]), "lifted_m": round(float(self.lifted_m[i]), 4),
                    "contacts": self.hand_contacts(i),
                })
        pan, reach = self.polar.of(*ep.target_xy)
        target = {**ep.as_json()["target"], "pan_deg": round(pan, 2), "reach_m": round(reach, 4)}
        tips = {}
        for k, g in self.tip_geoms.items():
            p = d.geom_xpos[g]
            pan, reach = self.polar.of(float(p[0]), float(p[1]))
            tips[k] = {"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "z": round(float(p[2] - tz), 4), "pan_deg": round(pan, 2), "reach_m": round(reach, 4)}
        return {**ep.as_json(), "target": target, "t": round(float(d.time), 2), "objects": objects, "tips": tips,
                "score": sandwich_score(objects, tz) if ep.category == "sandwich" else score(ep, objects[0], tz)}


class SimArm:
    def __init__(self, world: SimWorld, kin: Kinematics):
        self.world = world
        self.kin = kin
        rng = np.degrees(world.model.jnt_range[[mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_JOINT, m) for m in ARM]])
        self.limit = {m: float(min(-lo, hi)) for m, (lo, hi) in zip(ARM, rng)}

    def q(self) -> np.ndarray:
        with self.world.lock:
            self.world.advance()
            return np.degrees(self.world.data.qpos[self.world.qadr])

    def amps(self) -> np.ndarray:
        with self.world.lock:
            self.world.advance()
            if not self.torque_enabled():
                return np.zeros(len(MOTORS))
            return IDLE_AMPS + AMPS_PER_NM * self.world.torque_avg

    def voltage(self) -> np.ndarray:
        return np.full(len(MOTORS), SUPPLY_V)

    def write_goals(self, goals: dict[str, float]) -> None:
        w = self.world
        with w.lock:
            w.advance()
            for m, v in goals.items():
                i = w.act[MOTORS.index(m)]
                lo, hi = w.model.actuator_ctrlrange[i]
                w.data.ctrl[i] = float(np.clip(np.radians(v), lo, hi))

    def hold(self) -> None:
        w = self.world
        with w.lock:
            w.advance()
            w.data.ctrl[w.act] = w.data.qpos[w.qadr]
            w.model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)

    def relax(self) -> None:
        with self.world.lock:
            self.world.advance()
            self.world.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)

    def torque_enabled(self) -> bool:
        return not (self.world.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION))


class SimCameras:
    """Renders on one thread of its own: a GL context made current on one HTTP request thread hangs on the next."""

    def __init__(self, world: SimWorld, size: tuple[int, int] = RENDER_SIZE, seed: int = 0):
        self.world = world
        self.size = size
        self.rng = np.random.default_rng(seed)
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._serve, daemon=True, name="sim-render").start()

    def capture(self, cam: str) -> Capture:
        names = {"wrist": WRIST_CAMERA, "side": SIDE_CAMERA}
        if cam not in names:
            raise NoFrame(f"the sim has no camera {cam!r}")
        image = Image.fromarray(self.render(names[cam]))
        if cam == "wrist":
            image = develop(image, self.world.spec.optics, self.rng)
        return Capture(image, time.time())

    def render(self, camera: str, segmentation: bool = False) -> np.ndarray:
        done: queue.Queue = queue.Queue(maxsize=1)
        self._jobs.put((camera, segmentation, done))
        ok, out = done.get(timeout=RENDER_TIMEOUT_S)
        if not ok:
            raise NoFrame(f"render failed: {out}")
        return out

    def _serve(self) -> None:
        w, h = self.size
        renderer = mujoco.Renderer(self.world.model, h, w)
        while True:
            camera, segmentation, done = self._jobs.get()
            try:
                if segmentation:
                    renderer.enable_segmentation_rendering()
                with self.world.lock:
                    self.world.advance()
                    renderer.update_scene(self.world.data, camera=camera)
                pixels = renderer.render().copy()
                done.put((True, pixels))
            except Exception as e:
                done.put((False, f"{type(e).__name__}: {e}"))
            finally:
                if segmentation:
                    renderer.disable_segmentation_rendering()


def develop(image: Image.Image, optics: Optics, rng: np.random.Generator) -> Image.Image:
    """Turn a clean upright-as-rendered wrist image into what the real camera sends: barrel distortion,
    colour, blur, noise, vignette, then the raw mounting turn that armd's upright step undoes."""
    a = np.asarray(image, np.float32) / 255.0
    h, w = a.shape[:2]
    if optics.barrel_k1:
        a = _barrel(a, optics.barrel_k1)
    if optics.vignette:
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (w / 2)) ** 2
        a = a * (1.0 - optics.vignette * r2)[..., None]
    a = np.clip(a * np.array(optics.gain, np.float32), 0, 1) ** optics.gamma
    if optics.noise_sd:
        a = a + rng.normal(0, optics.noise_sd, a.shape).astype(np.float32)
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if optics.blur_px:
        out = out.filter(ImageFilter.GaussianBlur(optics.blur_px))
    if optics.turn_raw_deg:
        out = out.rotate(optics.turn_raw_deg)
    return out


def _barrel(a: np.ndarray, k1: float) -> np.ndarray:
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (w / 2)
    scale = 1.0 + k1 * (nx * nx + ny * ny)
    sx = np.clip(nx * scale * (w / 2) + w / 2, 0, w - 1).astype(np.int32)
    sy = np.clip(ny * scale * (w / 2) + h / 2, 0, h - 1).astype(np.int32)
    return a[sy, sx]


def open_world(spec: SimSpec, clock: Clock, kin: Kinematics, category: str = CATEGORIES[0], seed: int = 0) -> tuple[SimWorld, SimArm, SimCameras]:
    world = SimWorld(spec, clock, kin, episode(category, seed, Polar(kin)))
    return world, SimArm(world, kin), SimCameras(world)

