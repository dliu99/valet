"""Where a point of the wrist picture (as /frames serves it) lies on a horizontal plane.

The camera is a fit to the real wrist camera (mount, field of view, barrel distortion), posed by the arm's MuJoCo
model at the arm's joints. The fit was made on 16:9 frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import MOTORS, Kinematics

@dataclass(frozen=True)
class Camera:
    # Where the lens sits on the gripper, in the gripper body's frame.
    pos: tuple[float, float, float]
    fovy_deg: float
    quat: tuple[float, float, float, float]
    barrel_k1: float


# The real wrist camera, fitted so table features seen from seven poses land within 0.6 cm of each other
# (tools/calib.py).
REAL_CAMERA = Camera((0.00831, 0.05303, -0.03891), 46.6, (0.978327, -0.205435, -0.003679, 0.025671), 0.5722)
MIN_RAY_DOWN = 0.05
ASPECT = 16.0 / 9.0
# Where the jaw tips show in the wrist picture, as fractions of its width and height. The jaws are rigid to the camera,
# so the fixed one is always there; the moving one swings with the opening (read off pictures at 20, 35 and 50%:
# 0.674, 0.634; 0.799, 0.665; 0.923, 0.741).
FIXED_TIP_AT = (0.4374, 0.6364)
MOVING_TIP_LINE = (0.508, 0.0083, 0.563, 0.00357, 15.0, 55.0)


# How far below the point the kinematics place the fixed tip's visible end is: nothing. (Lowered by touch onto a plate
# the kinematics read 0.1 cm, and the ray through the tip in a picture from 9 cm up passes over where it touched at
# that height and no other: 1.8 cm further out and 1.2 cm to the side of the kinematics' point.)
TIP_END_BELOW_M = 0.0
# Plumb lines are drawn when the jaws point this steeply down and are no higher than this: from further off the
# lines run across half the picture and say nothing.
PLUMB_MIN_PITCH_DEG = 50.0
PLUMB_MAX_HEIGHT_M = 0.16


class Locator:
    def __init__(self, kin: Kinematics, table_z: float, camera: Camera = REAL_CAMERA, fixed_tip_at: tuple[float, ...] = (), moving_tip_line: tuple[float, ...] = ()):
        """`fixed_tip_at`, `moving_tip_line`: where the tips show in the picture (Settings.fixed_tip_at and
        moving_tip_at), for spoons; the bare jaws' when empty."""
        import mujoco

        self.fixed_tip_at = tuple(fixed_tip_at) if len(fixed_tip_at) == 2 else FIXED_TIP_AT
        self.moving_tip_line = tuple(moving_tip_line) if len(moving_tip_line) == 6 else MOVING_TIP_LINE

        from .armmodel import WRIST_CAMERA, build

        self.mujoco = mujoco
        self.kin = kin
        self.table_z = table_z
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in MOTORS]
        self.cam = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
        self.model.cam_pos[self.cam] = camera.pos
        self.model.cam_fovy[self.cam] = camera.fovy_deg
        self.model.cam_quat[self.cam] = camera.quat
        self.barrel_k1 = camera.barrel_k1

    def moving_tip_at(self, gripper_pct: float) -> tuple[float, float]:
        u0, du, v0, dv, lo, hi = self.moving_tip_line
        pct = min(max(gripper_pct, lo), hi)
        return u0 + du * pct, v0 + dv * pct

    def tips_apart(self, q_deg: np.ndarray, gripper_pct: float) -> float | None:
        """How far apart the two tips are, in metres, at an opening (from where the camera sees them at the tips' height)."""
        z = float(self.kin.pose(q_deg).xyz[2]) - TIP_END_BELOW_M
        a = self._on_plane(q_deg, *self.fixed_tip_at, ASPECT, z)
        b = self._on_plane(q_deg, *self.moving_tip_at(gripper_pct), ASPECT, z)
        return None if a is None or b is None else float(np.linalg.norm(a[:2] - b[:2]))

    def opening_for(self, q_deg: np.ndarray, width_m: float) -> dict:
        """The opening that puts the tips `width_m` apart, and the widest the picture can show (beyond it the moving tip
        is out of view and the opening is not known)."""
        lo, hi = self.moving_tip_line[4], self.moving_tip_line[5]
        widest = self.tips_apart(q_deg, hi) or 0.0
        if width_m >= widest:
            return {"pct": hi, "widest_m": round(widest, 4), "fits": False}
        a, b = lo, hi
        for _ in range(30):
            m = (a + b) / 2.0
            a, b = (m, b) if (self.tips_apart(q_deg, m) or 0.0) < width_m else (a, m)
        return {"pct": round((a + b) / 2.0, 1), "widest_m": round(widest, 4), "fits": True}

    def ray(self, q_deg: np.ndarray, u: float, v: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        x, y = (u - 0.5) * 2.0 * aspect, (v - 0.5) * 2.0
        nx, ny = x / aspect, y / aspect
        k = 1.0 + self.barrel_k1 * (nx * nx + ny * ny)
        x, y = x * k, y * k
        self.data.qpos[self.qadr] = np.radians(q_deg)
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_camlight(self.model, self.data)
        f = 1.0 / math.tan(math.radians(self.model.cam_fovy[self.cam]) / 2.0)
        rot = self.data.cam_xmat[self.cam].reshape(3, 3)
        d = rot @ np.array([x / f, -y / f, -1.0])
        return self.data.cam_xpos[self.cam].copy(), d / np.linalg.norm(d)

    def place(self, p: np.ndarray) -> dict:
        rel = p[:2] - self.kin.pan_axis_xy
        f0, f90 = self.kin.forward(0.0), self.kin.forward(90.0)
        return {"pan_deg": round(math.degrees(math.atan2(float(rel @ f90), float(rel @ f0))), 2), "reach_m": round(float(np.linalg.norm(rel)), 4),
                "height_m": round(float(p[2]) - self.table_z, 4)}

    def _on_plane(self, q_deg: np.ndarray, u: float, v: float, aspect: float, z: float) -> np.ndarray | None:
        origin, d = self.ray(q_deg, u, v, aspect)
        if d[2] > -MIN_RAY_DOWN or origin[2] <= z:
            return None
        return origin + d * (z - origin[2]) / d[2]

    def pixel(self, q_deg: np.ndarray, p: np.ndarray, aspect: float) -> tuple[float, float] | None:
        """Where a point of the world shows in the wrist picture, as fractions of its width and height: ray() backwards."""
        self.data.qpos[self.qadr] = np.radians(q_deg)
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_camlight(self.model, self.data)
        c = self.data.cam_xmat[self.cam].reshape(3, 3).T @ (np.asarray(p, float) - self.data.cam_xpos[self.cam])
        if c[2] > -1e-6:
            return None
        f = 1.0 / math.tan(math.radians(self.model.cam_fovy[self.cam]) / 2.0)
        xd, yd = f * c[0] / -c[2], -f * c[1] / -c[2]
        x, y = xd, yd
        for _ in range(10):
            k = 1.0 + self.barrel_k1 * ((x / aspect) ** 2 + (y / aspect) ** 2)
            x, y = xd / k, yd / k
        return 0.5 + x / (2.0 * aspect), 0.5 + y / 2.0

    def plumb(self, q_deg: np.ndarray, ring_m: float = 0.0, aspect: float = ASPECT) -> list[dict]:
        """The line straight down from each jaw tip to the desk, as it shows in the wrist picture: where the tip is, and
        where it will be at each centimetre above the desk on the way down (`ticks`: [cm above the desk, u, v], 0 the
        desk), and where it passes `ring_m` above the desk (`ring`: the top of the thing it is coming down on). The
        camera looks at the tips from about 30 degrees off the vertical, so a tip 5 cm up covers a spot 3 cm from the
        one it will land on: without these lines the picture misleads."""
        # Spoons are not known well enough to draw where they land (their tips were measured to a centimetre, and the
        # wooden one leaves the picture at a bagel's opening): rings beside a bagel while the spoons came down on it
        # were worse than none.
        if self.kin.tool_m > 0:
            return []
        pose = self.kin.pose(q_deg)
        z_tip = float(pose.xyz[2]) - TIP_END_BELOW_M
        if pose.pitch_deg < PLUMB_MIN_PITCH_DEG or z_tip - self.table_z > PLUMB_MAX_HEIGHT_M or z_tip - self.table_z < 0.012:
            return []
        pct = float(q_deg[MOTORS.index("gripper")])
        lo, hi = self.moving_tip_line[4], self.moving_tip_line[5]
        tips = [("fixed", self.fixed_tip_at)] + ([("moving", self.moving_tip_at(pct))] if lo <= pct <= hi else [])
        out = []
        for jaw, (u, v) in tips:
            tip = self._on_plane(q_deg, u, v, ASPECT, z_tip)
            if tip is None:
                continue
            ticks = []
            for cm in range(0, int((z_tip - self.table_z) * 100) + 1):
                at = self.pixel(q_deg, np.array([tip[0], tip[1], self.table_z + cm / 100.0]), aspect)
                if at is not None:
                    ticks.append([cm, round(at[0], 4), round(at[1], 4)])
            ring = self.pixel(q_deg, np.array([tip[0], tip[1], self.table_z + min(max(ring_m, 0.0), z_tip - self.table_z)]), aspect)
            out.append({"jaw": jaw, "tip": [u, v], "ticks": ticks, "ring": None if ring is None else [round(ring[0], 4), round(ring[1], 4)]})
        return out

    def locate(self, q_deg: np.ndarray, u: float, v: float, aspect: float, height_m: float) -> dict:
        p = self._on_plane(q_deg, u, v, aspect, self.table_z + height_m)
        if p is None:
            return {"hit": False, "why": "that point of the image does not look down onto the plane"}
        return {"hit": True, "xyz_m": [round(float(c), 4) for c in p], **self.place(p), "height_m": round(height_m, 4)}

    def aim(self, q_seen: np.ndarray, q_now: np.ndarray, u: float, v: float, aspect: float, top_m: float, under: str = "fixed jaw") -> dict:
        """Where to send the grasp point so that the fixed jaw's tip (or, with `under` "middle", the point midway
        between the two tips), as the camera sees it, comes over a spot picked in a picture: the point at (u, v) of the
        frame taken at `q_seen`, lying `top_m` above the desk. The move is the difference between where the camera
        places that spot and where it places the tip now, so what the camera model gets wrong about both cancels
        (placed on its own, the tip reads 1.5 cm further out than the kinematics have it, the same at every height
        tried)."""
        target = self.locate(q_seen, u, v, aspect, top_m)
        if not target["hit"]:
            return target
        pose = self.kin.pose(q_now)
        tu, tv = self.fixed_tip_at
        if under == "middle":
            mu, mv = self.moving_tip_at(float(q_now[MOTORS.index("gripper")]))
            tu, tv = (tu + mu) / 2.0, (tv + mv) / 2.0
        tip = self._on_plane(q_now, tu, tv, ASPECT, float(pose.xyz[2]) - TIP_END_BELOW_M)
        if tip is None:
            return {"hit": False, "why": "the camera is not looking down at the jaw tips in this pose"}
        seen = self.place(tip)
        return {"hit": True, "pan_deg": round(pose.pan_deg + target["pan_deg"] - seen["pan_deg"], 2),
                "reach_m": round(pose.reach_m + target["reach_m"] - seen["reach_m"], 4),
                "spot": {k: target[k] for k in ("pan_deg", "reach_m", "height_m")}}
