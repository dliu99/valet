"""The primitive API of api.md on the real SO-101, through armd, so programs written and debugged in simulation run on
the arm unchanged.

- Motion goes through armd's POST /act (armd owns the servo bus). Joint goals come from armd's kinematics (the same
  URDF as the sim) with the sim's grasp point: between the jaws, (0.012, 0, -0.085) m in the gripper link.
- Frames are armd's upright wrist frames at 640 x 360, as in the sim.
- The geometry helpers use armd's fitted real camera model (src/valet/armd/locate.py) in this process.
- World frame as in api.md: origin at the arm's base on the table, x forward, y to the arm's left, z up, table z = 0.

Every call is traced to runs/aspire/<time>/: trace.jsonl and the wrist frame after each move and localize.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from valet.armd.kinematics import ARM, MOTORS, Kinematics, Unreachable
from valet.armd.locate import REAL_CAMERA, Locator

from . import perceive

W, H = 640, 360
# The sim's grasp site, (0.012, 0, -0.085) in gripper_link, in gripper_frame_link (armd's tip): the fixed joint between
# them is at (-0.0079, -0.000218, -0.0981) turned half a turn about y.
GRASP_IN_TIP = np.array([-0.0199, 0.000218, -0.0131, 1.0])
# The wrist camera lags the arm: a frame taken right after a move shows where it was.
SETTLE_S = 0.8


class EpisodeLimit(BaseException):
    """A program ran past its call, perception or time allowance. BaseException so `except Exception` cannot hide it."""


def _r(v, nd=4):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, nd) for x in v]
    if isinstance(v, dict):
        return {k: _r(x, nd) for k, x in v.items()}
    if isinstance(v, (float, np.floating)):
        return round(float(v), nd)
    return v


class RealRobot:
    def __init__(self, armd_url: str, table_z: float, backend: str, out: Path, limit: dict[str, float],
                 calls: int = 60, localize: int = 10, wall_s: float = 300.0):
        self._url = armd_url.rstrip("/")
        self._table_z = table_z
        self._backend = backend
        self._out = out
        self._limit = limit
        self._max_calls, self._max_localize, self._wall_s = calls, localize, wall_s
        self._kin = Kinematics()
        self._loc = Locator(self._kin, table_z, REAL_CAMERA)
        self._n_calls = self._n_localize = 0
        self._t0 = time.monotonic()
        self._moved = 0.0
        out.mkdir(parents=True, exist_ok=True)
        self._trace = open(out / "trace.jsonl", "a")
        self._save(self._frame()[1], "c00_before.jpg")

    # ---- armd --------------------------------------------------------------------------------------------------

    def _http(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict:
        req = urllib.request.Request(self._url + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            d = json.loads(e.read() or b"{}")
            return {"http_error": e.code, **d}

    def _state(self) -> dict:
        return self._http("GET", "/state")

    def _q(self, joints: dict | None = None) -> np.ndarray:
        j = joints if joints is not None else self._state()["joints"]
        return np.array([float(j[m]) for m in MOTORS])

    def _frame(self) -> tuple[np.ndarray, Image.Image]:
        wait = self._moved + SETTLE_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        d = self._http("POST", "/frames", {"cams": ["wrist"], "max_side": W})
        f = d.get("frames", {}).get("wrist")
        if not f:
            raise RuntimeError(f"no wrist frame: {d.get('missing')}")
        img = Image.open(io.BytesIO(base64.b64decode(f["data_b64"]))).convert("RGB")
        if img.size != (W, H):
            img = img.resize((W, H))
        return np.asarray(img), img

    def _grasp(self, q: np.ndarray) -> np.ndarray:
        p = (self._kin.tip(q) @ GRASP_IN_TIP)[:3]
        return np.array([p[0], p[1], p[2] - self._table_z])

    def _spot(self, p: np.ndarray) -> tuple[float, float]:
        rel = p[:2] - self._kin.pan_axis_xy
        f0, f90 = self._kin.forward(0.0), self._kin.forward(90.0)
        return math.degrees(math.atan2(float(rel @ f90), float(rel @ f0))), float(np.linalg.norm(rel))

    # ---- tracing -----------------------------------------------------------------------------------------------

    def _save(self, image: Image.Image, name: str) -> str:
        image.save(self._out / name, "JPEG", quality=82)
        return name

    def _call(self, name: str, inputs: dict, run, show=lambda r: r):
        self._n_calls += 1
        if self._n_calls > self._max_calls:
            raise EpisodeLimit(f"more than {self._max_calls} primitive calls")
        if time.monotonic() - self._t0 > self._wall_s:
            raise EpisodeLimit(f"past {self._wall_s:.0f} s")
        t = time.monotonic()
        out = run()
        self._trace.write(json.dumps({"n": self._n_calls, "call": name, "in": _r(inputs), "out": _r(show(out)), "ms": round((time.monotonic() - t) * 1000)}) + "\n")
        self._trace.flush()
        return out

    # ---- primitives (api.md) -----------------------------------------------------------------------------------

    def log(self, s: str) -> None:
        self._trace.write(json.dumps({"log": str(s)}) + "\n")
        self._trace.flush()
        print("  log:", s)

    def observe(self) -> dict:
        def run():
            s = self._state()
            raw, _ = self._frame()
            q = self._q(s["joints"])
            return {"t": round(time.monotonic() - self._t0, 2), "joints": {m: s["joints"][m] for m in MOTORS}, "gripper": s["gripper_pct"],
                    "amps": s["amps"], "grasp_point": _r(self._grasp(q).tolist()), "pitch_deg": s["pitch_deg"], "frames": {"wrist": raw.copy()}}
        return self._call("observe", {}, run, lambda r: {k: v for k, v in r.items() if k != "frames"})

    def localize(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must describe what to find")

        def run():
            self._n_localize += 1
            if self._n_localize > self._max_localize:
                raise EpisodeLimit(f"more than {self._max_localize} localize calls")
            raw, image = self._frame()
            joints = self._state()["joints"]
            f = perceive.locate(image, text, hashlib.sha256(raw.tobytes()).hexdigest()[:24], self._backend)
            out = {"found": f.found, "bbox": None, "center_px": None, "table_xy": None, "confidence": f.confidence,
                   "camera": "wrist", "joints": _r({m: joints[m] for m in MOTORS}, 2)}
            shown = image.copy()
            if f.bbox is not None:
                l, t, r, b = f.bbox
                c = ((l + r) / 2, (t + b) / 2)
                hit = self.pixel_to_world(list(c), 0.0, out["joints"])
                out.update(bbox=_r([l, t, r, b], 1), center_px=_r(c, 1), table_xy=None if hit is None else _r(hit[:2]))
                ImageDraw.Draw(shown).rectangle([l, t, r, b], outline=(255, 0, 0), width=2)
            out["frame"] = self._save(shown, f"c{self._n_calls:02d}_localize.jpg")
            return out
        return self._call("localize", {"text": text}, run)

    def move_to_pose(self, xyz, pitch_deg: float, roll_deg: float = -90.0, timeout_s: float = 4.0) -> dict:
        target = np.array([float(v) for v in xyz])
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("xyz is three finite numbers in metres")

        def run():
            q0 = self._q()
            # Solve for armd's tip so that the sim's grasp point lands on the target: the offset turns with the jaws.
            solved = self._solve(target, float(pitch_deg), float(roll_deg), q0)
            if solved is None:
                return {"status": "unreachable", "why": "no joints reach that pose", "grasp_point": _r(self._grasp(q0).tolist()), "pitch_deg": None, "error_m": None, "goal_joints": None}
            q, tip = solved
            pan, reach = self._spot(tip)
            r = self._http("POST", "/act", {"motion": {"kind": "to", "pan_deg": pan, "reach_m": reach, "height_m": float(tip[2]), "pitch_deg": float(pitch_deg),
                                                         "roll_deg": float(roll_deg), "stop_on_contact": True}}, timeout=timeout_s + 30)
            self._moved = time.monotonic()
            if r.get("http_error"):
                status = "unreachable" if r["http_error"] == 422 else "stopped"
                return {"status": status, "why": r.get("error"), "grasp_point": _r(self._grasp(q0).tolist()), "pitch_deg": None, "error_m": None, "goal_joints": _r(q[:5].tolist(), 2)}
            if "after" not in r:
                return {"status": "stopped", "why": str(r.get("error")), "grasp_point": _r(self._grasp(self._q()).tolist()), "pitch_deg": None, "error_m": None, "goal_joints": _r(q[:5].tolist(), 2)}
            after = self._q(r["after"]["joints"])
            g = self._grasp(after)
            return {"status": "reached" if r.get("ok") else "stopped", "grasp_point": _r(g.tolist()), "pitch_deg": r["after"]["pitch_deg"],
                    "error_m": round(float(np.linalg.norm(target - g)), 4), "goal_joints": _r(q[:5].tolist(), 2), **({"why": r["stopped"]} if r.get("stopped") else {})}

        out = self._call("move_to_pose", {"xyz": target.tolist(), "pitch_deg": pitch_deg, "roll_deg": roll_deg}, run)
        if out["status"] != "unreachable":
            self._save(self._frame()[1], f"c{self._n_calls:02d}_move.jpg")
        return out

    def set_gripper(self, pct: float, timeout_s: float = 3.0) -> dict:
        pct = float(pct)

        def run():
            closing = pct <= 5
            r = self._http("POST", "/act", {"motion": {"kind": "grip", "to": "close"} if closing else {"kind": "grip", "to": "open", "pct": min(100.0, pct)}})
            self._moved = time.monotonic()
            after = r.get("after") or self._state()
            if "gripper_pct" not in after:
                return {"status": "error", "why": str(r.get("error") or after.get("error")), "gripper": None, "amps": None}
            stalled = closing and after.get("grip") in ("holding", "jammed")
            return {"status": "stalled" if stalled else "reached" if r.get("ok") else "timeout", "gripper": after["gripper_pct"], "amps": after["amps"]["gripper"]}
        out = self._call("set_gripper", {"pct": pct}, run)
        self._save(self._frame()[1], f"c{self._n_calls:02d}_grip.jpg")
        return out

    # ---- geometry helpers (not traced) -------------------------------------------------------------------------

    def _joints_q(self, joints) -> np.ndarray:
        return self._q(joints if isinstance(joints, dict) else None) if joints is None or isinstance(joints, dict) else np.asarray(joints, float)

    def pixel_to_world(self, px, z: float, joints=None):
        hit = self._loc.locate(self._joints_q(joints), float(px[0]) / W, float(px[1]) / H, W / H, float(z))
        if not hit.get("hit"):
            return None
        x, y, zz = hit["xyz_m"]
        return [x, y, zz - self._table_z]

    def camera_ray(self, px, joints=None) -> dict:
        o, d = self._loc.ray(self._joints_q(joints), float(px[0]) / W, float(px[1]) / H, W / H)
        return {"origin": [float(o[0]), float(o[1]), float(o[2]) - self._table_z], "direction": [float(c) for c in d]}

    def world_to_pixel(self, xyz, joints=None):
        """The pixel whose ray passes through xyz, found by Newton steps on where the ray meets xyz's plane."""
        q, p = self._joints_q(joints), np.array(xyz, float)
        uv = np.array([0.5, 0.5])

        def at(uv):
            hit = self._loc.locate(q, float(uv[0]), float(uv[1]), W / H, float(p[2]))
            return None if not hit.get("hit") else np.array(hit["xyz_m"][:2])
        for _ in range(20):
            f = at(uv)
            if f is None:
                return None
            e = p[:2] - f
            if np.linalg.norm(e) < 1e-4:
                break
            jac = np.stack([(at(uv + np.eye(2)[i] * 1e-3) - f) / 1e-3 for i in range(2)], axis=1)
            uv = uv + np.linalg.solve(jac, e)
        if not (0 <= uv[0] <= 1 and 0 <= uv[1] <= 1):
            return None
        return [float(uv[0] * W), float(uv[1] * H)]

    def can_reach(self, xyz, pitch_deg: float, roll_deg: float = -90.0) -> bool:
        """Whether move_to_pose could put the grasp point at xyz with this pitch and roll. Does not move the arm."""
        return self._solve(np.array([float(v) for v in xyz]), float(pitch_deg), float(roll_deg), self._q()) is not None

    def _solve(self, target: np.ndarray, pitch_deg: float, roll_deg: float, q0: np.ndarray):
        """Joints that put the sim's grasp point on target, and armd's tip there; None when out of reach."""
        tip, q = target.copy(), q0.copy()
        for _ in range(5):
            pan, reach = self._spot(tip)
            try:
                q[:5] = self._kin.solve(pan, reach, tip[2] + self._table_z, pitch_deg, roll_deg, q0, self._limit)
            except Unreachable:
                return None
            err = target - self._grasp(q)
            if np.linalg.norm(err) < 5e-4:
                break
            tip = tip + err
        return q, tip

    def close(self) -> None:
        self._trace.close()


def joint_limits() -> dict[str, float]:
    """Half each joint's calibrated travel less 3°, as armd keeps goals (src/valet/hardware/direct.py)."""
    path = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/valet_follower.json"
    cal = json.loads(path.read_text())
    return {m: (cal[m]["range_max"] - cal[m]["range_min"]) / 2 * 360 / 4095 - 3.0 for m in ARM}
