"""An upright box fitted to an object's mask in one wrist frame, so the arm measures what it sees in code.

The camera's pose comes from the joints, so a square-based box standing on the table has five unknowns: where it
stands (x, y), how its faces are turned, its side and its height. The fit is the box whose outline, projected through
Locator's camera model, best overlaps the mask (soft IoU, Nelder-Mead from three turns): the silhouette fit of PR #12,
in numpy. A flat thing on the table (a mat, a square) fits as a box of next to no height. A round or tall object fits
worse; callers trust a fit by its `iou`."""

from __future__ import annotations

import math

import numpy as np

from .frames import wrist_upright_turn_deg
from .kinematics import MOTORS

SIDE_M = (0.015, 0.12)
HEIGHT_M = (0.0, 0.25)
EDGE_SAMPLES = 6  # points along each edge, so the lens's bent edges are followed
MARGIN_PX = 24
STRIDE = 2  # every other pixel each way: a quarter of the work, still within a few millimetres
MIN_PIXELS = 40
TURNS = (-30.0, 0.0, 30.0)
STEPS = np.diag([0.01, 0.01, 15.0, 0.006, 0.015])
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) / 2
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


class Camera:
    """The wrist camera at given joints, as Locator models it: world points to pixels of the upright frame."""

    def __init__(self, locator, q_deg: np.ndarray, size: tuple[int, int]):
        mj, m, d = locator.mujoco, locator.model, locator.data
        d.qpos[locator.qadr] = np.radians(q_deg[: len(locator.qadr)])
        mj.mj_kinematics(m, d)
        mj.mj_camlight(m, d)
        self.pos = d.cam_xpos[locator.cam].copy()
        self.rot = d.cam_xmat[locator.cam].reshape(3, 3).copy()
        self.f = 1.0 / math.tan(math.radians(float(m.cam_fovy[locator.cam])) / 2.0)
        self.k1 = locator.barrel_k1
        self.w, self.h = size
        self.aspect = self.w / self.h
        a = math.radians(wrist_upright_turn_deg(float(q_deg[MOTORS.index("wrist_roll")])) + 180.0)
        self.cos, self.sin = math.cos(a), math.sin(a)

    def pixels(self, p: np.ndarray) -> np.ndarray | None:
        """Locator.ray backwards: None when a point is behind the lens."""
        c = (p - self.pos) @ self.rot
        s = -c[:, 2]
        if (s <= 1e-4).any():
            return None
        x, y = self.f * c[:, 0] / s, -self.f * c[:, 1] / s
        rk = np.hypot(x, y) / self.aspect
        r = rk.copy()
        for _ in range(6):
            r -= (r * (1 + self.k1 * r * r) - rk) / (1 + 3 * self.k1 * r * r)
        scale = np.where(rk > 1e-9, r / np.maximum(rk, 1e-9), 1.0)
        x, y = x * scale, y * scale
        u = (x * self.cos + y * self.sin) / (2 * self.aspect) + 0.5
        v = (-x * self.sin + y * self.cos) / 2 + 0.5
        return np.stack([u * self.w, v * self.h], axis=1)


def box_points(x: float, y: float, turn_deg: float, side: float, h: float) -> np.ndarray:
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    base = CORNERS * side @ np.array([[c, s], [-s, c]]) + [x, y]
    corners = np.concatenate([np.c_[base, np.zeros(4)], np.c_[base, np.full(4, h)]])
    t = np.linspace(0, 1, EDGE_SAMPLES)[:, None]
    return np.concatenate([corners[a] + t * (corners[b] - corners[a]) for a, b in EDGES])


def _hull(p: np.ndarray) -> np.ndarray:
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        out: list[np.ndarray] = []
        for q in pts:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


class Silhouette:
    """Soft IoU between a projected box and the mask, on every STRIDE-th pixel of a window around the mask."""

    def __init__(self, cam: Camera, mask: np.ndarray, hidden: np.ndarray | None):
        self.cam = cam
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        x0, y0 = max(0, xs.min() - MARGIN_PX), max(0, ys.min() - MARGIN_PX)
        x1, y1 = min(w, xs.max() + MARGIN_PX + 1), min(h, ys.max() + MARGIN_PX + 1)
        gy, gx = np.mgrid[y0:y1:STRIDE, x0:x1:STRIDE]
        seen = np.ones(gy.size, bool) if hidden is None else ~(hidden[gy, gx].ravel() & ~mask[gy, gx].ravel())
        self.m = mask[gy, gx].ravel()[seen].astype(np.float32)
        self.px = np.stack([gx.ravel() + 0.5, gy.ravel() + 0.5], axis=1)[seen]

    def iou(self, pts: np.ndarray) -> float:
        px = self.cam.pixels(pts)
        if px is None or not np.isfinite(px).all():
            return 0.0
        a = _hull(px)
        if len(a) < 3:
            return 0.0
        e = np.roll(a, -1, axis=0) - a
        n = np.linalg.norm(e, axis=1)
        keep = n > 1e-9
        a, e, n = a[keep], e[keep], n[keep]
        d = (e[:, 0] * (self.px[:, 1, None] - a[:, 1]) - e[:, 1] * (self.px[:, 0, None] - a[:, 0])) / n
        cover = np.clip(d.min(axis=1) / STRIDE + 0.5, 0.0, 1.0)
        union = np.maximum(cover, self.m).sum()
        return float(np.minimum(cover, self.m).sum() / union) if union else 0.0


def _nelder_mead(f, x0: np.ndarray, steps: np.ndarray, iters: int = 300, tol: float = 1e-4) -> tuple[np.ndarray, float]:
    pts = [x0] + [x0 + s for s in steps]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        mid = np.mean(pts[:-1], axis=0)
        worst = pts[-1]
        xr = mid + (mid - worst)
        fr = f(xr)
        if fr < vals[0]:
            xe = mid + 2 * (mid - worst)
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = mid + 0.5 * ((xr if fr < vals[-1] else worst) - mid)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def _wrap45(deg: float) -> float:
    return (deg + 45.0) % 90.0 - 45.0


def fit_box(locator, q_deg: np.ndarray, mask: np.ndarray, start_xy: np.ndarray, hidden: np.ndarray | None = None) -> dict | None:
    """The upright square-based box on the table whose silhouette best matches `mask` (the upright frame's), seen
    from joints `q_deg`; pixels in `hidden` (the arm's own, where known) may hide it and do not count against a
    fit. `turn_deg` is how far its faces are turned from square to the arm's radial line through it, the way a
    larger wrist roll turns the jaws' closing line, in -45..45."""
    if mask.sum() < MIN_PIXELS:
        return None
    cam = Camera(locator, q_deg, (mask.shape[1], mask.shape[0]))
    sil = Silhouette(cam, mask, hidden)

    def cost(v):
        x, y, turn, side, h = v
        if not (SIDE_M[0] <= side <= SIDE_M[1] and HEIGHT_M[0] <= h <= HEIGHT_M[1]):
            return 1.0 + abs(side - np.clip(side, *SIDE_M)) * 100 + abs(h - np.clip(h, *HEIGHT_M)) * 100
        return 1.0 - sil.iou(box_points(x, y, turn, side, h))

    best, best_cost = None, math.inf
    for turn0 in TURNS:
        v, c = _nelder_mead(cost, np.array([start_xy[0], start_xy[1], turn0, 0.05, 0.05]), STEPS)
        if c < best_cost:
            best, best_cost = v, c
    x, y, yaw, side, h = (float(v) for v in best)
    rel = np.array([x, y]) - locator.kin.pan_axis_xy
    radial = math.degrees(math.atan2(rel[1], rel[0]))
    place = locator.place(np.array([x, y, 0.0]))
    return {"pan_deg": place["pan_deg"], "reach_cm": round(place["reach_m"] * 100, 2), "x_m": round(x, 4), "y_m": round(y, 4),
            "turn_deg": round(_wrap45(yaw - radial), 1), "side_cm": round(side * 100, 2), "height_cm": round(h * 100, 2),
            "iou": round(1.0 - best_cost, 3)}
