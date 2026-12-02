"""Pick up an upright object by name, lift it, and set it down on TARGET, or back where it stood.

Perception is only `localize` (a box around a described thing in the wrist frame): the object's top is found by name
in two views and triangulated, then refined from straight above, so it works for any upright object a vision model
can box. The grasp, the fixed-jaw offset and the blocked-descent re-measure come from benchmark_final.py, which the
ASPIRE agents debugged in simulation.
"""

import math

import numpy as np

OBJECT = globals().get("OBJECT", "the white bottle")
TOP = globals().get("TOP", f"the top of {OBJECT}")
TARGET = globals().get("TARGET", None)
PAN_X = 0.039


def log(robot, s):
    robot.log(str(s))


def move(robot, xyz, pitches, roll=-90, timeout=4):
    r = None
    for p in pitches:
        r = robot.move_to_pose(list(xyz), p, roll, timeout_s=timeout)
        if r["status"] != "unreachable":
            return r
    return r


def ray_meet(robot, a, b):
    """Where the rays through two localize results' centres pass closest, how far apart, and the angle between them."""
    ra = robot.camera_ray(a["center_px"], a["joints"])
    rb = robot.camera_ray(b["center_px"], b["joints"])
    o1, d1 = np.array(ra["origin"]), np.array(ra["direction"])
    o2, d2 = np.array(rb["origin"]), np.array(rb["direction"])
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, float(d1 @ d2)))))
    w = o1 - o2
    aa, bb, cc, dd, ee = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = aa * cc - bb * bb
    if abs(den) < 1e-9:
        return None, None, angle
    s, t = (bb * ee - cc * dd) / den, (aa * ee - bb * dd) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2)), angle


def width_at(robot, loc, z):
    """How wide a localize box is, measured across the image at height z."""
    l, t, r, b = loc["bbox"]
    v = 0.5 * (t + b)
    pl = robot.pixel_to_world([l, v], z, loc["joints"])
    pr = robot.pixel_to_world([r, v], z, loc["joints"])
    if pl is None or pr is None:
        return None
    return math.hypot(pl[0] - pr[0], pl[1] - pr[1])


def look_pose(robot, x, y, standoff):
    """A reachable pose on the base side of (x, y), `standoff` nearer the base, whose wrist camera looks at it."""
    phi = math.atan2(y, x - PAN_X)
    r = max(0.13, math.hypot(x - PAN_X, y) - standoff)
    p = [PAN_X + r * math.cos(phi), r * math.sin(phi)]
    for z in (0.17, 0.15, 0.19, 0.13, 0.21):
        for pitch in (50, 40, 60, 35, 70, 30):
            if robot.can_reach([p[0], p[1], z], pitch):
                return [p[0], p[1], z], pitch
    return None, None


def view(robot, x, y, standoff):
    """Look at (x, y) from a reachable pose and box the top there; None when no pose reaches or the box is elsewhere."""
    xyz, pitch = look_pose(robot, x, y, standoff)
    if xyz is None:
        log(robot, f"no reachable look pose {standoff} m short of {np.round([x, y], 3).tolist()}")
        return None
    robot.move_to_pose(xyz, pitch)
    loc = robot.localize(TOP)
    if not loc["found"]:
        return None
    seen = robot.pixel_to_world(loc["center_px"], 0.06, loc["joints"])
    if seen is None or math.hypot(seen[0] - x, seen[1] - y) > 0.10:
        log(robot, f"the box from {standoff} m is {None if seen is None else np.round(seen[:2], 3).tolist()}, far from {np.round([x, y], 3).tolist()}: ignored")
        return None
    return loc


def find_top(robot):
    """The object's top: (x, y, h) and the object's width below it, from views that triangulate."""
    robot.set_gripper(100)
    first = robot.localize(TOP)
    if not first["found"]:
        log(robot, f"{TOP} not in the first view")
        return None
    guess = robot.pixel_to_world(first["center_px"], 0.06, first["joints"])
    if guess is None:
        return None
    log(robot, f"first view: top near {np.round(guess[:2], 3).tolist()}")
    views = [first]
    for standoff in (0.10, 0.06):
        loc = view(robot, guess[0], guess[1], standoff)
        if loc is not None:
            views.append(loc)
    # The top is where the views' rays meet; pairs that meet steeply enough and closely enough count.
    tops = []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            p, gap, angle = ray_meet(robot, views[i], views[j])
            log(robot, f"views {i}+{j}: {None if p is None else np.round(p, 3).tolist()} gap {gap} angle {angle:.1f}")
            if p is not None and gap < 0.02 and angle >= 5 and 0.015 < p[2] < 0.25:
                tops.append(p)
    if tops:
        top = np.median(np.array(tops), axis=0)
        x, y, h = float(top[0]), float(top[1]), float(top[2])
    else:
        h = 0.06
        last = views[-1]
        q = robot.pixel_to_world(last["center_px"], h, last["joints"])
        x, y = q[0], q[1]
        log(robot, "no two views triangulate; taking the top as 6 cm up")
    body = robot.localize(OBJECT)
    width = width_at(robot, body, max(0.01, h - 0.025)) if body["found"] else None
    if width is None or not (0.01 < width < 0.09):
        width = 0.045
    log(robot, f"top at {np.round([x, y], 3).tolist()}, {h:.3f} m up; width {width:.3f} m")
    return x, y, h, width


def grasp(robot, x, y, h, width, roll=-90):
    """Down beside the top with the fixed jaw on the arm's left, close, lift. Returns (held, grasp xy, held z)."""
    phi = math.degrees(math.atan2(y, x - PAN_X))
    L = np.array([math.cos(math.radians(phi + roll + 180)), math.sin(math.radians(phi + roll + 180))])
    g = np.array([x, y]) + (min(width, 0.06) / 2 - 0.008) * L
    gz = max(0.012, h - 0.025)
    robot.set_gripper(100)
    r = move(robot, [g[0], g[1], h + 0.05], [90, 85, 78, 70, 60], roll)
    log(robot, f"above: {r['status']} {r['grasp_point']} pitch {r['pitch_deg']}")
    r = move(robot, [g[0], g[1], gz], [90, 84, 78, 72], roll)
    log(robot, f"down: {r['status']} {r['grasp_point']} pitch {r['pitch_deg']}")
    if r["status"] == "unreachable":
        return False, g, gz
    if r["status"] == "stopped" and r["grasp_point"][2] > gz + 0.015:
        log(robot, "blocked on the way down: landed on the object")
        move(robot, [g[0], g[1], h + 0.06], [85, 78, 70], roll)
        return False, g, gz
    c = robot.set_gripper(0)
    log(robot, f"close: {c}")
    held_z = r["grasp_point"][2]
    r = move(robot, [g[0], g[1], held_z + 0.06], [80, 70, 60], roll)
    ob = robot.observe()
    held = c["status"] == "stalled" and ob["gripper"] > 3
    log(robot, f"lift: {r['status']} {r['grasp_point']}; gripper {ob['gripper']}; held {held}")
    return held, g, held_z


def run(robot):
    top = find_top(robot)
    if top is None:
        return
    x, y, h, width = top
    held, g, held_z = grasp(robot, x, y, h, width)
    if not held:
        robot.set_gripper(100)
        top = find_top(robot)
        if top is None:
            return
        x, y, h, width = top
        held, g, held_z = grasp(robot, x, y, h, width)
        if not held:
            robot.set_gripper(100)
            return
    # Where to set it down: the target's centre, or where it stood.
    dest = np.array([x, y])
    if TARGET:
        t = robot.localize(TARGET)
        if t["found"]:
            p = robot.pixel_to_world(t["center_px"], 0.0, t["joints"])
            if p is not None:
                dest = np.array(p[:2])
    tgt = dest + (g - np.array([x, y]))
    r = move(robot, [tgt[0], tgt[1], held_z + 0.06], [80, 70, 60])
    log(robot, f"carry: {r['status']} {r['grasp_point']}")
    r = move(robot, [tgt[0], tgt[1], held_z + 0.008], [90, 84, 78, 72])
    log(robot, f"lower: {r['status']} {r['grasp_point']}")
    o = robot.set_gripper(100)
    log(robot, f"open: {o}")
    r = move(robot, [tgt[0], tgt[1], held_z + 0.08], [80, 70, 60])
    log(robot, f"clear: {r['status']}")
    after = robot.localize(OBJECT)
    log(robot, f"after: {OBJECT} {'seen' if after['found'] else 'not seen'} at {after['table_xy']}")
