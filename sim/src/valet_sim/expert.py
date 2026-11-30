"""A scripted pick-and-place that reads the box's true pose: proof each benchmark scene is solvable, a reference
score, and a source of demonstrations. It cheats by design; no policy under test may read `truth()`."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .ik import IK, Unreachable
from .scene import MOTORS, BoxSpec
from .scoreboard import Episode, record
from .sim import Errors, Sim, SimSpec, with_box
from .task import BENCHMARK_SEEDS, episode, score
from .task import Episode as BoxEpisode
from .task import episode as box_episode
from .tasks import TASKS, Setup, arm_errors, setup

OPEN_PCT = 70.0
PITCHES_DEG = (85.0, 70.0, 55.0, 40.0, 30.0)
APPROACH_M = 0.07
APPROACH_STEPS = 7
FIXED_JAW_TO_SITE_M = 0.020
JAW_CLEARANCE_M = 0.008
LIFT_M = 0.05
SETTLE_DEG = 0.5
TALL_GRIP_BELOW_TOP_M = 0.04


def move(sim: Sim, goals: dict[str, float], timeout_s: float = 4.0) -> None:
    sim.set_goals(goals)
    t_end = sim.data.time + timeout_s
    while sim.data.time < t_end:
        sim.step(0.05)
        now = sim.joints()
        if all(abs(now[j] - goals[j]) < SETTLE_DEG for j in MOTORS if j != "gripper"):
            break


def close_gripper(sim: Sim) -> None:
    sim.set_goals({"gripper": 0.0})
    last = sim.joints()["gripper"]
    for _ in range(60):
        sim.step(0.05)
        now = sim.joints()["gripper"]
        if abs(now - last) < 0.05:
            break
        last = now
    sim.set_goals({"gripper": max(0.0, now - 3.0)})
    sim.step(0.3)


def _closing_misalignment(ik: IK, q: dict[str, float], box_yaw_deg: float) -> float:
    ik.pose(q)
    axis = ik.data.xmat[ik.gripper].reshape(3, 3)[:, 0]
    ang = np.degrees(np.arctan2(axis[1], axis[0])) - box_yaw_deg
    return abs((ang + 45) % 90 - 45)


def plan_grasp(ik: IK, centre: np.ndarray, box: BoxSpec) -> tuple[list[dict], float]:
    """Waypoints from above the box down to the grasp, with the fixed jaw just clear of the box's near face."""
    return grasp_path(ik, centre, box.w, box.yaw_deg)


def grasp_path(ik: IK, centre: np.ndarray, width: float, yaw_deg: float | None) -> tuple[list[dict], float]:
    """Waypoints from above an object `width` across down to the grasp, the fixed jaw just clear of its near side;
    `yaw_deg` squares the jaws to a box's faces (None for a round object, which any roll grips)."""
    for pitch in PITCHES_DEG:
        rolls = np.arange(-180, 181, 10) if pitch >= 60 else (-90.0,)
        options = []
        for roll in rolls:
            try:
                q = ik.solve(centre, pitch, float(roll), gripper=OPEN_PCT)
            except Unreachable:
                continue
            options.append((0.0 if yaw_deg is None else _closing_misalignment(ik, q, yaw_deg), abs(roll + 90), float(roll), q))
        if not options:
            continue
        _, _, roll, q = min(options, key=lambda o: (round(o[0] / 5), o[1]))
        ik.pose(q)
        frame = ik.data.xmat[ik.gripper].reshape(3, 3)
        closing, approach = frame[:, 0], -frame[:, 2]
        site = centre + closing * (FIXED_JAW_TO_SITE_M - width / 2 - JAW_CLEARANCE_M)
        try:
            path, seed = [], q
            for k in range(APPROACH_STEPS, -1, -1):
                seed = ik.solve(site - approach * APPROACH_M * k / APPROACH_STEPS, pitch, roll, seed=seed, gripper=OPEN_PCT)
                path.append(seed)
        except Unreachable:
            continue
        return path, pitch
    raise Unreachable(f"no grasp reaches the box at {np.round(centre, 3).tolist()}")


def solve_near(ik: IK, xyz, pitch: float, roll: float, seed: dict, gripper: float) -> dict:
    for p in (pitch, pitch - 10, pitch - 20, pitch - 30, pitch + 10):
        try:
            return ik.solve(xyz, p, roll, seed=seed, gripper=gripper)
        except Unreachable:
            continue
    raise Unreachable(f"nothing near {pitch:.0f} deg reaches {np.round(xyz, 3).tolist()}")


def run(sim: Sim, ep: BoxEpisode) -> dict:
    ik = IK(sim.model)
    truth = sim.truth()
    b = truth["box"]
    centre = np.array([b["x"], b["y"], min(b["h"] / 2, 0.04)])
    try:
        path, pitch = plan_grasp(ik, centre, ep.box)
    except Unreachable as e:
        return {**score(sim.truth()), "note": str(e)}
    for q in path:
        move(sim, q, timeout_s=1.5)
    grasp = path[-1]
    close_gripper(sim)
    held = sim.joints()
    tx, ty = ep.target_xy
    roll, g = grasp["wrist_roll"], held["gripper"]
    try:
        lift = solve_near(ik, centre + [0, 0, LIFT_M], pitch, roll, held, g)
        carry = solve_near(ik, [tx, ty, centre[2] + LIFT_M], pitch, roll, lift, g)
        place = solve_near(ik, [tx, ty, centre[2] + 0.004], pitch, roll, carry, g)
    except Unreachable as e:
        return {**score(sim.truth()), "note": f"carry: {e}"}
    move(sim, lift)
    move(sim, carry)
    move(sim, place)
    move(sim, {**place, "gripper": OPEN_PCT})
    move(sim, {**carry, "gripper": OPEN_PCT})
    sim.step(0.5)
    return score(sim.truth())


def grip_height(o: dict) -> float:
    """Where on an object the jaws close, above the table: the box's rule for anything up to 10 cm tall; a tall
    bottle near its top, where the hand coming down from above clears it."""
    return min(o["h"] / 2, 0.04) if o["h"] <= 0.10 else o["h"] - TALL_GRIP_BELOW_TOP_M


def pick(sim: Sim, ik: IK, o: dict) -> tuple[dict, float, np.ndarray]:
    centre = np.array([o["x"], o["y"], grip_height(o)])
    path, pitch = grasp_path(ik, centre, o["w"], o["yaw_deg"] if o["kind"] == "box" else None)
    for q in path:
        move(sim, q, timeout_s=1.5)
    close_gripper(sim)
    return path[-1], pitch, centre


def carry_release(sim: Sim, ik: IK, grasp: dict, pitch: float, centre: np.ndarray, to_xy, surface_z: float,
                  clear_z: float, gap_m: float = 0.004) -> None:
    """Lifts, carries at a height whose object bottom clears `clear_z`, lowers until the object's bottom is `gap_m`
    above `surface_z`, opens and backs up. `centre[2]` is the grip's height above the object's bottom."""
    held = sim.joints()
    roll, g = grasp["wrist_roll"], held["gripper"]
    up = max(centre[2] + LIFT_M, clear_z + centre[2])
    lift = solve_near(ik, [centre[0], centre[1], up], pitch, roll, held, g)
    carry = solve_near(ik, [to_xy[0], to_xy[1], up], pitch, roll, lift, g)
    place = solve_near(ik, [to_xy[0], to_xy[1], surface_z + centre[2] + gap_m], pitch, roll, carry, g)
    for q in (lift, carry, place, {**place, "gripper": OPEN_PCT}, {**carry, "gripper": OPEN_PCT}):
        move(sim, q)
    sim.step(0.5)


def run_task(sim: Sim, s: Setup) -> dict:
    """The scripted expert on any task: reads every object's true pose, as `run` does the box's."""
    ik = IK(sim.model)
    objects = sim.truth()["objects"]
    try:
        if s.task == "stack_tower":
            names = sorted(objects)
            for upper in names[1:]:
                t = sim.truth()["objects"]
                top = max((t[n] for n in names if n != upper), key=lambda o: o["z"])
                grasp, pitch, centre = pick(sim, ik, t[upper])
                surface = top["z"] + top["h"] / 2
                carry_release(sim, ik, grasp, pitch, centre, (top["x"], top["y"]), surface, surface + 0.02)
        elif s.task == "drop_in_jar":
            pot = objects["jar"]
            rim = pot["z"] + pot["h"] / 2
            grasp, pitch, centre = pick(sim, ik, objects["cube"])
            carry_release(sim, ik, grasp, pitch, centre, (pot["x"], pot["y"]), rim, rim + 0.02, gap_m=0.01)
        else:
            grasp, pitch, centre = pick(sim, ik, objects[s.scene.goal])
            carry_release(sim, ik, grasp, pitch, centre, s.scene.target_xy, 0.0, 0.0)
    except Unreachable as e:
        sim.step(TASKS[s.task].settle_s)
        return {**TASKS[s.task].success(sim.truth()), "note": str(e)}
    sim.step(TASKS[s.task].settle_s)
    return TASKS[s.task].success(sim.truth())


def episode_sim(s: Setup, errors: bool) -> Sim:
    e = arm_errors(s.seed) if errors else Errors()
    if s.box is not None:
        return Sim(with_box(SimSpec(errors=e), s.box, s.target_xy))
    return Sim(SimSpec(scene=s.scene, errors=e, seed=s.seed))


def suite(tasks: list[str], seeds: list[int], conditions: list[bool], record_to: Path | None) -> None:
    """Every task and condition over the seeds: one line per episode, a table at the end, rows for the scoreboard."""
    table = []
    for task in tasks:
        for errors in conditions:
            ok = progress = 0.0
            t0 = time.time()
            for seed in seeds:
                s = setup(task, seed)
                sim = episode_sim(s, errors)
                e0 = time.time()
                if s.box is None:
                    r = run_task(sim, s)
                else:
                    note = run(sim, box_episode(seed)).get("note")
                    r = {**TASKS["box"].success(sim.truth()), **({"note": note} if note else {})}
                sim.renderer.close()
                ok += r["success"]
                progress += r["progress"]
                print(f"{task:26} errors {'on ' if errors else 'off'} seed {seed:3}: {'success' if r['success'] else 'fail   '} "
                      f"{r['progress']:.2f}  {r['reason']}{'  (' + r['note'] + ')' if r.get('note') else ''}", flush=True)
                if record_to:
                    record(record_to, Episode("suite-expert", "truth", seed, bool(r["success"]), bool(r.get("lifted", False)),
                                              round(time.time() - e0, 2), 0, 0, 0.0, task=task, errors="on" if errors else "off",
                                              success=bool(r["success"]), progress=float(r["progress"])))
            table.append((task, "on" if errors else "off", int(ok), len(seeds), progress / len(seeds), time.time() - t0))
    print(f"\n{'task':26} errors  success  progress  wall")
    for task, cond, ok, n, prog, wall in table:
        print(f"{task:26} {cond:6}  {ok:2}/{n:<3}   {prog:.2f}      {wall:.0f} s")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m valet_sim.expert", description=__doc__)
    p.add_argument("--seeds", type=int, nargs="*", default=list(BENCHMARK_SEEDS))
    p.add_argument("--task", nargs="*", help=f"suite tasks ({', '.join(TASKS)}) or all; without it, the box benchmark as always")
    p.add_argument("--errors", choices=("off", "on", "both"), default="off", help="with --task: the arm's errors (valet_sim.tasks.arm_errors)")
    p.add_argument("--record", type=Path, help="with --task: append scoreboard rows to this episodes.jsonl")
    a = p.parse_args(argv)
    if a.task:
        tasks = list(TASKS) if a.task == ["all"] else a.task
        suite(tasks, a.seeds, {"off": [False], "on": [True], "both": [False, True]}[a.errors], a.record)
        return 0
    placed = lifted = 0
    t0 = time.time()
    for seed in a.seeds:
        ep = episode(seed)
        sim = Sim(with_box(SimSpec(), ep.box, ep.target_xy))
        result = run(sim, ep)
        placed += result["placed"]
        lifted += result["lifted"]
        print(f"seed {seed:2}: {'placed' if result['placed'] else 'lifted' if result['lifted'] else 'failed'}  {result}", flush=True)
    n = len(a.seeds)
    print(f"expert: placed {placed}/{n}, lifted {lifted}/{n}, {time.time() - t0:.0f} s wall")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
