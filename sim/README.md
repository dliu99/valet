# The sim and the bench

One MuJoCo SO-101 serves both: armd's `--sim` backend (`src/valet/armd/sim.py`, `simscene.py`) is the arm the
brain drives, and its seeded episodes (`simtask.py`) are the benchmark. Every model, word or skill change runs here
before it touches the arm.

```bash
uv pip install -e '.[sim]'                                       # mujoco, into the worktree's .venv
uv run --no-sync valet-armd serve --sim --allow-motion --config valet.toml [--category language --seed 1]
npm run bench -- --decider jev --no-claude --seeds 0,1,2 --category generalization,precision,language
npm run bench -- --report runs/bench/episodes.jsonl              # the table again, from the episode lines
```

Sim-only routes: `POST /sim/reset {category, seed}` sets an episode and puts the arm back at its start pose,
holding; `GET /sim/truth` returns the episode, every box's true pose (also as pan and reach, in armd's terms), and
the score. Truth is for grading: no skill reads it.

## The protocol

Shaped like [RoboDojo](https://robodojo-benchmark.com)'s, which itself cannot run here (Linux, Isaac Sim, a 16 GB
NVIDIA GPU, no SO-101):

| category | scene | placed when |
|---|---|---|
| generalization | one white box, 4-5.5 cm square, 6-9 cm tall, yawed up to 30°, 20-27 cm out within 35° of ahead; 7 cm blue square | centre within 3 cm |
| precision | the same distribution from its own seeds; 4 cm square | centre within 1.5 cm |
| language | a coloured box and two distractors of other colours, off the carry path; the goal names the box | centre within 3 cm |

Placed also needs the box under 15° of tilt, resting on the table and the jaws off it. Each episode reports a
progress score in stages: 0.25 located (find_object's answer within 3 cm of the true axis), 0.5 grasped (both jaws
on it), 0.75 lifted (its bottom 2 cm up), 1.0 placed. The table gives per category the success rate, each stage,
mean progress, median seconds, and median calls per episode: slow (Claude, the overseer) and fast (the decider,
SAM). More than 5 slow calls per episode is marked not scalable.

**The place gap.** Today's skills carry a held object sideways (`move_left`/`move_right`, cm measured at the grasp
point) along the arc of its grasp reach, and nothing finds the square by sight. So each target sits on its box's
arc, and the goal says the side and distance computed from ground truth: "set it down 12.4 cm to the arm's left of
where it was picked up". Every bench result is an **oracle instruction** result. A `place_at` skill that finds the
square by sight is still to be written; with it the target can leave the arc and the goal can say "on the blue
square".

Long-horizon (two objects in turn) is not in yet: runGoal acts on one object per goal.

Without an overseer (`--no-claude`) the bench does not offer `line_up`, which can only fail then. A decider that
answers no box questions (gemini-decision-1) cannot run `find_object` unless armd has SAM 3 for `/segment`.

## A table tag and the real arm's errors

`experiments/apriltag/REPORT.md` measures what a fixed AprilTag on the table is worth to the wrist camera under
the real arm's errors (joint zeros, sag, camera mount). It ran on the former `valet_sim`, which had opt-in knobs
for both; the experiment pins that sim at the commit it was measured on. This sim has neither yet.

## How close it is to the real arm

| | Matched to the real SO-101 | Not matched |
|---|---|---|
| Kinematics | Menagerie's model (`sim/model`, Apache-2.0); joints in LeRobot calibrated degrees, as `so101_new_calib.urdf` | the real joint zeros are about 5° off |
| Servos | kp 80 instead of Menagerie's 998: 0.4 A at 30°/s, against 0.1-0.25 A measured at 8-25°/s | backlash, overload latching, encoder glitches |
| Gripper | jaws stall on the box and hold it by friction; 0-100 taken as degrees of the jaw joint | the real 0-100 may be a normalised range |
| Wrist camera | fitted to the real fixed jaw's outline (`python -m valet.armd.simfit`, IoU 0.16 -> 0.64), barrel distortion, noise, blur, vignette | lens model approximate; fitted from two real frames |
| Scene | the real desk's texture, a wall, soft light, shadows | the real desk's clutter and lighting; boxes, not the white bottle the skills were tuned on |

One sim at a time on this Mac, and stop it when done.
