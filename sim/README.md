# valet-sim

A MuJoCo SO-101 on a table with a box to pick up and set down on a blue square. It is the shared testbed for
valet's control experiments: every approach runs here first, on the same seeded scenes, before it touches the arm.

```bash
cd sim && uv sync
uv run python -m valet_sim.expert          # the scripted reference on the 20 benchmark seeds
```

Headless Linux with no GPU renders through EGL on Mesa's software rasterizer (`scene.py` sets `MUJOCO_GL=egl` on
Linux, `cgl` on macOS): `sudo apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri`. Where EGL will not start,
`sudo apt-get install -y libosmesa6` and run with `MUJOCO_GL=osmesa`. For armd and the bench, install it into the root
project: `uv pip install -e '.[sim]'` (not `uv sync`, see AGENTS.md).

## Driving it

Python, simulated time (as fast as the CPU allows):

```python
from valet_sim.sim import Sim, SimSpec, with_box
from valet_sim.task import episode, score
from valet_sim.ik import IK

ep = episode(3)
sim = Sim(with_box(SimSpec(), ep.box, ep.target_xy))
sim.set_goals(IK(sim.model).solve([0.25, 0.0, 0.08], pitch_deg=60))   # or raw joint goals in degrees
sim.step(2.0)
image = sim.frame("wrist")          # PIL image, upright, as the real camera pipeline delivers it
print(sim.state(), score(sim.truth()))
```

Over HTTP, as valet's brain drives the real arm: `valet-armd serve --sim` puts this scene behind armd's own API
(`/state`, `/act`, `/frames`, `/segment`, `/locate`, ...), with armd's follower, guard and grip logic in the loop.

```bash
uv run --no-sync valet-armd serve --sim --allow-motion [--seed 3] [--realtime] [--port 8751]
```

- Time is the simulation's own: armd's follower sleeps by stepping the physics, so motions take simulated seconds
  at the CPU's pace and the physics stand still while a model thinks. `--realtime` keeps pace with the wall clock.
- `/segment` is MuJoCo's segmentation render, each prompt matched to the box (box, cube, block) or the square
  (square, target, blue) by its words: the mask the camera sees, with the arm and the box hiding what they hide. It is
  render-perfect, a stand-in for SAM 3, which the real arm keeps. armd fits an upright box to a mask through the
  camera model (`src/valet/armd/fit.py`): over 12 fits on 6 seeds the box's centre came out 0.2 cm off (median), 0.4 cm
  at worst.
- Grading routes, for the bench only (never a skill, never a decider under test): `POST /sim/reset {seed}`,
  `POST /sim/truth {image?}` (the true state below), `GET /sim/score`, `POST /sim/settle {seconds}`.

## The benchmark

- Episodes are `task.episode(seed)`; the benchmark is seeds 0-19. Box 4-5.5 cm square, 6-9 cm tall, yawed up to
  30 degrees, 20-27 cm from the pan axis within 40 degrees of straight ahead; the target square is at least 12 cm away.
- Placed: box centre within 3 cm of the square, tilted under 15 degrees, resting on the table, jaws off it.
  Lifted: held with its bottom at least 2 cm off the table at some point.
- Report placed and lifted out of 20, median seconds per episode, and model calls and cost per episode.
- A policy sees only `state()` (or `/state`) and frames. `truth()`, `score()` and `/sim/*` are for grading.
- Record every benchmark episode to `experiments/<name>/results/episodes.jsonl` (`valet_sim.scoreboard.record()` from
  Python): placed, lifted, seconds, `slow_calls` (Claude or any model slower than about a second) and `fast_calls` (Jev,
  Gemini's Decisions API, a local model, a segmenter). `python -m valet_sim.scoreboard <dirs>` prints every config
  side by side and leaves out episodes whose exit is `quota`, `error` or `interrupted`. A config with more than 5 slow
  calls per episode is marked not scalable: iterate with any model, but the goal is a policy that does not lean on a
  slow LLM.
- Reference: `python -m valet_sim.expert` reads the true box pose and places 13/20 (lifted 15/20). It proves the
  scenes are solvable and can generate demonstrations; it is a floor to beat, not a ceiling.

### valet do on the benchmark

`brain/bench.ts` runs `valet do`'s brain unchanged (the director's `runGoal`, `brain/skills.ts`, a decider, the
recorder) on each seed through `valet-armd serve --sim --allow-motion`, with the goal "Pick up the white box and put it
down on the blue square." (what: white box, where: blue square), and scores it from the sim's truth.

```bash
node brain/bench.ts --name <exp> --decider oracle|gemini|jev|... [--seeds 0-19] [--variant <label>] \
    [--armd http://127.0.0.1:8751] [--steps 24] [--prompts <runs dir>] [--sure P --margin P] [--again]
uv run --no-sync python -m valet_sim.scoreboard experiments/<exp>/results
node brain/cli.ts ui --runs runs/bench/<exp>      # every decision, motion, frame and true state, per episode
```

- Resumable: a seed already scored for (name, variant) is skipped unless `--again`. An episode that used up a daily
  model quota (`quota`), lost its model to an outage or crashed (`error`), or was stopped with Ctrl-C (`interrupted`) is
  not a result: the scoreboard skips it and the next bench runs it again. Per-minute rate limits are waited out and
  their wait is kept out of `seconds`.
- Seeds 0-19 are held out: score and promote on them, never train or tune on them. Develop on any other seed
  (`--seeds 100-119`, under its own `--name`): its rows carry `split: "dev"` and the scoreboard leaves them out.
- `--decider oracle` (`brain/oracle.ts`) answers every question from `/sim/truth`: the step and amount the skills are
  meant to be used with for the box as it truly stands. It is an upper bound: what still fails with it is the skills'
  or the motion's doing. Its step is also the `label` logged beside every other decider's choice.
- `--sure P --margin P` set the director's choice gate (runGoal's `Helpers.gate`: a choice runs only when at least
  P sure and P ahead of the next; `--sure 0 --margin 0` acts on the top choice). The default variant label then
  carries the gate, and each episode row records it as `gate`.
- Episodes run one at a time per armd; run deciders side by side on separate armd ports and `--runs` directories.

`experiments/<exp>/results/episodes.jsonl`, one line per episode, the scoreboard's fields first:

| field | |
|---|---|
| `experiment`, `config`, `seed`, `split` | `--name`, `--variant` (default: the decider's id), the seed, `heldout` for 0-19 and `dev` for any other |
| `placed`, `lifted` | the score at the end, from truth |
| `seconds` | what the episode would take on the arm: simulated motion time plus wall time outside motions (wall time with `--realtime`), without rate-limit waits |
| `slow_calls`, `fast_calls` | overseer (Claude) calls, decider calls |
| `usd`, `calls`, `tokens`, `unpriced` | priced from the usage each exchange reports, calls per model id, `{input, output, thoughts}`, models with no price in `bench.ts` |
| `exit`, `reason` | the director's exit (`done`, `stuck`, `unsure`, `failed`, `budget`) or `quota`, `error`, `interrupted`, and why |
| `steps`, `skills` | steps taken, and each as `skill amount`, ` x` when it failed |
| `sim_s`, `wall_s`, `model_s`, `rate_wait_s` | simulated seconds, wall seconds, seconds inside the decider (waits excluded), seconds waiting out rate limits |
| `model_errors`, `off_target_cm`, `tilt_deg`, `released` | decider errors, and the final score's details |
| `decider`, `gate`, `run`, `runs`, `commit`, `at` | decider id, the choice gate from `--sure/--margin` (null: the director's default), run id in the `runs` store, the code's commit (`+dirty` if edited), finish time |

`experiments/<exp>/results/steps.jsonl`, one line per step: `experiment`, `config`, `seed`, `split`, `run`, `step`,
`skill`, `amount`, `p` (the decider's probability for it), `ok`, `why` (the skill's result), `label` (the oracle's
`{skill, amount?, why, also?}` for the same offered choices and facts: `why` is one sentence in the arm's terms, `also`
the other offered skills just as right from there), and `before` and `after`: the true state when the step was decided
and after it ran. These are for analysis and prompt optimisation; nothing in them reaches a decider.

The true state (`/sim/truth`), in the arm's terms: cm, degrees, `pan_deg` positive to the arm's right, `reach_cm` from
the pan axis, `right_cm`/`out_cm` across and along the arm's radial line through the box:

| field | |
|---|---|
| `tip` | `pan_deg`, `reach_cm`, `height_cm` of armd's grasp point (the fixed jaw's tip), `pitch_deg`, `gripper_pct` |
| `box` | `pan_deg`, `reach_cm`, world `x_cm`, `y_cm`, `z_cm` (middle), `w_cm`, `h_cm`, `bottom_cm`, `yaw_deg`, `to_jaws_deg` (yaw from square to the radial line, -45..45), `across_cm` (its width across that line), `tilt_deg` |
| `box_from_tip` | `right_cm`, `out_cm`, `up_cm` of the box's middle from the jaw tip |
| `held`, `touching_jaws`, `lifted_cm` | held between the jaws, touched by them, highest lift so far |
| `score` | `placed`, `lifted`, `off_target_m`, `tilt_deg`, `resting`, `released` |
| `target`, `target_from_box` | the square's `pan_deg`, `reach_cm`, `x_cm`, `y_cm`, `size_cm`; the square's middle from the box's: `right_cm`, `out_cm`, `dist_cm` |
| `image` (asked for) | the box's and the square's mask bounds in the upright wrist frame (0..1, `area`, `touches`) |

The runs (`runs/bench/<exp>`) are an ordinary valet run store: `valet ui` reads it. Each episode is a run of kind
`do` named `bench <exp>/<variant> seed N`, with the recorder's usual entries (every decision's exact wire request and
response, motions, steps, frames) plus `valet.truth` entries the bench adds: `{at: "decide", seed, split, task, tick,
truth, label}` when a step is decided and `{at: "after", seed, task, step, truth}` after it runs.

To read them without the page: `node brain/cli.ts ui --runs runs/bench/<exp>`, then `GET /api/runs`
(`{runs: [{id, kind, goal, status, decider, startedAt, endedAt, summary, ...}]}`) and `GET /api/runs/<id>` (one run
with its entries in order). Frames are `runs/bench/<exp>/frames/<sha256>.jpg`, named by
the `sha256` of each frame ref. The entries (`brain/record.ts`; the store under them is being replaced, the entries
are not):

| kind | one per | fields |
|---|---|---|
| `valet.tick` | question put to the decider | `task`, `tick`, `role`, `decider`, `state`, `questions`, `frames` (`{cam, sha256, width, height}`), `wire: {request, response}` exactly as sent and received, `answers`, `reading`, `ms`, `usage`, `error` |
| `valet.step` | step the director takes | `task`, `step`, `skill`, `amount`, `unit`, `p`, `ok`, `why`, `result`, `log`, `held`, `ms` |
| `valet.motion` | arm motion | `task`, `tick`, `motion`, `result`, `error`, `ms` |
| `valet.truth` | step, bench only | the two shapes above; `decide` carries the `task` and `tick` of the decision it sits beside |

Speed: run fast, an oracle episode (seed 3, 10 steps) took 14.4 s of wall time against 36.9 s with `--realtime`
(2.6x); motions run about 13x faster than real time, and most of what remains is rendering, mask fits and recording.

## How close it is to the real arm

| | Matched to the real SO-101 | Not matched |
|---|---|---|
| Kinematics | Menagerie's model; joints are LeRobot calibrated degrees, same convention as `so101_new_calib.urdf` | the real joint zeros are about 5 degrees off |
| Servos | kp 80 instead of Menagerie's 998: 0.4 A at 30 deg/s, against 0.1-0.25 A measured at 8-25 deg/s; goals slew at 60 deg/s | backlash, overload latching, encoder glitches |
| Gripper | jaws stall on the box and hold it by friction; 0-100 taken as degrees of the jaw joint | the real 0-100 may be a normalised range; in the sim a gripped box often tilts 10-20 degrees in the jaws and now and then slips out while lifted or carried, unmeasured on the arm |
| Wrist camera | fitted to the real fixed jaw's outline (IoU 0.16 -> 0.64), level at roll -90, ~84 deg vertical FOV, barrel distortion, noise, blur, vignette | lens model is approximate; fitted from two real frames |
| Perception | `/segment` masks | render-perfect here; SAM 3 on the arm |
| Scene | a table, a wall, soft light, shadows | the real desk's clutter, lighting and textures |

Frames are upright: at wrist roll -90, image up is away from the base and image right is the arm's right; with the
gripper open the fixed jaw enters from the bottom left. Jev reads these frames sensibly: in a 10-frame check its
box tracked the true box offset in order.

`src/valet_sim/model/` is MuJoCo Menagerie's `robotstudio_so101` (Apache-2.0, see `model/LICENSE`).
