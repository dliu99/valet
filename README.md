# valet

An SO-101 arm driven by an economical decision model. Given a goal, Jev ([TypeSafe](https://docs.typesafe.ai)) or
Gemini looks through the wrist camera and picks every step, from small code skills, and how far it goes.

- **armd** (Python, `src/valet/armd/`): the only process on the servo bus. HTTP on `127.0.0.1:8750`. It drives the
  SO-101, a fake arm (`--fake`) or a MuJoCo one (`--sim`).
- **the brain** (TypeScript, `brain/`): `valet do` (the director picks skills toward a goal), `valet skill`, the
  recorder, `valet replay` and the debug UI.

## Setup

```bash
uv sync                                                   # once; afterwards always --no-sync
uv pip install -e "../lerobot[feetech]"
cp valet.example.toml valet.toml                          # port, robot_id, allow_motion
npm install
```

SAM 3 masks (`POST /segment`, `segment()` in skills) need mlx-vlm; the `sam` extra in `pyproject.toml`
says what to install without disturbing LeRobot. The model (1.7 GB) loads on the first request.

Keys come from `.env`: `TYPESAFE_API_KEY` for Jev, `GEMINI_API_KEY` for Gemini, `ANTHROPIC_API_KEY` for the judge
(Claude Haiku; without it a Gemini model judges, and `--no-judge` runs without one).

## Run

```bash
.venv/bin/python -m valet.hardware.camfeed --name Innomaker --out runs/live/wrist.jpg   # a terminal with camera permission
uv run --no-sync valet-armd serve
npm run valet -- do "Pick up the white box and set it down 10 cm to the left." --what "white box" --ui
```

Without the arm, serve `--fake --allow-motion` (or `--sim --allow-motion`). Without `TYPESAFE_API_KEY` the decider
is Gemini (`--decider` picks another).

`valet ui` shows every step: the frame, the decider's answers, what the skill did, the checkpoints, and the exact
wire request and response; any decision can be re-asked with another decider. `valet replay --run <id>` re-asks a
whole run's skill choices. Runs are kept in `runs/valet.db` (runs from an older `runs/valet.sqlite` are copied in
when it is first opened), frames under `runs/frames/<sha256>.jpg`. The decider reads `runs/prompts.json`'s wording,
fixed for each run; the judge's proposed rewordings are appended to `runs/proposals.jsonl` for the offline optimizer.

## Checks

```bash
npm run check
```
