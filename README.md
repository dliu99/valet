# valet

An SO-101 arm driven by a fast decision model (Jev by default). Each step it looks through the wrist camera
and picks one small code skill (`brain/skills.ts`) and how far it goes; SAM 3 locates objects, and Claude
checks the key states.

- **armd** (Python, `src/valet/armd/`): the only process on the servo bus. HTTP on `127.0.0.1:8750`.
- **the brain** (TypeScript, `brain/`): the step loop (`director.ts`), the skills, the overseer and the recorder.

## Setup

```bash
uv sync                                                   # once; afterwards always --no-sync
uv pip install -e "../lerobot[feetech,kinematics]"
cp valet.example.toml valet.toml                          # port, robot_id, allow_motion
npm install
```

armd refuses a move that would put the gripper, the jaws or the wrist camera into the desk, and places points of the
wrist picture on the desk (`POST /locate`). Both read the arm's own model (`SO101/mujoco`) through MuJoCo:
`uv pip install -e '.[mujoco]'`. Without it armd still runs, with no desk check.

SAM 3 masks (`POST /segment`, `segment()` in programs) need mlx-vlm; the `sam` extra in `pyproject.toml`
says what to install without disturbing LeRobot. The model (1.7 GB) loads on the first request.

Keys come from `.env`: `TYPESAFE_API_KEY` for Jev, `ANTHROPIC_API_KEY` for Claude, `GEMINI_API_KEY` for
Gemini.

### Models

One line in `valet.toml` (or one flag) picks each model; `npm run eval -- --decider <kind> [--chat <p/m>]`
scores a decider on the labelled steps.

| `[decider] kind` / `--decider` | model | needs |
| --- | --- | --- |
| `h2o` (default) | h2o-lightning-4b on this Mac, System One wire at :8741; `attention_mode` two-way (default) or one-way | `cd ../h2o-lightning-mlx && MODEL=model FACADE_IDLE_UNLOAD_S=0 ./serve.sh` (bf16, ~10 GB) |
| `jev` | TypeSafe Jev, System One wire | `TYPESAFE_API_KEY` |
| `gemini` | Gemini Decision 1 (Decisions API); `resolution` sets image detail | `GEMINI_API_KEY` |
| `chat` + `chat = "<p/m>"` / `--chat` | any chat model with images, asked for JSON probabilities, thinking off | its key |

h2o reads every question in its own pass over the whole prompt, so valet sends it a 320 px wrist frame and
asks the skill choice first, then only the chosen skill's amount (`caps.askAmountAfterChoice`), instead of
the choice and every amount at once. Serve the bf16 weights two-way: on an M1 Max the 8- and 4-bit builds are
slower (8.0 s against 6.5 s a step), and one-way is no faster and changes about one answer in five. The
facade's `valet-image-cache` branch (`git checkout valet-image-cache` in h2o-lightning-mlx) encodes the frame
once instead of once per question, with identical answers. With both, a step takes 2.0 s median (p90 3.5 s)
on the 144 hand-labelled steps, against 6.5 s before, at 59.0% top-1 (640 px: 59.7%, 2.6 s).

A chat model is `provider/model`: `anthropic/claude-haiku-5-5`, `google/gemini-3.5-flash-lite`, or
`local/<model>` for a model on an OpenAI-compatible server (`[local] base_url`, Ollama's
`http://127.0.0.1:11434/v1` by default), e.g. `local/ornith-8k` (below).
The same names work for `[overseer] model` / `--overseer`. Load one local model at a time and
`ollama stop <model>` when done.

Ollama's OpenAI-compatible endpoint ignores `num_ctx`, and Ornith otherwise loads with its full 262k context
(~27 GB instead of ~22 GB). A decision needs ~2-3k tokens, so make an 8k variant once and name that:

```bash
printf 'FROM hf.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF:latest\nPARAMETER num_ctx 8192\n' > /tmp/Modelfile
ollama create ornith-8k -f /tmp/Modelfile        # then local/ornith-8k
```

## Run

```bash
.venv/bin/python -m valet.hardware.camfeed --name Innomaker --out runs/live/wrist.jpg   # a terminal with camera permission
uv run --no-sync valet-armd serve
npm run valet -- do "pick up the bottle and move it 10 cm to the left" --what "bottle" --ui
```

`valet agent "<command>"` lets a vision-language model (Claude Opus by default, `--model <provider/model>`) drive the
arm directly: after every action it sees the wrist picture and the arm's state, and it acts through a few general
tools (move or move_to the jaw tips, tilt, roll, grip, locate things with SAM 3). No skill menu: it plans, looks and
corrects. Runs record into the same store, so `valet ui` shows them.

`valet app` serves the person's page at `http://127.0.0.1:8760` (the same server as `valet ui`, whose debug UI is at `/dev`). The live wrist
camera fills it (the side camera in the corner; click to swap), and over the picture: who is acting in the running run
(the planner thinking, the decision model choosing, a skill moving, SAM 3 outlining), the decision model's latest
answer with its probabilities and the picture it was shown, the planner's words and tool calls, SAM 3's boxes, and the
arm's numbers. Type a task, or hold V to speak it, and press Enter: it runs as `valet agent` (Agent) or `valet do`
(Jev, with the object named) in a child process. K turns the keys on (arrows, W/S, Q/E, Z/X, digits for joints, O/C
the jaws, P park; `?` lists them), Space stops the run. Speech is turned into text on this Mac by
[Whistle](https://huggingface.co/Cactus-Compute/whistle) (17 MB, about 30 ms a sentence); its venv is apart, like
`opt/`'s: `cd voice && uv sync` once. cactus-compute's usage counts are turned off (`CACTUS_TELEMETRY=0`).

`valet ui` shows every step: the frame, the decider's answers, the skill and its result, and the exact wire
request and response; any decision can be re-asked with edited state or questions, or on another decider. Its console
stays at the top whatever run is shown: the live wrist camera and arm, who is acting in the running run (the decider
choosing, a skill moving, the overseer checking), and buttons for torque on and off, the jaws, small moves of the
jaw tips, Park, stopping the run, and recording moves made by hand (`runs/teach/<time>/`). Leave it running;
`valet do --ui` uses it when it is already up. Runs are kept in
`runs/valet.sqlite`, frames under `runs/frames/<sha256>.jpg`.

## Improving the decisions offline

The words a decider reads (`runs/prompts.json`) and the thresholds it acts on (`runs/calibration.json`) are
tuned offline, per decider, against labelled steps, never during a run:

```bash
npm run label -- --runs <dir>                  # label recorded steps with hindsight (Claude Haiku judges)
npm run eval -- --decider <kind> --split val   # score a decider; answers are cached, intervals by run
npm run calibrate -- --decider <kind>          # fit when to act vs. stay unsure; kept only if it wins on val
```

`runs/eval/steps.jsonl` holds steps labelled by hand, `runs/eval/auto.jsonl` the ones `label` adds.

### Optimizing the words

`opt/` evolves a decider's words with [GEPA](https://github.com/gepa-ai/gepa) instead of rewriting them during runs.
It is its own uv project, so the root venv's LeRobot is left alone:

```bash
cd opt && uv sync
uv run --no-sync valet-opt --decider chat --chat anthropic/claude-haiku-5-5 --budget 1500 --select 120 [--save]
```

A candidate is every prompt target's text. Each GEPA batch is one `eval.ts --json --only <ids>` call over both labelled
sets, so cached answers cost nothing. A step scores 1 when the director acts right, 0.3 when it is unsure and 0 when it
acts wrong, minus 0.05 per 100 characters over today's total. The reflection LM (Claude Haiku by default; `--reflection`
picks any litellm model, and `--reflection-base` an OpenAI-compatible server such as Ollama's) rewrites one target at a
time. Opus reflects far better than Haiku here: on Haiku-chat, from the same seed and budget, its words gained 7 points
of top-1 on val and Haiku's gained none, so pass `--reflection anthropic/claude-opus-5-5` (about $0.40 a run). It is shown the wrist frames, facts, picks and the labels' reasons for the steps where that skill was wanted or
picked. GEPA trains on the train split and selects on `--select` val steps. The report covers all of val, hand and
auto sets apart, with two passes each, plus a paired comparison over runs. `--save` writes the winner to this decider's
words through `eval --save`, and only when the paired interval clears zero and the gain clears the noise floor.
On h2o the same search gained nothing beyond noise (h2o is deterministic, so one pass is enough: `--repeat 1 --noise 0`).
A local reflection LM goes through `--reflection openai/<model> --reflection-base http://127.0.0.1:11434/v1`. Ornith
answered blank on most proposals even with `--reflection-extra '{"think": false}'`: it still reasons until the
8k-context model runs out of tokens.

## Checks

```bash
npm run check
```
