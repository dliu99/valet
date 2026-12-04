# valet

An SO-101 arm driven by a planner (Claude Opus by default): it surveys the desk through the wrist camera, writes
a plan, puts the jaws where it points in a picture, feels what the hand meets, and looks again after every action.
A fast decision model (h2o by default) answers its yes/no questions about the picture, and when it stops the desk is
judged against the command from pictures.

- **armd** (Python, `src/valet/armd/`): the only process on the servo bus. HTTP on `127.0.0.1:8750`.
- **the brain** (TypeScript, `brain/`): the planner's loop and tools (`agent.ts`), what it knows about the arm
  (`arm-manual.md`), the decision models (`deciders/`), the recorder and the two pages.

## Setup

```bash
uv sync                                                   # once; afterwards always --no-sync
uv pip install -e "../lerobot[feetech,kinematics]"
cp valet.example.toml valet.toml                          # port, robot_id, allow_motion
npm install
```

armd refuses a move that would put the gripper, the jaws or the wrist camera into the desk, and places points of the
wrist picture on the desk (`POST /locate`, used by the camera tools in `tools/`; the brain does not call it). Both read
the arm's own model (`SO101/mujoco`) through MuJoCo: `uv pip install -e '.[mujoco]'`. Without it armd still runs, with
no desk check.

Keys come from `.env`: `TYPESAFE_API_KEY` for Jev, `ANTHROPIC_API_KEY` for Claude, `GEMINI_API_KEY` for
Gemini.

### Models

The decision model answers the planner's `check` questions. One line in `valet.toml` (or one flag) picks it.

| `[decider] kind` / `--decider` | model | needs |
| --- | --- | --- |
| `h2o` (default) | h2o-lightning-4b on this Mac, System One wire at :8741; `attention_mode` two-way (default) or one-way | `cd ../h2o-lightning-mlx && MODEL=model FACADE_IDLE_UNLOAD_S=0 ./serve.sh` (bf16, ~10 GB) |
| `jev` | TypeSafe Jev, System One wire | `TYPESAFE_API_KEY` |
| `gemini` | Gemini Decision 1 (Decisions API); `resolution` sets image detail | `GEMINI_API_KEY` |
| `chat` + `chat = "<p/m>"` / `--chat` | any chat model with images, asked for JSON probabilities, thinking off | its key |

h2o reads every question in its own pass over the whole prompt, so valet sends it a 320 px wrist frame. Serve the
bf16 weights two-way: on an M1 Max the 8- and 4-bit builds are slower, and one-way is no faster and changes about one
answer in five. The facade's `valet-image-cache` branch (`git checkout valet-image-cache` in h2o-lightning-mlx)
encodes the frame once instead of once per question, with identical answers.

A chat model is `provider/model`: `anthropic/claude-haiku-5-5`, `google/gemini-3.5-flash-lite`, or
`local/<model>` for a model on an OpenAI-compatible server (`[local] base_url`, Ollama's
`http://127.0.0.1:11434/v1` by default), e.g. `local/ornith-8k` (below).
The same names work for the planner (`valet agent --model`). Load one local model at a time and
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
npm run valet -- agent "put the top slice of bread on the plate" --ui
```

`valet agent "<command>"` lets a vision-language model (Claude Opus by default, `--model <provider/model>`) drive the
arm directly. It starts from three pictures of the desk taken from above (`survey`), names the spots it needs (`mark`),
writes its plan down (`plan`, `step`), and then acts one tool a turn, seeing the wrist picture and the arm's state after
each: `grab` and `set_down` (take the thing at a spot it points at in a picture, put it on another), and the single
steps those are made of: `go_to`, `move`, `jaws`, and the felt primitives `lower`, `pinch`, `lift` and `release`, `check` and `choose` (questions to the decision model about the picture), `look` and `done`. It
knows the arm's body from `brain/arm-manual.md` and loads know-how for a kind of task from `skills/`. Nothing about the
desk is configured: it places things by looking. When it stops, `brain/judge.ts` compares pictures of the desk before
and after with the command; that verdict, not the planner's own, is the run's result (a line in `runs/bench.jsonl`). Runs are recorded, so `valet ui` shows them.

`valet app` serves the person's page at `http://127.0.0.1:8760` (the same server as `valet ui`, whose debug UI is at `/dev`). The live wrist
camera fills it (the side camera in the corner; click to swap), and over the picture: who is acting in the running run
(the planner thinking, the decision model answering, the arm moving), the decision model's latest
answer with its probabilities and the picture it was shown, the planner's words and tool calls, and the
arm's numbers. Type a task, or hold V to speak it, and press Enter: it runs as `valet agent` in a child process. K turns the keys on (arrows, W/S, Q/E, Z/X, digits for joints, O/C
the jaws a step wider or narrower (Shift: all the way), P park; `?` lists them), Space stops the run. Speech is turned into text on this Mac by
[Whistle](https://huggingface.co/Cactus-Compute/whistle) (17 MB, about 30 ms a sentence); its venv is apart, so the
root venv's LeRobot is left alone: `cd voice && uv sync` once. cactus-compute's usage counts are turned off (`CACTUS_TELEMETRY=0`).

`valet ui` shows every step: the planner's tool call and what came of it, the decision model's answers with the frame
it saw, and the exact wire request and response; any decision can be re-asked with edited state or questions, or on
another decider. Runs recorded by the earlier `valet do` still open. Its console
stays at the top whatever run is shown: the live wrist camera and arm, who is acting in the running run, and buttons for torque on and off, the jaws, small moves of the
jaw tips, Park, stopping the run, and recording moves made by hand (`runs/teach/<time>/`). Leave it running;
`valet agent --ui` uses it when it is already up. Runs are kept in
`runs/valet.sqlite`, frames under `runs/frames/<sha256>.jpg`.

## Checks

```bash
npm run check
```
