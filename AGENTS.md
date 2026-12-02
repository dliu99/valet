# Agent instructions

<<<<<<< HEAD
- Nothing in the codebase is sacred (Devin's direction). Delete anything useless or unlikely to work instead of
  carrying it; pi-ai may be scrapped (for DSPy, or for direct clients). Apply the Algorithm to every change: make the
  requirement less dumb, delete, then optimize, accelerate and automate, in that order, and run it again on the
  result. Each PR description names the requirement it questioned and what it deleted.
- A decision model picks every step and how far it goes (`valet do`, `brain/director.ts`) from small code skills in
  `brain/skills.ts`. Each skill does its own careful motion and has a `ready(facts)` precondition, so the decider is
  only offered steps that can run; when one step is possible it runs without asking. Add capability as a new small
  skill, not a script. Boxes locate an object coarsely; the last centimetres are nudges. Economical models decide:
  Jev or Gemini.
- `armd` is the only process on the servo bus. It moves where it is told, refuses (HTTP 422, nothing moves) a move
  that would take the jaws below its floor or past its reach limit, serves a frame only once one was captured after
  the last move ended, and only an explicit POST /relax turns torque off.
=======
- Jev picks every step and how far it goes (`valet do`, `brain/director.ts`) from small code skills
  in `brain/skills.ts`; Claude writes the skills. Each skill does its own careful motion and has a
  `ready(facts)` precondition, so Jev is only offered steps that can run; when one step is possible
  it runs without asking. Add capability as a new small skill, not a longer script. SAM 3's masks
  (armd POST /segment) locate an object; decision models answer only yes/no, choice and score
  questions; the last centimetres are Jev's nudges. `armd` is the only process on
  the servo bus; it moves where it is told and only an explicit POST /relax turns torque off.
>>>>>>> origin/main
- Python 3.12, managed with uv. `uv sync` and plain `uv run` uninstall a hand-installed LeRobot,
  so use `uv run --no-sync`.
- Verify an armd change by running it: `uv run --no-sync valet-armd serve --fake --allow-motion`
  and drive it over HTTP, or `uv run --no-sync valet-armd check --fake --allow-motion`.
- The brain is TypeScript on Node 22.19+, run directly with no build step. `npm run check` must
  pass before a brain change is done. Verify a brain change against armd (`--fake` or `--sim`) with
  `valet do`, and look at the run in `valet ui`; on the real arm only with the person's go-ahead.
- Do not write unit tests, in Python or TypeScript, and do not add test files, test doubles,
  fixtures or a test runner. Verify a change by running the real thing (armd over HTTP with
  `--fake`, the sim, or the arm with the person's go-ahead).
<<<<<<< HEAD
- Jev and h2o are called on System One's wire format (`brain/deciders/systemone.ts`), Gemini on its Decisions API
  (`brain/deciders/gemini.ts`); the chat decider and the checkpoint overseer still go through pi-ai. Every decision
  is recorded with its exact wire request and response. Keep it that way: the debug UI and replay depend on it.
=======
- The overseer and the chat decider go through pi-ai. Jev and h2o are still called on System One's
  wire format directly (`brain/deciders/systemone.ts`). Every decision is recorded with its exact wire request and
  response. Keep it that way: the debug UI and replay depend on it.
>>>>>>> origin/main
- Question ids are never sent to the model, so the question text must carry its whole meaning.
- pi-ai and pi-durable are pinned to 1.5.2, because their APIs change without notice.
- Nothing in this codebase is sacred: replace a dependency that is the wrong fit, and delete code that is
  unused or unlikely to work.
- The words Jev reads (`runs/prompts.json`) and the thresholds code acts on are tuned offline against
  labelled steps (`npm run eval`), never rewritten during a live run. Keep a change only when it wins on
  steps it was not tuned on, and give every decider its own numbers: Jev, h2o and a chat model are
  calibrated differently.
- Never set `allow_motion = true` or run against the real arm unless the person says so.
- Imports of LeRobot stay inside the functions that need them, so armd runs without it.
