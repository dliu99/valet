# Agent instructions

- A planner drives the arm (`valet agent`, `brain/agent.ts`): it reads `brain/arm-manual.md`, sees the wrist
  picture after every action and acts through a few direct tools (survey, mark, plan, grab, set_down, go_to, move, jaws,
  lower, pinch, lift, release, check, look, done). It places things by pointing at them in the wrist picture; nothing else
  locates an object. A run is scored by `brain/judge.ts` from pictures of the desk, not by the planner's own word. Decision models answer
  only yes/no, choice and score questions (the agent's `check`). Add capability as a tool or as words in
  the arm manual, not as a script of moves. `armd` is the only process on
  the servo bus; it moves where it is told and only an explicit POST /relax turns torque off.
- Python 3.12, managed with uv. `uv sync` and plain `uv run` uninstall a hand-installed LeRobot,
  so use `uv run --no-sync`.
- Verify an armd change by running it: `uv run --no-sync valet-armd serve --fake --allow-motion`
  and drive it over HTTP, or `uv run --no-sync valet-armd check --fake --allow-motion`.
- The brain is TypeScript on Node 22.19+, run directly with no build step. `npm run check` must
  pass before a brain change is done. Verify a brain change on the real arm, with the person's
  go-ahead, and look at the run in `valet ui`.
- Do not write unit tests, in Python or TypeScript, and do not add test files, test doubles,
  fixtures or a test runner. Verify a change by running the real thing (armd over HTTP with
  `--fake`, or the arm with the person's go-ahead).
- The planner and the chat decider go through pi-ai. Jev and h2o are still called on System One's
  wire format directly (`brain/deciders/systemone.ts`). Every decision is recorded with its exact wire request and
  response. Keep it that way: the debug UI and replay depend on it.
- Question ids are never sent to the model, so the question text must carry its whole meaning.
- pi-ai and pi-durable are pinned to 1.5.2, because their APIs change without notice.
- Nothing in this codebase is sacred: replace a dependency that is the wrong fit, and delete code that is
  unused or unlikely to work.
- Never set `allow_motion = true` or run against the real arm unless the person says so.
- Imports of LeRobot and placo stay inside the functions that need them, so armd runs without them.
