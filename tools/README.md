# Tools

Helpers used while tuning valet on the real arm. Run them from the repo root; their output goes under the ignored `runs/`.

- `mixed.sh "white box:right" "glass pill jar:left" ...`: one pick, move and place goal (`valet do`) per
  `object:side` pair, after any running goal ends; prints one line per step.
- `calib.py capture | fit` (`uv run --no-sync python tools/calib.py ...`): moves the arm through set poses and saves
  frames to `tools/calib/`. It then fits the wrist camera from table features seen across views; `REAL_CAMERA` in
  `src/valet/armd/locate.py` came from it.
