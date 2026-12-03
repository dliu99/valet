# Tools

Helpers used while tuning valet on the real arm. Run them from the repo root.

## Reading runs

- `node tools/endat.ts <run>`: when a run ended.

## Camera and geometry

These are Python tools. Run them with `uv run --no-sync python tools/<name>.py`. Nothing in the brain uses the camera
model they fit and check; `experiments/aspire` does.

- `calib.py capture | fit`: moves the arm through set poses and saves frames to `tools/calib/`. It then fits the wrist camera from table features seen across views; `REAL_CAMERA` in `src/valet/armd/locate.py` came from it.
- `validate.py`: compares where the camera model puts the cap seen in earlier views with where the grasp found the bottle.
- `tipcheck.py`: compares where the camera model puts the grasp point with where the fixed jaw tip shows in the picture.
- `pts.py <height_cm> u,v ...`: table-plane points for pixels of the wrist picture, from the running arm server.
- `size.py l t r b`: a bottle's size and axis from one box.
- `grab.py image l t r b out.jpg`: GrabCut inside a loose box.
- `reach.py`: which pitches reach each reach and height, within the arm's real joint limits.
