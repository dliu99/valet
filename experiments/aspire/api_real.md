# The primitive API on the real arm

A program is Python source that defines `run(robot)`. It runs once on a real SO-101 arm on a real desk. `robot` is the
only way to sense or act. Programs may import `numpy`, `math`, `itertools`, `functools`, `collections`, `statistics`,
`dataclasses` and `typing`. `print` and `robot.log` write to the trace. The names `OBJECT` (and `TARGET`, when the task
has one) are set in the program's globals before it runs; use them instead of spelling the object out.

The primitives are what the arm has: joint readings and servo currents, one wrist camera, inverse kinematics and a
gripper. They contain no strategy: no grasp planner, no retries, no fallbacks.

## Frames and units

World frame: origin at the arm's base on the desk, **x** forward, **y** to the arm's left, **z** up. Metres and
degrees. The desk is the plane z = 0. The shoulder's pan axis is at x = 0.039, y = 0.

**Pitch** is the angle of the jaws below horizontal: 90 points them straight down, 0 straight out. **Roll** is the
wrist roll joint, about -175 to 175. At roll -90 the jaws close across the reach direction (left-right as seen from
the base); at roll 0 they close along it, up-down when the jaws are level.

The **grasp point** is a point between the jaws, about 2 cm from the fixed jaw's inner face toward the moving jaw.
At roll -90 the fixed jaw is on the arm's left of the grasp point and the moving jaw closes toward it from the right.
The jaws open to about 10 cm between the tips.

**Reach.** The arm reaches about 14-40 cm out from the pan axis. Steep pitches are only reachable fairly close in, and
level jaws (pitch 0-10) only from about 26 cm out; high poses far out are not reachable at all. Use `can_reach` to
choose poses instead of guessing.

## Primitives

### `robot.observe() -> dict`

Reads the robot. Does not move it.
- `t`: seconds since the program started
- `joints`: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`, in degrees (gripper in %)
- `gripper`: the jaw reading, 0 closed to about 100 wide open
- `amps`: each servo's current in amps
- `grasp_point`: `[x, y, z]` of the grasp point, from the joint readings
- `pitch_deg`: the jaws' pitch below horizontal
- `frames`: `{"wrist": array}`, 360 x 640 x 3 uint8 RGB

### `robot.localize(text) -> dict`

Asks a small local vision model (h2o-lightning-4b, about 3 s) for the bounding box of `text` (for example
`"the top of the white bottle"`) in the wrist camera's current frame. Only what is in view can be found; move the arm
to look elsewhere. Describe parts as well as whole things when you need them ("the top of ...", "the cap of ...").
The model always draws a box, even for something that is not there: check `confidence` and whether the box is where
you expect.
- `found`, `bbox` `[left, top, right, bottom]` in pixels, `center_px`, `table_xy` (where the ray through the centre
  meets the desk), `confidence` (0 to 1), `joints` (the joint readings the frame was taken at)

At most 10 calls per run.

### `robot.move_to_pose(xyz, pitch_deg, roll_deg=-90, timeout_s=4) -> dict`

Solves inverse kinematics for the grasp point at `xyz` with the given pitch and roll and drives the arm there in joint
space (the path between poses is not a straight line, and the arm moves at up to 60 deg/s per joint). The gripper
keeps its current opening. The move stops early if a joint lags its goal, as when the arm presses on something.
- `status`: `reached`, `stopped` (stopped short: contact, or the arm sagging under load), or `unreachable` (no
  joints reach the pose; the arm does not move)
- `grasp_point`, `pitch_deg`: where it ended up; `error_m`: distance from `xyz`; `goal_joints`

The real arm's height reading can be about 1 cm off, and the camera's 3-D estimates 1-3 cm off. Check results in the
pictures; prefer measurements taken close to the object.

### `robot.set_gripper(pct, timeout_s=3) -> dict`

Opens to `pct` (about 100 wide open), or with `pct` at 5 or less closes until the jaws stop on something.
- `status`: `reached`, `stalled` (stopped on something between the jaws), `timeout` or `error`
- `gripper`: the jaw reading after; `amps`: the gripper servo's current

### `robot.can_reach(xyz, pitch_deg, roll_deg=-90) -> bool`

Whether `move_to_pose` could reach that pose. Does not move the arm and is not traced.

## The wrist camera

The arm's only camera rides on the gripper, looking along the jaws: RGB, no depth, 640 x 360 frames, served upright
(at roll -90, image up is away from the base and image right is the arm's right; with the gripper open the fixed jaw
shows at the bottom left). Frames lag the arm by about 0.7 s; the primitives wait for that.

Helpers, using the fitted camera model and the camera pose the joint readings give (they do not move the arm and are
not traced):
- `robot.pixel_to_world(px, z, joints=None) -> [x, y, z] | None`: where the ray through pixel `px` meets the
  horizontal plane at height `z`.
- `robot.world_to_pixel(xyz, joints=None) -> [u, v] | None`
- `robot.camera_ray(px, joints=None) -> {"origin", "direction"}`

`joints` defaults to the current reading; pass the `joints` a `localize` result carries to reason about its frame.

## Limits

Per run: 60 primitive calls, 10 `localize` calls, 300 s. Past a limit the program is stopped. After the program
returns (or is stopped), the arm parks itself.

## Traces

Every primitive call is recorded: inputs, outputs and status, and the wrist frame after each move, grip and localize
(with the box drawn). There is no other camera: what the wrist camera saw is all there is.
