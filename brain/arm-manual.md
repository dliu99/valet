# The arm: what a planner needs to know

## Body and reach

An SO-101: base pan, shoulder, elbow, wrist flex, wrist roll, and a two-jaw gripper with a metal spoon taped to each
jaw. The spoons reach about 12 cm past the jaws. Positions are given for the **fixed spoon's tip**: `pan_deg`
(rotation about the base; positive is the arm's right), `reach_cm` (horizontal distance from the base axis),
`height_cm` (above the desk, good to about 1 cm). `pitch_deg` is how far the spoons point below horizontal (0 level,
90 straight down); `roll_deg` is the wrist's turn about the spoons' axis (-90 is the usual: the spoons side by side).

Which tilts the arm can hold, by where the fixed spoon's tip is (measured on this arm, 2026-12-02):

| tip height | reach 22 cm | 26 cm | 30 cm | 34 cm | 38 cm |
|---|---|---|---|---|---|
| 20 cm | 20 | 20-30 | 10-30 | 0-30 | 0-30 |
| 16 cm | 30 | 20-40 | 20-40 | 0-40 | 0-40 |
| 12 cm | 30-50 | 30-50 | 20-50 | 0-50 | 0-40 |
| 9 cm | 40-60 | 30-60 | 30-60 | 10-50 | 0-50 |
| 6 cm | 40-70 | 40-70 | 30-60 | 10-60 | 10-50 |

So the spoons never point straight down: the steepest is 60-70°, low and within about 30 cm. High up they can only
point 20-40° down. A move to a pose out of reach is refused with the tilts that would work there; nothing moves. A
move that would put a part of the hand into the desk is refused too.

## The spoons

One spoon is fixed; the other swings on a hinge to open and close. `spoons` sets the opening as a percentage: 10% is
nearly shut (the spoons touch), 36-39% is about one slice of sandwich bread apart at the tips, and past about 50% the
moving spoon swings out of the picture. The spoons close **left-right**: the fixed spoon on the arm's left, the
moving one closing in from the right.

The moving spoon's tip swings back along the spoons as it opens: opened about a slice wide (40%) it is about 3 cm
nearer the base than the fixed spoon's tip (read off pictures, not measured), and the two tips are not at the same
height. At roll
-90 the moving (right) tip is the higher one; at roll -105 the fixed (left) tip is. They are level somewhere between.

## The camera

One camera, on the wrist above the spoons, looking along them. The picture is upright: image up is away from the
base, image right is the arm's right. Both spoons are always in the picture, coming up from the bottom: the fixed
spoon's tip is always at the middle of the picture (about half way across, a quarter to a third of the way down);
the moving spoon is to its right, further right the wider the spoons are open. They do not move in the picture when
the arm moves; everything else does. The picture lags the arm by about 0.7 s (the tools wait for it).

**The camera does not see depth.** What it does show:

- A spoon drawn over a thing is above that thing (or in front of it). A spoon that moves in over the bread without
  the bread moving is above the bread, not beside it.
- The spoons are nearer the camera than what is under them, so from high up they look further apart than they are
  compared with it: spoons that look just outside a slice's edges from 6 cm above it will come down onto it. Leave
  clear room on both sides, and look again as you come down.
- A thing that moves or bends when a spoon closes on it is being touched at the spoon's level.

The fast vision model (`check`) answers plain yes/no questions about what is in the picture well ("Is a slice of
bread lifted off the stack between the spoons?"). It cannot judge a centimetre of alignment: do that yourself from
the picture.
