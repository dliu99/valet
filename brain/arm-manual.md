# The arm: what a planner needs to know

## Body and reach

An SO-101: base pan, shoulder, elbow, wrist flex, wrist roll, and a two-jaw gripper. Both jaws wear a black knitted
sleeve. Positions are given for the **fixed jaw's tip**: `pan` (rotation about the base; positive is the arm's right),
`reach` (horizontal distance from the base axis), `height` (above the desk). `pitch` is how far the jaws point below
horizontal (90 is straight down); `roll` is the wrist's turn about the jaws' axis (-90 is the usual).

The arm works with the jaws pointing **down**, coming at things from above. How steeply it can point down depends on
how far out it is: straight down (90°) out to about 22 cm from the base, about 80° at 24-26 cm, 60-70° at 30-34 cm,
50° at 36 cm, and nothing much beyond that. `go_to` always takes the steepest tilt the arm can hold where it is sent.
Closer than about 12 cm to the base it cannot work at all. A move the arm cannot make is refused at once and nothing
moves: choose again.

The jaw tips cannot go lower than a few millimetres above the desk; armd refuses it.

## The gripper

One jaw is fixed; the other swings in to meet it. At roll -90 with the jaws pointing down, the fixed jaw is on the
arm's left and the moving jaw closes toward it from the right: **the jaws close left-right in the picture**.

How far apart the tips are (measured from pictures, good to about half a centimetre): 3 cm at 20%, 5 cm at 35%,
7 cm at 42%, 8.5 cm at 50%. Above about 55% the moving jaw is out of the picture. The jaws are a few centimetres
long and taper to the tip, each about 2 cm across near its end with the sleeve on.

Set the opening **before** coming down (`go_to` takes `jaws_pct`): closing or opening low down sweeps the moving jaw
through whatever is beside it.

## When spoons are fitted

If the picture shows a spoon on each jaw (a white plastic one on the fixed jaw, on the left; a wooden one on the
moving jaw), every position and height is the **spoon tips'**, not the jaws'. They reach about 10 cm past the jaws.
The cyan and magenta lines start at the spoon tips. The tips open to about 13 cm apart at most (6 cm at 34%, 9 cm at
41%, 12 cm at 47%); above 50% the wooden one leaves the picture. The spoons bend under load: they can push and
squeeze hard without hurting anything, and a squeeze holds by their spring. With spoons, take flat pieces (a bagel
half, a slice of bread) by squeezing two opposite edges: `grab` with grip `edges`.

## The camera and the pictures

One camera, on the gripper, looking along the jaws. **The jaws are always in the same place in the picture**: the
fixed jaw's tip left of centre and below the middle (about x 336, y 275 of a 768 x 432 picture), the moving jaw to
its right, closing toward it along a nearly level line. At the usual roll (-90), up in the picture is away from the
base and right is the arm's right. When the wrist turns, the jaws stay put in the picture and the desk turns under
them: a positive `turn_deg` turns the desk clockwise in the picture.

**The picture lies about where a jaw will land.** The camera looks at the jaw tips from about 30° off the vertical, so
a tip that is 5 cm up covers a spot 3 cm away from the one it will come down on. So the picture has **plumb lines**
drawn on it whenever the jaws point down within 16 cm of the desk:

- the **cyan** line runs from the fixed jaw's tip to the spot on the desk straight below it (the ring at its end);
- the **magenta** line does the same for the moving jaw (when it is in view, openings 15-55%);
- the dots along each line are heights above the desk, a centimetre apart, numbered every second one. A jaw coming
  straight down touches a thing 3 cm tall where its line passes the 3 cm dot over that thing.

Read where a jaw will land off its line, never off the jaw itself. The jaws close along the line joining the two
rings.

A tall thing also looks shifted away from the camera: when you point at a spot, give its height (`top_cm`).

## Getting the jaws somewhere: point

`grab`, `set_down` and `go_to` take a point in a picture and put the fixed jaw's tip (or the middle between the jaws)
straight above it. How close that lands depends on how far away the picture was taken:

- from a survey picture, or a mark made from one: within 2-4 cm. Enough to arrive above the right thing.
- from a picture taken looking down from within about 10 cm above the spot: within about half a centimetre.

That is why `grab` and `set_down` take two calls when the spot was pointed at from far: the first goes there and
shows you the close picture, the second, pointed in that picture, does the work. Name the places you will need again
with `mark` while you can see them.

Sideways moves happen high (4 cm or more above whatever is underneath). Low down, move only up and down.

## What the hand feels

- `lower` goes down until the jaws, or what they hold, rest on something, pressing a little as it finds it. It
  reports the height it stopped at.
- `pinch` closes by force and says what it met. Firm means something that pushes back is between the jaws; it does not
  say **what**. A plate's rim, a second thing, or the thing you meant all feel the same, so the picture before the
  pinch has to show each jaw coming down beside what you mean to take and nothing else.
- `lift` rises a little first and feels whether the thing is still held, so a bad grip drops it from 1.5 cm, not from
  10. For a thin slice between shut jaws nothing can be felt: look at the picture.
- `release` opens the jaws to where they were before the pinch, and rises.

## How far to trust things

- The arm's own position: within about 0.5-1 cm.
- Your own reading of a picture: good for what is where and what touches what; poor for centimetres. Point instead of
  estimating a distance.
- The fast vision model (`check`, `choose`): right about plain facts in view ("is the black jaw over the bread?"),
  unreliable about small gaps, depth, and what is held.
