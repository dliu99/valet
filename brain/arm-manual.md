# The arm: what a planner needs to know

## Body and reach

An SO-101: base pan, shoulder, elbow, wrist flex, wrist roll, and a two-jaw gripper. Positions are given for the
**fixed jaw's tip**: `pan_deg` (rotation about the base; positive is the arm's right), `reach_cm` (horizontal distance
from the base axis), `height_cm` (above the desk). `pitch_deg` is how far the jaws point below horizontal (0 level,
90 straight down); `roll_deg` is the wrist's turn about the jaws' axis (about ±175° from its middle).

Which tilts the arm can hold, by distance out (jaw tips 4-8 cm above the desk):

| reach | pitches reachable |
|---|---|
| 12-14 cm | 60-90 |
| 16-18 cm | 40/50-90 |
| 20 cm | 30-90 |
| 22-24 cm | 10/20-90 |
| 26-28 cm | 0-80 |
| 30-34 cm | -10 to 60-70 |
| 36 cm | -10 to 50 |

So: **level jaws only work from about 26 cm out; straight down only works within about 25 cm.** Higher up the range
shrinks: far out and high is out of reach. A move to a pose out of reach is refused with the tilts that would work
there; nothing moves.

How low the jaw tips can go (every part of the gripper and camera kept off the desk, roll -90):

| reach | level (0) | 10 | 20 | 30-90 |
|---|---|---|---|---|
| 22 cm | 11 cm | 7 cm | 1.2 cm | 1 cm |
| 24 cm | 9 cm | 4 cm | 1 cm | 1 cm |
| 26 cm | 7 cm | 1.8 cm | 1 cm | 1 cm |
| 28 cm | 3.5 cm | 1.8 cm | 1 cm | 1 cm |
| 30-36 cm | 3.2 cm | 1.8 cm | 1 cm | 1 cm |

Close in, level jaws cannot come low: the forearm slopes down toward the jaws and the wrist bends back only about
100°. Far out, level jaws still stop about 3 cm up, because the gripper's body hangs below the tips; tilting them
10-20° down lets the tips reach 1-2 cm. A move that would put a part into the desk is refused, nothing moves, and
the refusal lists how low the tips may come there at each tilt. Moves run in a straight line when the usual swing
would dip into the desk on the way.

## The gripper

The jaw tips open to about 10 cm apart at 85%. One jaw is fixed (wrapped in a grey knitted sleeve); the other swings
in to meet it. With the wrist at roll -90 (the usual), the jaws close **left-right** as seen from the base: pointing
down, the fixed jaw is on the arm's left and the moving jaw closes from the right; held level, they close left-right
around an upright object. At roll 0 with level jaws they close up-down (for flat things lying on the desk).

Closing stops on whatever is between the jaws: the grip then reads `holding`; `empty` means it closed on nothing.

**The camera turns with the wrist.** At roll -90 it rides above the jaws; after a half turn (roll +90) it hangs about
7 cm below the jaw tips (level jaws). armd refuses any move that would put the camera, the jaws or the wrist into
the desk, and says which part and how low it would come.

## The camera

One camera, on the gripper above the jaws, looking along them. At roll -90 the picture is upright: image up is away
from the base, image right is the arm's right. With the jaws open only the fixed jaw shows, at the bottom left; the
opening is to its right. Close to an object the camera sees its upper part and the jaw tips; it does not see depth.
The picture lags the arm by about 0.7 s (the tools wait for it).

## How far to trust the numbers

- The arm's own position: within about 0.5-1 cm.
- Positions measured by the camera (find_object, locate): often 1-3 cm off, and heights from the camera tend to read
  low. Confirm in the picture, and correct in small steps once the jaws are near the object.

## How to grip, the way a person would

- **Upright object far enough out (about 28 cm or more): from the side.** Level jaws (pitch 0-10), roll -90, at about
  the object's middle height (or 2-3 cm below the top of a short one). Come in a few cm short of it on the base side,
  check in the picture that it is centred between the jaws, slide straight out until it is deep between them, close,
  and lift. This is the grip to use when the object will be turned or tipped.
- **Upright object close in (under about 26 cm): from above.** Steep jaws (60-90), open, centred above the object,
  then straight down to below its top (about the upper half), close, lift. Sideways moves with the jaws down at the
  object's height shove it over: line up from above, then descend.
- **Object in the wrong place for the grip you need:** pick it up the easy way and set it down where the right grip
  works (for a side grip, farther out), then grip it again.
- **Turning a held object upside down:** it must be held from the side with level jaws. Grip it low (2-3 cm up), so
  that after the turn more of it hangs below the jaws than the camera does (about 7 cm); otherwise the camera reaches
  the desk first and armd stops the descent with the object still in the air. Lift it clear by more than its height,
  roll the wrist 180°, set it down, open, and back off upward.
- **Setting down:** use `set_down`: it lowers slowly and stops at the first light touch, without letting go. A normal
  move that ends high has not necessarily touched anything: the arm sags under load and a refused move does not
  move. Open only once it has touched (check the picture), then rise before moving sideways. A tall object on a narrow
  end (a bottle on its cap) tips if let go above the desk.
- After closing, check the grip reads `holding`; after lifting, check the object rides with the jaws.

## Flat things and the spoons (sandwich layers)

With spoons fitted to the jaws, flat things (a slice of bread or meat) are picked by `slide_under`: level spoons,
opened up-down, the lower one skims in just above the desk from the base side, then they close gently and lift.
It needs the slice about 28 cm or more out (level jaws). To stack: `find_target` the stack, `carry_to_target`, then
`place_on_stack` (down to a light touch, open, back off). Stack in the order asked (bread, meat, bread), and check the
picture after each layer that it landed on the stack.
