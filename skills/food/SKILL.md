---
name: food
description: Carry food between plates and put layered food together (a sandwich, a filled bagel, a burger) with the two jaws. Load this before planning any task that moves food.
---

# Moving and assembling food with the jaws

The jaws take one thing at a time, from above, and set it down where you aim it. They cannot turn a thing over,
spread it, or slide under it. Every piece ends up the way up it was picked.

## Working out the task

- A filled thing is built bottom to top on the plate it is meant to end on: the base first, each filling onto it, the
  lid last. Build it in place; do not build it elsewhere and carry it whole.
- Which half is the base and which the lid: the lid is the one lying crust or seeds up (domed, brown); the base is the
  one lying cut side up (pale, flat). If both lie the same way up, use them as they lie and say so.
- Count plates and pieces the way the person would, from the survey pictures, and say how you counted.
- When a piece is going to have something put on it, **mark its middle from a close picture, with its height**: right
  after you set it down, or, if it was already there, by going to look at it (`go_to`, 10 cm up) before you fetch the
  piece that goes on it. For a ring, mark the middle of its hole; `top_cm` is the height of the stack so far (a bagel
  half is about 2.5 cm; a slice adds almost nothing). A piece is then set down on that mark in one `set_down`: the
  held piece hides too much of the view to point well once you are carrying it.
- Heights matter. The camera sees everything at a slant, so a spot pointed at with the wrong `top_cm` is missed by
  about half the error: a stack 3 cm tall pointed at as if it were on the desk is missed by 1-2 cm.

## One piece: grab, grab, set_down, set_down

1. `grab` it, pointing at it in the survey picture (or by its mark). Give `what`: its plain name, as a stranger would
   call it in the picture. The arm goes to hover over it and shows a close picture with the plumb lines.
2. In that picture, `grab` again, pointing exactly. The fast vision model checks that each jaw is over what it should
   be; then it comes down, pinches, test-lifts and carries the piece up.
3. `set_down` on the mark of where it goes. The arm carries it there and shows the picture.
4. In that picture, `set_down` again, pointing exactly. It lowers until the piece rests, lets go and rises.
5. Look at the picture: is the piece where you meant? Mark it if something goes on it, tick the step, and send the
   next `grab` in the same reply.

## With spoons: grip "edges" for a bagel half, bread, anything flat and firm

Top down, in two calls:

1. `grab` pointing at the two edges in the survey picture: the arm goes to hover above the piece.
2. `grab` again, pointing at the middle of its left edge (x, y) and the middle of its right edge (x2, y2) in that
   close picture, with `top_cm` its height (about 2.5 for a bagel half). The two points can be on a slant: the wrist
   turns so the spoons close along the line between them. Choose the line across the piece's **middle** that has flat
   surface beside both ends (away from a plate's raised rim, away from the other piece). The opening is worked out to
   put each tip about 1.2 cm outside its edge. From 4 cm above the piece the hand takes over: before every step down
   the fast vision model checks that no spoon is over the piece and moves them off it if one is; then it comes down
   beside it, squeezes hard and lifts. It says where it stopped if it fails.

**A piece against a rim or another piece cannot be squeezed there**: the spoon on that side comes down on the rim
(it is raised), pushes the plate, and the squeeze misses. The spoons with their bowls need about 2 cm of flat floor
beside each edge. If no line across the middle has that on both ends, `push` the piece toward open floor first: point
at a spot on the floor just beside the piece on the rim side, and at where that spot should go (3-4 cm toward the
plate's middle). Then grab it.

**Levelling the spoons is yours.** The two tips are not always at one height: one can ride up on the piece's crust
while the other is down on the plate, and the squeeze then catches the top of the piece and it slips out. Each grab
shows a picture taken at the bottom, just before the squeeze. If a tip is on the piece, or clearly higher than the
other, the next grab passes `turn_deg`: negative (-5 to -10) lowers the moving (right, wooden) tip and raises the fixed
(left) one; positive does the opposite. The turn stays for later grabs; turn back when it is no longer needed.

With spoons, use `edges` for every bagel half, whichever way up; never `ring`. The squeeze must cross the piece's
**middle** (its widest line): squeezed across a chord off to one side, it swings down about the spoons and drops. If the
middle is out of reach, say so and move to a piece that is not, or take the piece by a line across its middle the other
way (`turn_deg`); never settle for an off-centre chord.

A piece pushed against another, or against the plate's rim, leaves no room for a tip on that side: take the other
piece first, or point at two edges across the other way and pass `turn_deg` so the tips close across that line.

## A ring (bagel half, doughnut): grip "ring"

Point at **the middle of the hole's opening** and give `top_cm` the ring's height (about 2.5 for a bagel half). The
fixed jaw goes down the hole; the moving jaw comes down outside the ring and squeezes the ring's wall against it.

- The hole is seen at a slant, so the cyan ring (drawn at the height you gave, at the top of the hole) can look as if
  it sat on the hole's far edge when it is right. Do not chase it: if the grab reports that the jaw landed on the
  bread and not down the hole, then point again, a little further toward the side it missed on.
- Before the second `grab`, look at the **magenta ring**: that is where the moving jaw comes down. It must be over
  clear, flat plate, about 1-2 cm outside the ring: not on the ring itself, not on the plate's raised rim (a pinch
  that catches the rim lifts the plate), not on another piece. If it is over the ring, give a wider `jaws_pct` (the
  default 36% suits a 4 cm wall); over the rim, a narrower one. If what lies under it is in the way, pass `turn_deg`
  to swing the desk under the jaws until clear plate lies there.
- Held like this the ring hangs from one side, tilted. That is fine. Its hole is where the fixed jaw is: `set_down`
  puts the hole over the spot you point at.

## A thin slice (deli meat, cheese): grip "slice" (with jaws or spoons)

Point at **the middle of the slice**. Both jaws come down on it, about 5 cm apart, press, and drag it into a fold
between them as they shut.

- Before the second `grab`, check that both rings (cyan and magenta) lie **on the slice**, each a centimetre or more
  inside its edge. If one is off it, point so that both are on.
- A slice cannot be felt between shut jaws. In the picture after the lift, the slice hangs from the jaw tips as a
  pale fold, and the place where it lay is bare. If it still lies there, it was not gathered: `grab` again, pointing
  so the rings sit further onto it.
- `set_down` on the marked middle of the base it goes on, with `top_cm` the base's height. It lands folded, not flat.
  Most of it should lie on the base; a fold over the edge is acceptable, a slice on the plate beside the base is not.

## A solid piece narrower than the jaws open (a roll, a wedge): grip "block"

Point at its middle and give `jaws_pct` about 2 cm wider than it is (3 cm at 20%, 5 cm at 35%, 8.5 cm at 50%). Both
rings should lie on the plate just outside it, either side.

## Setting a piece on a stack

`set_down` on the mark of the piece underneath, `top_cm` its height. In the close picture the held piece hides part
of the view: use the plumb lines and what shows of the piece underneath. Afterwards the picture is taken from a few
centimetres up: is it sitting on the piece below, roughly centred?

## When it goes wrong

- Not held after the lift: the piece has moved. Look where it is now before pointing again.
- The plate moved or came up: you pinched its rim. `release`, and take the piece with the moving jaw over flat plate.
- A piece dropped on the way: find it with `survey`, and pick it up from where it lies.
- Three failures on one piece: mark the step failed and finish the rest.
