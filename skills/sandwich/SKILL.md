---
name: sandwich
description: Pick up slices of bread (or other flat, soft layers) by squeezing their two side edges between the spoons from above, and stack them. Load this before moving food.
---

# Stacking slices with the spoons

The only grip that works: **squeeze the slice's two side edges between the two spoons, coming down from well above.**
Not on top of it, not under it.

## What goes wrong

- **Going too low.** The spoons end up beside the container's glass or on its floor, and close on glass. The top
  slice is the highest thing there: the spoons never need to go below its top face by more than its own thickness.
  A spoon that stops early when told to close has met something **hard** (glass, the desk, the other spoon). Bread is
  too soft to stop a spoon: it gives. A stall is never the pinch.
- **The moving spoon riding high.** The moving (right) spoon swings on a hinge: opened one slice wide its tip is
  2-3 cm further back along the spoons than the fixed (left) tip, so pointing down it is higher (an estimate; trust
  the picture). A more negative roll (from -90 toward -105) brings the moving tip down and the fixed one up.
- **Fooling yourself.** Ask the fast vision model plain questions about what is visible, never a question that
  contains what you hope ("is it squeezed and held?"). Prefer `choose` with the real alternatives. When its answer
  disagrees with what you expected, believe it and look again. Never carry on a guess.

## Where a spoon is, with one camera

- A spoon that moves in **over** the bread while the bread stays still is **above** it.
- A spoon that meets the bread's edge and the edge **moves or dents** is **at its level**. That is the pinch level.

## Procedure

1. **Way above.** Rise until both spoon tips are clearly above everything (10 cm or more above the bread), pointing
   as steeply down as the arm can reach there, wrist rolled to about -100. Open to about 40%.
2. **Line up from above.** The slice between the two tips with clear room both sides; the tips about half way along
   the slice's side edges. Sideways moves happen here, never lower down.
3. **Come down to the top of the bread, no further.** Lower 1-2 cm at a time. After each step, test the level: close
   by 4%, look, and open back.
   - The right spoon slid over the bread and nothing moved: still above. Lower another step.
   - The bread's right edge moved or dented: this is the level. Stop lowering.
   Use `choose` for the test, with the alternatives "the right spoon is over the top of the bread", "the right spoon
   is touching the bread's right edge", "the right spoon is clear of the bread, to its right". If the tips are within
   2 cm of the desk height the container floor would be at and you have not found the level, stop: you are too low
   or off to one side. Go back to step 1.
4. **Pinch.** At that level, close 2% at a time (`step_until`, question: "Has the bread been pushed narrower between
   the two spoons?") and stop at the first yes, or after 4 steps past where the right spoon first touched.
5. **Lift and verify.** Rise 1 cm at a time (`step_until`, question: "Is there a gap of empty space under the
   bread?"), at most 4 steps. Then `choose`: "the bread is in the air between the spoons", "the bread is lying where
   it was". Only the first answer lets you go on. Otherwise open, go back to step 1, and say what you will change.
6. **Carry.** Rise until the slice clears everything, then move over the spot. Keep tilt and roll as they are:
   changing them swings the slice out of the pinch.
7. **Set down.** Lower until the slice rests on the spot, judged from the picture; open the spoons to about 45%, and
   rise straight up before moving away.

For a stack: the first slice goes on the spot; each next slice is set down centred on the one before.
