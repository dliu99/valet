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
3. **Come down beside it, spoons open.** Lower 1-2 cm at a time, looking each time, until the tips are level with
   the top slice's side edges. Do not close on the way down, not even to test. If the tips come within 2 cm of where
   the container's floor would be, you are too low: go back to step 1.
4. **Confirm the position before closing anything.** Both must hold, each asked with `choose`:
   - the left spoon: "left of the bread's left edge, not over the bread" (against "over the bread" and "touching the
     glass");
   - the right spoon: "right of the bread's right edge, not over the bread" (against "over the bread" and "touching
     the glass").
   If either fails, rise to step 1's height and line up again. Closing from a wrong position only pushes the bread.
   Then pinch: close 2% at a time (`step_until`, question: "Has the bread been pushed narrower between the two
   spoons?") and stop at the first yes.
5. **Lift and verify.** Rise 1 cm at a time (`step_until`, question: "Is there a gap of empty space under the
   bread?"), at most 4 steps. Then `choose`: "the bread is in the air between the spoons", "the bread is lying where
   it was". Only the first answer lets you go on. Otherwise open, go back to step 1, and say what you will change.
6. **Carry.** Rise until the slice clears everything, then move over the spot. Keep tilt and roll as they are:
   changing them swings the slice out of the pinch.
7. **Set down.** Lower until the slice rests on the spot, judged from the picture; open the spoons to about 45%, and
   rise straight up before moving away.

For a stack: the first slice goes on the spot; each next slice is set down centred on the one before.
