---
name: sandwich
description: Pick up slices of bread (or other flat, soft layers) by squeezing their two side edges between the spoons from above, and stack them. Load this before moving food.
---

# Stacking slices with the spoons

The only grip that works: **squeeze the slice's two side edges between the two spoons, from above.** Not on top of
it, not under it.

## Why a careless pinch fails

The moving (right) spoon swings on a hinge. Opened one slice wide, its tip is 2-3 cm further back along the spoons
than the fixed (left) spoon's tip, and with the spoons pointing 50-60° down that puts it about 2.5 cm **higher**.
So when the fixed tip is down beside the slice, the moving spoon is still above the bread and sweeps over its top
when it closes. (These figures are estimates from the hinge's geometry; trust the picture over them.)

Fix it by **rolling the wrist**: a more negative roll (from -90 toward -105) brings the moving spoon's tip down and
the fixed one's up. Level the two tips before closing.

How to tell where a spoon is, with one camera:

- A spoon that moves in **over** the bread while the bread stays still is **above** it.
- A spoon that meets the bread's edge and the bread **moves or dents** is **at its level**. That is the pinch.
- A spoon told to close that stops early (the tool says so) has met something.

## Procedure

1. **Above.** Spoons open wider than the slice (about 40%), pointing as steeply down as the arm can reach there,
   tips well above the bread. Line up from here: the slice between the two tips, clear room on both sides. Only move
   sideways while above everything.
2. **Level the tips.** Roll the wrist about 10° more negative. You will refine this in step 4.
3. **Down beside it.** Lower in steps of 1-2 cm, looking each time, until the fixed (left) tip is beside the top
   slice's left edge, about half a slice below its top face. In a container, keep both spoons inside the walls.
4. **Test the moving spoon.** Close by 3%. If the right spoon slid over the bread, it is still too high: open back,
   roll 5° more negative (or lower 0.5 cm), and test again. If the bread's right edge moved or dented, both spoons are
   at its level.
5. **Pinch lightly.** Use `step_until` to close 2% at a time until the fast vision model says the slice is squeezed
   between the two spoons. Bread crushes: stop at the first yes.
6. **Lift and verify.** Use `step_until` to rise 1 cm at a time until the model says the slice is lifted off what it
   lay on, at most 4 steps. If it never is, open, rise, and start again from step 1 with what you learned; say what
   you will change.
7. **Carry.** Rise until the slice clears everything, then move over the spot. Keep the tilt and roll as they are:
   changing them swings the slice out of the pinch.
8. **Set down.** Lower until the slice rests on the spot (a move that reports it stopped has pressed on something;
   otherwise judge from the picture), open the spoons to about 45%, and rise straight up before moving away.

For a stack: the first slice goes on the spot; each next slice is set down centred on the one before.
