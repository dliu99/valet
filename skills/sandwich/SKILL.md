---
name: sandwich
description: Pick up slices of bread (or other flat, soft layers) by squeezing their two side edges between the spoons from above, and stack them. Load this before moving food.
---

# Stacking slices with the spoons

The only grip: **squeeze the slice's two side edges between the two spoons, coming straight down from above with
the spoons already set to the right opening.**

## What has been seen on the arm (2026-12-02)

- **Set the opening while above, never down in a container.** Closing from wide open while low brought the moving
  spoon in from outside the glass: it pressed on the wall and dragged the whole container. Down low, the spoons only
  ever close a few percent, onto the slice.
- **The window is narrow.** For one slice of sandwich bread in the glass container, 36% put the moving spoon on the
  slice's right edge and 39% put it in the gap between the slice and the glass, with the fixed spoon in the left gap.
  The spoons look further apart from above than they are at the slice: what looks like clear room at 11 cm up is
  barely enough at the slice's level.
- **The two spoon tips are not at the same height.** At roll -90 the moving (right) spoon is the higher one; at
  roll -105 the fixed (left) one is. They are level somewhere between; -97 is the next thing to try. The lower spoon
  meets the container floor first and stops the descent with the other still too high.
- **Height.** With the fixed tip 3.0-3.7 cm above the desk beside a two-slice stack, closing from 39% met the slice
  at about 36%: the slice slid over against the fixed spoon and the gripper's current rose a little. That is the
  pinch.
- **A light pinch does not hold.** Squeezed only 2% past first touch, the slice stayed down when the spoons rose, and
  the spoons closed further on their own as it slipped out. How much more squeeze holds it is not yet known.
- **A 2 cm lift proves nothing in the picture.** The slice looks the same between the spoons whether or not it came
  up. Rise 5 cm or more before judging, and watch the opening: spoons that close further while rising have lost it.
- A spoon that stops well short of where it was sent has met something **hard** (glass, the other spoon). Bread
  gives; it only slows the spoon a little.

## Procedure

1. **Way above, wide.** Tips 10 cm or more above the bread, spoons pointing about 47° down, wrist rolled to about
   -97, spoons open to about 42%: wider than the slice and then some.
2. **Roughly over it.** Move so the slice lies between the two spoons in the picture and the tips are about half
   way along its sides. It does not need to be exact: the next step corrects sideways and the opening.
3. **Come down beside it** with `come_down_beside` (what: "bread"; container: what it lies in, if anything). It
   lowers a step at a time and keeps both spoons off the bread and inside the container. Give a `stop_height_cm` a
   little above where you think the slice's top face is; you will go lower in step 4. If it says it could not get
   clear, rise and fix what it names from above.
4. **Find the level with `pinch`.** It closes until the moving spoon is slowed by the bread.
   - "met something soft ... holding": this is the level and the slice is pinched. Go on.
   - "without meeting anything": the spoons are still above the slice. Run `come_down_beside` again with
     `stop_height_cm` 0.7 cm lower, then `pinch` again. At most 5 times.
   - "did not give": that was glass or the other spoon. Rise and start again from step 1, saying what you change.
5. **Lift and verify** with `lift` (5 cm). Only "something is pinched between them" lets you go on. If it slipped
   out, start again from step 1 with a larger `squeeze_pct` or 0.5 cm lower, and say which.
6. **Carry.** Keep tilt and roll as they are; rise until the slice clears everything, then move over the spot.
7. **Set down.** Lower until the slice rests on the spot, judged from the picture; open the spoons a few percent,
   and rise straight up before moving away.

Ask the fast vision model plain questions about what is visible ("Is a metal spoon covering part of the bread?"):
it sees one thing covering another reliably, and cannot judge "centred" or "aligned". Never carry on a guess.
