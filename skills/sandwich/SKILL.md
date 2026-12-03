---
name: sandwich
description: Pick up slices of bread (or other flat, soft layers) with the spoons and set them down or stack them, anywhere on the desk. Load this before moving food.
---

# Moving slices with the spoons

Two tools do the fine work in code and by feel: `pick_up` (from above a slice to holding it) and `set_down`
(carry, lower until the spoons meet what is there, let go). Your part is the part they cannot do: find things in the
picture, bring the open spoons roughly over a slice, choose where each one goes, and decide what to change when a
tool says it failed. Nothing about the desk is known in advance: look.

## Find things

1. Rise to an overview (spoon tips about 18 cm up, pointing 25-30° down) and look. Pan left and right if what you
   need is not in view. Note, for each thing the task names, roughly where it is: which way to pan, how far out.
2. Before the first pick, say where each slice will go and in what order.

## Pick a slice up

1. **Go above it.** Spoon tips 9-10 cm above the desk, pointing about 47° down (as steep as the arm reaches there),
   wrist rolled to -97. Never move sideways lower than this. `pick_up` sets the spoons' opening itself.
2. **Roughly over it.** The fixed (left) spoon about 2 cm to the left of the slice's left edge, the tips about half
   way along the slice's sides. The fixed spoon's tip is at the middle of the picture; it comes down on the spot
   straight below the tip in the picture. A centimetre or two off is fine; `pick_up` corrects sideways and the
   opening, not forward and back.
3. **`pick_up`**, with `walled: true` when the slice lies in a dish or box with walls close around it.
4. If it fails, read what it felt, look at the picture, and change one thing before trying again:
   - "a finger is still over it": you were off to one side, or two slices lie staggered. Re-centre from above; for a
     staggered pile, work at the end where only the top slice lies between the spoons.
   - "closed without meeting it": the slice was not between the spoons. Look again from higher.
   - "slid over it, not against its edge": the slice does not lie flat (leaning on something, or on another slice), or
     a spoon dragged on the surface. Look closely at how it lies.
   - "did not come up": try once more; then grip a little further along the slice.

## Set it down

1. **Choose the place by where the slice will lie, not where the tips are:** it lies between the spoons, half its
   length beyond the tips and half behind. Keep its far edge clear of anything standing there.
2. **`set_down`** with the place's pan and reach (it carries at the height you are at: be at carrying height). To
   stack, give the pan and reach where the slice below was let go (`set_down` reports it) or picked up.
3. The arm cannot carry closer in than about 21 cm from its base at hover height (the manual's table says what it
   reaches): choose places at least that far out.

## What has been seen on the arm

- The grip is by force and holds a slice gripped anywhere along its sides, even 2 cm from one end.
- A slice let go from 3 cm up slides forward off the spoons by a few centimetres. One set down low stays put.
- Two slices in one picture confuse the fast vision model: work with the spoons over one of them only.
- Moving sideways below hover height pushes whatever lies there.
