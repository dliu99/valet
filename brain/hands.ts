import type { Robot } from "./program.ts";

/**
 * What the hand feels, as small motions the planner strings together: down until the spoons rest on something, a
 * pinch by force, a lift that says whether anything came up, and a release. Where to put the spoons, and whether a
 * pinch is worth making, is the planner's to judge from the picture; none of this looks. (Loops that steered on a
 * decision model's yes/no to "is a spoon covering the bread" were tried in their place: they could not see a slice
 * standing on its edge or a second slice in view, and picked up 6 times in 13.)
 */

/**
 * Coming down to whatever is underneath: long steps above `LOW_CM`, short ones below; a step that gets less than
 * `MET_SHARE` of the way has met it, and so has one armd refuses (the desk, or the arm's reach at this tilt). Then it
 * eases off this much. (armd's own contact stops were tried for this as one move: both took the arm starting to move
 * for contact, 10 cm up.)
 */
const LOW_CM = 5;
const STEP_HIGH_CM = 2.5;
const STEP_LOW_CM = 1;
const MET_SHARE = 0.4;
const OFF_FLOOR_CM = 0.3;
/**
 * The pinch is by force: armd closes until the moving spoon is held this far back from where it is sent, and holds
 * there. Grips that carried a slice were held 1.3-1.7% apart; one held 0.7% apart dropped it on the way. It gives up
 * this far past first touch (11% past dug into the bread), and closes at most this far looking for the thing.
 */
const FIRM_PCT = 2;
const PAST_TOUCH_PCT = 8;
const MAX_CLOSE_PCT = 26;
/** At or below this opening the two spoons are on each other (they met at 12.3% and 12.7%). */
const SPOONS_MEET_PCT = 15;
/** The first of a lift is slow, so a grip that will not hold shows before the thing is high; the rest is fast. */
const SLOW_LIFT_CM = 2;
const SLOW_DPS = 12;
const FAST_DPS = 40;
/** After the lift the spoons squeeze again, closing at most this much further: it firms the grip, and feels whether anything is there. */
const FEEL_AGAIN_PCT = 7;
/** Letting go: this far past where the pinch first touched; then this far up. */
const RELEASE_PAST_PCT = 4;
const RELEASE_UP_CM = 4;
const r1 = (v: number) => Math.round(v * 10) / 10;

/** Lowers the spoons straight down until they rest on something, and eases off. What it met, and where it is now. */
export async function lowerToSurface(r: Robot): Promise<{ height_cm: number; said: string }> {
	let fine = 1;
	for (let n = 0; n < 24; n++) {
		const at = await r.arm();
		const step = (at.height_cm > LOW_CM ? STEP_HIGH_CM : STEP_LOW_CM) * fine;
		let refused = "";
		const m = await r.move({ height_cm: -step }, { speed_dps: 25 }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			refused = e.message.slice(0, 90);
			return { result: "refused", arm: at };
		});
		// A refused step moved nothing: the desk (or the arm's reach) is less than a step away. Half the step, down to
		// 2 mm, before calling it the lowest. (Stopping at the first refusal left the tips up to 1 cm above the desk,
		// and a pinch from there passed over a slice lying on it, five times in a row.)
		if (refused) {
			if (step > 0.25) {
				fine /= 2;
				continue;
			}
			return { height_cm: at.height_cm, said: `at ${at.height_cm} cm, as low as armd lets the spoons go here (${refused}): the desk itself, or the arm's reach at this tilt` };
		}
		if (m.result !== "moved" || at.height_cm - m.arm.height_cm < step * MET_SHARE) {
			await r.move({ height_cm: OFF_FLOOR_CM }, { speed_dps: 15 }).catch(() => undefined);
			const now = await r.arm();
			return { height_cm: now.height_cm, said: `the spoons came to rest on something at ${m.arm.height_cm} cm (${m.result === "moved" ? "a step down made no headway" : m.result}) and eased off to ${now.height_cm} cm` };
		}
	}
	const now = await r.arm();
	return { height_cm: now.height_cm, said: `still going down at ${now.height_cm} cm after 24 steps` };
}

export interface Pinch {
	/** firm: holding something that pushes back. nothing: closed without meeting anything. weak: touched, then closed on without resistance building. spoons: closed onto each other. */
	met: "firm" | "nothing" | "weak" | "spoons";
	said: string;
	/** Where it first touched, where it holds, and where it is sent (firm only). */
	touched_pct?: number;
	held_pct?: number;
	sent_pct?: number;
}

/** Closes by force on whatever is between the spoons. Anything but firm, it opens back to where it started. */
export async function pinch(r: Robot): Promise<Pinch> {
	const from = (await r.arm()).gripper_pct;
	const p = await r.pinch({ max_close_pct: MAX_CLOSE_PCT, firm_pct: FIRM_PCT, past_touch_pct: PAST_TOUCH_PCT });
	const i = p.info ?? {};
	if (p.result !== "moved") return { met: "nothing", said: `the pinch was stopped: ${p.result}` };
	if (i.met === "firm" && (i.held_pct ?? 100) <= SPOONS_MEET_PCT) {
		await r.grip("open", from);
		return { met: "spoons", said: `the spoons closed from ${from}% onto each other (${i.held_pct}%): nothing was between them. Opened back to ${from}%` };
	}
	if (i.met === "firm") return { met: "firm", said: `the moving spoon first touched at ${i.touched_pct}% and is held firmly at ${i.held_pct}% (sent ${i.sent_pct}%): something that pushes back is pinched between the spoons`, touched_pct: i.touched_pct ?? from, held_pct: i.held_pct ?? from, sent_pct: i.sent_pct ?? from };
	if (i.met === "weak") return { met: "weak", said: `the moving spoon touched at ${i.touched_pct}% and closed on to ${i.closed_to_pct}% without being held back: it slid over something soft, or along the surface, not against an edge. Opened back to ${from}%` };
	return { met: "nothing", said: `the spoons closed ${MAX_CLOSE_PCT}% from ${from}% without meeting anything. Opened back to ${from}%` };
}

/**
 * Lifts what is pinched to `to_cm`: slowly at first, then fast, then squeezes again in the air. Held means that second
 * squeeze met it; spoons that close on nothing (or onto each other) have lost it, and open back to `open_pct`.
 */
export async function lift(r: Robot, o: { to_cm: number; open_pct: number }): Promise<{ held: boolean; said: string; touched_pct?: number }> {
	const start = await r.arm();
	await r.move({ height_cm: Math.min(SLOW_LIFT_CM, Math.max(0, o.to_cm - start.height_cm)) }, { speed_dps: SLOW_DPS });
	const up = await r.moveTo({ height_cm: o.to_cm, pitch_deg: start.pitch_deg }, { speed_dps: FAST_DPS });
	const again = await r.pinch({ max_close_pct: FEEL_AGAIN_PCT, firm_pct: FIRM_PCT, past_touch_pct: FEEL_AGAIN_PCT });
	const i = again.info ?? {};
	const held = i.met === "firm" && (i.held_pct ?? 0) > SPOONS_MEET_PCT;
	if (!held) await r.grip("open", o.open_pct);
	return held ? { held, said: `lifted to ${up.arm.height_cm} cm; squeezed again in the air and it pushes back at ${i.held_pct}%: it is held`, touched_pct: i.touched_pct ?? up.arm.gripper_pct } : { held, said: `lifted to ${up.arm.height_cm} cm; squeezed again in the air and met ${i.met === "firm" ? "only the other spoon" : "nothing"}: it did not come up, or slipped out on the way. Opened back to ${r1(o.open_pct)}%` };
}

/** Opens just past where the pinch first touched, and rises. */
export async function release(r: Robot, touched_pct: number): Promise<string> {
	const to = Math.min(100, touched_pct + RELEASE_PAST_PCT);
	await r.grip("open", to);
	const up = await r.move({ height_cm: RELEASE_UP_CM }, { speed_dps: FAST_DPS });
	return `opened to ${r1(to)}% and rose to ${up.arm.height_cm} cm`;
}
