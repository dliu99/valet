import type { Robot } from "./program.ts";

/**
 * What the hand feels, as small motions the planner strings together: down until the jaws rest on something, a pinch
 * by force, a lift that says whether the thing came up, and a release. Where to put the jaws, and whether a pinch is
 * worth making, is the planner's to judge from the picture; none of this looks.
 */

/**
 * Coming down to whatever is underneath: long steps above `LOW_CM`, short ones below; a step that gets less than
 * `MET_SHARE` of the way has met it, and so has one armd refuses (the desk, or the arm's reach at this tilt). Then it
 * eases off this much. (armd's own contact stops were tried for this as one move: both took the arm starting to move
 * for contact, 10 cm up.)
 */
const LOW_CM = 5;
const STEP_HIGH_CM = 2.5;
const STEP_NEAR_CM = 0.5;
const MET_SHARE = 0.4;
/**
 * Spoons flex before they stop the arm, so a step down onto something still makes headway; what shows it is the load
 * on the shoulder and elbow, which rises this far above the least it was on the way down (plastic spoons on the desk:
 * flat at 0.01-0.05 A, then 0.08-0.16 A within 3-5 mm of touching).
 */
const LOAD_RISE_A = 0.06;
/** Below this, the steps are this short, so a touch is felt within a few millimetres. */
const FEEL_BELOW_CM = 3;
const STEP_FEEL_CM = 0.3;
const OFF_FLOOR_CM = 0.2;
/**
 * The pinch is by force: armd closes until the moving jaw is held this far back from where it is sent, and holds
 * there. A bagel half held through its hole slipped out on the lift at 2 and came up at 7, but 7 squeezes its 4 cm
 * wall to about 1.5 cm; firm is in between, and hard is for when firm has let go. It gives up this far past first
 * touch: little for a gentle squeeze, so a soft thing is not crushed; further for the others, since a ring slides
 * along the plate before it is clamped against the other jaw. (40% past touch squeezed a bagel's wall nearly flat
 * looking for a hold that was not there.)
 */
const SQUEEZE = { gentle: { firm_pct: 3, past_touch_pct: 10 }, firm: { firm_pct: 5, past_touch_pct: 22 }, hard: { firm_pct: 7, past_touch_pct: 22 }, max: { firm_pct: 12, past_touch_pct: 30 } } as const;
export type Squeeze = keyof typeof SQUEEZE;
/** At or below this opening the two jaws are on each other, or on something no thicker than a slice (they met at 1.5-2.5%). */
// Spoons meet each other at about 6% (the bare jaws at 1.5-3): a squeeze held there, or a lift that ends there, is
// the spoons pressing on each other. Three "held" lifts in run 3206 were that: the bagel was still on the plate.
const JAWS_MEET_PCT = 9;
/**
 * The first of a lift is slow and short: a grip that will not hold lets go here, and the thing drops this far, flat,
 * instead of from carrying height. Then the rest, fast.
 */
const TEST_LIFT_CM = 1.5;
const SLOW_DPS = 12;
const FAST_DPS = 40;
/** A thing is still held while the moving jaw stays this far short of where it is sent (empty, it gets there). */
const HELD_BACK_PCT = 1.2;
/** Letting go: this far up afterwards. */
const RELEASE_UP_CM = 4;
const r1 = (v: number) => Math.round(v * 10) / 10;

/**
 * Lowers the jaws straight down until they (or what they hold) rest on something. Then it eases off, unless told to
 * `press`: jaws left pressing on a slice drag it together as they close; jaws eased off it slide over it.
 */
export async function lowerToSurface(r: Robot, o: { press?: boolean } = {}): Promise<{ height_cm: number; said: string }> {
	let fine = 1;
	let least = Infinity;
	let felt = 0;
	for (let n = 0; n < 50; n++) {
		const at = await r.arm();
		const step = (at.height_cm > LOW_CM ? STEP_HIGH_CM : at.height_cm > FEEL_BELOW_CM ? STEP_NEAR_CM : STEP_FEEL_CM) * fine;
		let refused = "";
		// Only a descent that is meant to press goes below armd's usual clearance: a ring gripped with the jaw tips
		// pressed on the plate was squeezed out upward, where one gripped a centimetre up held.
		const m = await r.move({ height_cm: -step }, { speed_dps: 25, ...(o.press ? { touch: true } : {}) }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			refused = e.message.slice(0, 110);
			return { result: "refused", arm: at };
		});
		// A refused step moved nothing: the desk (or the arm's reach) is less than a step away. Half the step, down to
		// 2 mm, before calling it the lowest.
		if (refused) {
			if (step > 0.25) {
				fine /= 2;
				continue;
			}
			return { height_cm: at.height_cm, said: `at ${at.height_cm} cm, as low as the arm goes here (${refused}): it met nothing on the way` };
		}
		const load = await r.load();
		if (m.arm.height_cm < LOW_CM) {
			least = Math.min(least, load);
			felt++;
		}
		const pressing = felt >= 3 && load > least + LOAD_RISE_A;
		if (pressing || m.result !== "moved" || at.height_cm - m.arm.height_cm < step * MET_SHARE) {
			if (!o.press) await r.move({ height_cm: OFF_FLOOR_CM }, { speed_dps: 15 }).catch(() => undefined);
			const now = await r.arm();
			const why = pressing ? `the arm's load rose from ${least.toFixed(2)} to ${load.toFixed(2)} A` : m.result === "moved" ? "a step down made no headway" : m.result;
			return { height_cm: now.height_cm, said: `came to rest on something at ${m.arm.height_cm} cm (${why})${o.press ? " and is pressing on it" : ` and eased off to ${now.height_cm} cm`}` };
		}
	}
	const now = await r.arm();
	return { height_cm: now.height_cm, said: `still going down at ${now.height_cm} cm after 50 steps` };
}

export interface Pinch {
	/** firm: holding something that pushes back. shut: the jaws closed onto each other, with at most something thin between. nothing, weak: opened back. */
	met: "firm" | "shut" | "nothing" | "weak";
	said: string;
	/** The opening before the pinch, where it first touched, where it holds, and where it is sent. */
	from_pct: number;
	touched_pct?: number;
	held_pct?: number;
	sent_pct?: number;
}

/**
 * Closes by force on whatever is between the jaws. Firm, it holds. Jaws that close onto each other open back, unless
 * the thing is `thin` (a slice): then they stay shut, since a slice between them feels the same as nothing, and the
 * picture after a small lift is what tells.
 */
export async function pinch(r: Robot, o: { squeeze: Squeeze; thin: boolean }): Promise<Pinch> {
	const from = (await r.arm()).gripper_pct;
	if (o.thin) {
		// A slice wants the jaws shut on it and kept shut, whatever they feel on the way: pressed on a plate they drag.
		const shut = await r.grip("close");
		const stuck = shut.arm.gripper_pct > JAWS_MEET_PCT;
		return { met: "shut", said: stuck ? `the jaws closed from ${r1(from)}% and stopped at ${shut.arm.gripper_pct}%, short of meeting: something thicker than a slice is between them, or they are pressed too hard to close` : `the jaws closed from ${r1(from)}% until they met (${shut.arm.gripper_pct}%) and are staying shut. By feel a slice between them is the same as nothing: the picture after the lift tells`, from_pct: from, held_pct: shut.arm.gripper_pct, sent_pct: 0 };
	}
	const p = await r.pinch({ max_close_pct: from, ...SQUEEZE[o.squeeze] });
	const i = p.info ?? {};
	if (p.result !== "moved") return { met: "nothing", said: `the pinch was stopped: ${p.result}`, from_pct: from };
	if (i.met === "firm" && (i.held_pct ?? 100) > JAWS_MEET_PCT)
		return { met: "firm", said: `the moving jaw first touched at ${i.touched_pct}% and is held firmly at ${i.held_pct}% (sent ${i.sent_pct}%): something that pushes back is pinched between the jaws`, from_pct: from, touched_pct: i.touched_pct ?? from, held_pct: i.held_pct ?? from, sent_pct: i.sent_pct ?? from };
	if (i.met === "firm") {
		await r.grip("open", from);
		return { met: "shut", said: `the jaws closed from ${r1(from)}% onto each other (${i.held_pct}%): nothing thicker than a slice was between them. Opened back to ${r1(from)}%`, from_pct: from };
	}
	if (i.met === "weak") return { met: "weak", said: `the moving jaw touched at ${i.touched_pct}% and closed on to ${i.closed_to_pct}% without being held back: it slid over something soft, not against a side. Opened back to ${r1(from)}%`, from_pct: from };
	return { met: "nothing", said: `the jaws closed from ${r1(from)}% without meeting anything. Opened back to ${r1(from)}%`, from_pct: from };
}

/**
 * Lifts what is pinched to `to_cm`: a short slow test lift first, then the rest fast. Held means the moving jaw is
 * still kept back from where it is sent; jaws that got there have let go, and open back to where they were before the
 * pinch. A slice between shut jaws cannot be felt either way (`grip.met` is shut): that is for the picture.
 */
export async function lift(r: Robot, grip: Pinch, to_cm: number): Promise<{ held: boolean | null; said: string; lost?: "at once" | "on the way" }> {
	const start = await r.arm();
	const test = await r.move({ height_cm: Math.min(TEST_LIFT_CM, Math.max(0, to_cm - start.height_cm)) }, { speed_dps: SLOW_DPS });
	const feels = grip.met === "firm" && grip.sent_pct !== undefined;
	const heldAt = (pct: number) => pct > JAWS_MEET_PCT && pct - (grip.sent_pct ?? 0) >= HELD_BACK_PCT;
	if (feels && !heldAt(test.arm.gripper_pct)) {
		await r.grip("open", grip.from_pct);
		return { held: false, lost: "at once", said: `rose ${TEST_LIFT_CM} cm to ${test.arm.height_cm} cm and the jaws closed on to where they were sent (${test.arm.gripper_pct}%): it slipped out as the lift began, and has dropped back from about ${TEST_LIFT_CM} cm. Opened back to ${r1(grip.from_pct)}%` };
	}
	const up = await riseTo(r, to_cm, start.pitch_deg);
	if (!feels) return { held: null, said: `lifted to ${up.arm.height_cm} cm with the jaws shut (${up.arm.gripper_pct}%). Whether the slice came up is for you to see: it would hang from the jaw tips in the picture` };
	if (!heldAt(up.arm.gripper_pct)) {
		await r.grip("open", grip.from_pct);
		return { held: false, lost: "on the way", said: `lifted to ${up.arm.height_cm} cm, and on the way the jaws closed on to where they were sent (${up.arm.gripper_pct}%): it fell out during the lift. Opened back to ${r1(grip.from_pct)}%` };
	}
	return { held: true, said: `lifted to ${up.arm.height_cm} cm and the moving jaw is still held back at ${up.arm.gripper_pct}% (sent ${r1(grip.sent_pct ?? 0)}%): it is held` };
}

/**
 * Straight up to `to_cm`, keeping the tilt if the arm can hold it that high, and otherwise at the steepest tilt armd
 * says it can (far out, straight down is only reachable low).
 */
export async function riseTo(r: Robot, to_cm: number, pitch_deg: number) {
	try {
		return await r.moveTo({ height_cm: to_cm, pitch_deg }, { speed_dps: FAST_DPS });
	} catch (e) {
		const steepest = /pitches (-?\d+) to (-?\d+)° are reachable/.exec((e as Error).message)?.[2];
		if (steepest !== undefined) return r.moveTo({ height_cm: to_cm, pitch_deg: Number(steepest) }, { speed_dps: FAST_DPS });
		if (!/unreachable|no joints/.test((e as Error).message)) throw e;
	}
	// Close to the base nothing reaches that high: as high as it goes, a couple of centimetres at a time, pointing
	// a little less steeply each time.
	const at = await r.arm();
	let best = at;
	for (let h = at.height_cm + 2, p = pitch_deg; h <= to_cm + 0.01; h += 2, p -= 5) {
		const ok = await r.moveTo({ height_cm: h, pitch_deg: p }, { speed_dps: FAST_DPS }).catch(() => null);
		if (!ok) break;
		best = ok.arm;
	}
	return { result: "moved", arm: best } as Awaited<ReturnType<typeof r.moveTo>>;
}

/** Opens to the opening the jaws had before the pinch, and rises. */
export async function release(r: Robot, open_pct: number): Promise<string> {
	await r.grip("open", open_pct);
	const up = await r.move({ height_cm: RELEASE_UP_CM }, { speed_dps: FAST_DPS });
	return `opened to ${r1(open_pct)}% and rose to ${up.arm.height_cm} cm`;
}

/**
 * Spoons squeezing a piece by two edges, the way the working bread runs did it (run 1259, 2026-12-02): from just above
 * the piece, before every step down, the fast vision model is asked the one question it answers well about spoons and
 * bread ("is a spoon covering part of it": 0.11-0.45 with room either side, 0.69-0.87 with a spoon over it, on 29
 * frames of known truth), and which spoon, and the spoons are moved off it until it says no. Then down beside it by
 * feel, a squeeze, a test lift.
 */
const CLEAR = 0.5;
const NUDGE_CM = 0.7;
const NUDGE_PCT = 2;
const MAX_NUDGES = 6;
const ON_TOP_SHARE = 0.5;
const CLEAR_FROM_ABOVE_CM = 1.5;

type Side = "left" | "right" | "both";
const covered = (r: Robot, what: string) => r.check(`Is a metal spoon covering part of the ${what} in the picture?`);
async function whichSpoon(r: Robot, what: string): Promise<Side> {
	const p = await r.chooseAll(`Two metal spoons reach up from the bottom of the picture: one on the left, one on the right. Look at where each is against the ${what}.`, {
		clear: `Neither covers or touches the ${what}: it lies in the open gap between them.`,
		left: `The left-hand spoon covers or touches the ${what}.`,
		right: `The right-hand spoon covers or touches the ${what}.`,
		both: `Both spoons cover or touch the ${what}.`,
	});
	return (["left", "right", "both"] as const).reduce((a, b) => ((p[b] ?? 0) > (p[a] ?? 0) ? b : a));
}
/**
 * Moves the spoons along the picture's level line, `cm` toward its right. The picture turns with the wrist: at roll -90
 * its right is the arm's right; at -90 + t, it is t degrees round toward the arm's out (measured at -61: the arm's
 * right moved the scene toward the picture's upper left, its out toward the lower left).
 */
async function nudgeAcross(r: Robot, cm: number) {
	const at = await r.arm();
	const t = ((at.roll_deg + 90) * Math.PI) / 180;
	const right = cm * Math.cos(t);
	const out = cm * Math.sin(t);
	await r.move({ pan_deg: (right / Math.max(at.reach_cm, 5)) * (180 / Math.PI), reach_cm: out }, { speed_dps: 20 });
}

/** Gets both spoons off the piece by sight, at the height they are; why not, when it cannot. */
async function clearOfIt(r: Robot, what: string, log: string[]): Promise<string | null> {
	for (let n = 0; ; n++) {
		const p = await covered(r, what);
		if (p <= CLEAR) return null;
		const at = await r.arm();
		if (n >= MAX_NUDGES) return `a spoon is still over the ${what} after ${n} corrections at ${at.height_cm} cm (p ${p})`;
		const side = await whichSpoon(r, what);
		// Only the right spoon moves when the spoons open; the left one moves with the arm.
		if (side !== "left") await r.grip("open", at.gripper_pct + NUDGE_PCT);
		if (side !== "right") {
			const low = at.height_cm < LOW_CM;
			if (low) await r.move({ height_cm: 2 }, { speed_dps: FAST_DPS });
			// The left spoon over it: the spoons go left, so it passes beyond the piece's left edge. Both: half as far.
			await nudgeAcross(r, side === "both" ? -NUDGE_CM / 2 : -NUDGE_CM);
			if (low) await r.moveTo({ height_cm: at.height_cm }, { speed_dps: 20 });
		}
		log.push(`${at.height_cm} cm: the ${side} spoon over it (p ${p}): ${side === "left" ? "moved left" : side === "right" ? "opened" : "opened and moved left"}`);
	}
}

export interface EdgesPick {
	ok: boolean;
	said: string;
	/** On the way down, nothing yet pinched: the spoons are clear of the piece at the height they reached. */
	stage: "clearing" | "down" | "pinch" | "lift" | "held";
	grip?: Pinch;
}

/**
 * Centres the spoons on the piece by sight, from above it (run 1259's close-in): narrows them until a spoon covers it,
 * moves away from that spoon, and goes on until it covers on both sides at once (it fills the gap); then opens for room
 * either side. Needs no measure of the piece or of the spoons.
 */
async function closeIn(r: Robot, what: string, log: string[]): Promise<string | null> {
	let pushed: Side | null = null;
	let stride = 1.4;
	for (let look = 0; look < 16; look++) {
		const at = await r.arm();
		const p = await covered(r, what);
		if (p <= CLEAR) {
			if (at.gripper_pct - NUDGE_PCT < 20) return `nothing covered down to ${at.gripper_pct}%: the ${what} is not between the spoons`;
			await r.grip("open", at.gripper_pct - NUDGE_PCT);
			pushed = null;
			continue;
		}
		const side = await whichSpoon(r, what);
		if (pushed && side !== "both" && side !== pushed && stride > NUDGE_CM) {
			stride = Math.max(NUDGE_CM, stride / 2);
			await nudgeAcross(r, side === "left" ? -stride : stride);
			pushed = side;
			log.push(`${side} spoon over it at ${at.gripper_pct}%: overshot, ${stride} cm back`);
			continue;
		}
		if (side === "both" || (pushed && side !== pushed)) {
			await r.grip("open", at.gripper_pct + ROOM_PCT);
			await nudgeAcross(r, -ROOM_SHIFT_CM);
			log.push(`closed in: it fills the gap at ${at.gripper_pct}%; opened to ${at.gripper_pct + ROOM_PCT}% and moved ${ROOM_SHIFT_CM} cm left for room either side`);
			return null;
		}
		// The left spoon over it: move the spoons left, so it passes the piece's left edge; the right: right.
		await nudgeAcross(r, side === "left" ? -stride : stride);
		pushed = side;
		log.push(`${side} spoon over it at ${at.gripper_pct}% (p ${p}): moved ${stride} cm ${side}`);
	}
	return "not centred after 16 looks";
}
const ROOM_PCT = 6;
const ROOM_SHIFT_CM = 1;

/**
 * Run 1259's pick, as it was: from above the piece with the spoons wide open, before every step down the fast vision
 * model is asked whether a spoon covers the piece and the spoons are moved off it; down to what it lies on by feel; a
 * last look; a light squeeze by force (metal spoons dig in when squeezed hard); a slow lift, and a second squeeze in
 * the air when the spoons are no longer held apart.
 */
/** How far above the desk the spoon tips go to squeeze a piece lying on a plate. */
const GRIP_HEIGHT_CM = 0.5;
const P1259 = { wide_pct: 48, firm_pct: 5, past_touch_pct: 20, max_close_pct: 38, meet_pct: 15, held_apart_pct: 0.4, feel_again_pct: 7 };
export async function edgesPick(r: Robot, o: { what: string; top_cm: number; carry_cm: number; centre?: boolean; ready?: string }): Promise<EdgesPick> {
	const log: string[] = [];
	const said = () => log.join("; ");
	const start = await r.arm();
	const back = async (pct: number) => {
		await r.grip("open", pct);
		await riseTo(r, start.height_cm, start.pitch_deg).catch(() => undefined);
	};
	if (start.gripper_pct < P1259.wide_pct - 2) await r.grip("open", P1259.wide_pct);
	// Straight down to a set height just off the desk, not to the first step that seems to stall (a step that made
	// little headway 3.8 cm up was taken for the plate, and the spoons closed over the bagel). armd refuses a step that
	// would go into the desk; that, or two stalled steps running, ends it sooner.
	let rest = start.height_cm;
	let stalled = 0;
	for (let n = 0; n < 40; n++) {
		const at = await r.arm();
		if (at.height_cm <= GRIP_HEIGHT_CM) break;
		const step = Math.min(at.height_cm > LOW_CM ? STEP_HIGH_CM : 0.8, at.height_cm - GRIP_HEIGHT_CM + 0.05);
		const m = await r.move({ height_cm: -step }, { speed_dps: 20, touch: true }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			return null;
		});
		if (!m) break;
		stalled = at.height_cm - m.arm.height_cm < step * MET_SHARE ? stalled + 1 : 0;
		if (stalled >= 2) break;
	}
	rest = (await r.arm()).height_cm;
	log.push(`down to ${rest} cm`);
	// Low enough? The fast vision model looks; each no takes the spoons a little lower.
	for (let n = 0; n < 3; n++) {
		const low = await r.check(`Two metal spoons reach in from the bottom of the picture toward a ${o.what} on a plate. Are the tips of both spoons down at the plate, level with the bottom of the ${o.what}, rather than hovering above it?`);
		log.push(`"are both spoon tips down at the plate?": p(yes) ${low}`);
		if (low >= 0.5) break;
		const m = await r.move({ height_cm: -0.4 }, { speed_dps: 15, touch: true }).catch(() => null);
		if (!m) break;
		rest = m.arm.height_cm;
	}
	const open_pct = (await r.arm()).gripper_pct;
	if (o.ready) {
		const yes = await r.check(o.ready);
		log.push(`asked "${o.ready}": p(yes) ${yes}`);
		if (yes < 0.5) return (await back(open_pct), { ok: false, stage: "clearing", said: `the fast vision model said no to your question at the bottom. ${said()}` });
	}
	const p = await r.pinch({ max_close_pct: P1259.max_close_pct, firm_pct: P1259.firm_pct, past_touch_pct: P1259.past_touch_pct });
	const i = p.info ?? {};
	if (i.met !== "firm" || (i.held_pct ?? 100) <= P1259.meet_pct) {
		log.push(i.met === "firm" ? `the spoons closed onto each other (${i.held_pct}%): it was not between them` : i.met === "weak" ? `touched at ${i.touched_pct}% and closed on to ${i.closed_to_pct}% without being held back` : `closed from ${open_pct}% without meeting it`);
		return (await back(open_pct), { ok: false, stage: "pinch", said: said() });
	}
	log.push(`pinch at ${rest} cm: touched ${i.touched_pct}%, firm at ${i.held_pct}% (sent ${i.sent_pct}%)`);
	await r.move({ height_cm: 2 }, { speed_dps: SLOW_DPS });
	const up = await riseTo(r, o.carry_cm, start.pitch_deg);
	let held = up.arm.gripper_pct - (i.sent_pct ?? up.arm.gripper_pct) >= P1259.held_apart_pct;
	if (!held) {
		const again = await r.pinch({ max_close_pct: P1259.feel_again_pct, firm_pct: P1259.firm_pct, past_touch_pct: P1259.feel_again_pct });
		held = again.info?.met === "firm" && (again.info?.held_pct ?? 0) > P1259.meet_pct;
	}
	if (!held) return (await back(open_pct), { ok: false, stage: "lift", said: `${said()}; it did not come up` });
	const grip: Pinch = { met: "firm", said: "", from_pct: open_pct, touched_pct: i.touched_pct ?? open_pct, held_pct: up.arm.gripper_pct, sent_pct: i.sent_pct ?? 0 };
	return { ok: true, stage: "held", said: said(), grip };
}
