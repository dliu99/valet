import type { Robot } from "./program.ts";

/**
 * Picking up and setting down a soft, flat thing (a slice of bread) with the hand's two fingers (the spoons), as
 * code. The planner brings the open fingers roughly over the thing and names it; these loops do the rest without it
 * and say what they felt when they fail. Nothing here knows the desk: sideways and the opening are found by sight,
 * with the one question the decision model answers reliably (is a finger covering the thing, and which); the surface
 * the thing lies on, the grip and the set-down are felt through the arm and the gripper.
 */

export interface Spot {
	pan_deg: number;
	reach_cm: number;
}

/** What the decision model is told it is looking at: the fingers of this hand, and the thing. */
export interface Scene {
	what: string;
	fingers: string;
}

/**
 * No finger is over the thing at or below this. On 29 frames whose truth is known, "is a spoon covering it" read
 * 0.11-0.45 with room on both sides and 0.69-0.87 with a spoon on the bread, including the frame before a pinch that
 * dug in (0.75). The four-way choice alone called 5 of 12 covered frames clear, so it only says which side.
 */
const CLEAR = 0.5;
/** Closing in: one step of the opening, one shift sideways, the first (longer) shift, and when to give up. */
const NARROW_PCT = 2;
const SHIFT_CM = 0.7;
const FIRST_SHIFT_CM = 1.4;
const MAX_LOOKS = 16;
const NARROWEST_PCT = 22;
const MAX_WANDER_CM = 5;
/** Room given on each side once the thing fills the gap: this much wider, shifted left by what half of that is at the tips. */
const ROOM_PCT = 6;
const ROOM_SHIFT_CM = 1;
/** A look-and-fix moves the fingers at most this many times, and no further sideways than this. */
const MAX_FIXES = 5;
const MAX_SHIFT_CM = 2;
/**
 * Coming down to whatever the thing lies on: long steps above `LOW_CM`, short ones below; then it eases off this much.
 * Below `LOW_CM` a sideways correction would push the thing: the fingers rise `RETRY_UP_CM` to make it.
 */
const OFF_FLOOR_CM = 0.3;
const LOW_CM = 5;
const STEP_HIGH_CM = 2.5;
const STEP_LOW_CM = 1;
const MET_SHARE = 0.4;
/** With no width known, the fingers start this wide: wider than a slice of bread and then some. */
const WIDE_PCT = 48;
/** A finger found over the thing low down is corrected from this far above. */
const RETRY_UP_CM = 3;
/**
 * The pinch is by force: armd closes until the moving finger is held this far back from where it is sent, and holds
 * there. Grips that carried a slice were held 1.3-1.7% apart. It gives up this far past first touch (11% past dug into
 * the bread), and closes at most this far looking for the thing.
 */
const FIRM_PCT = 2;
/** At or below this opening the two fingers are on each other (they met at 12.3% and 12.7%). */
const FINGERS_MEET_PCT = 15;
const PAST_TOUCH_PCT = 8;
const MAX_CLOSE_PCT = 26;
/** The first of a lift is slow, so a grip that will not hold shows before the thing is high; the rest is fast. */
const SLOW_LIFT_CM = 2;
const SLOW_DPS = 12;
const FAST_DPS = 40;
/** Fingers held this far from where they were sent are squeezing something. */
const HELD_APART_PCT = 0.4;
/**
 * Fingers no longer held apart after the lift may still carry the slice, lying loose on the spoons: a second pinch in
 * the air closes at most this much further and feels whether anything is there. (A look after moving aside called a
 * slice left on the towel "still at the fingers": the other spoon had moved over it.)
 */
const FEEL_AGAIN_PCT = 7;
/** Letting go: this far past where the pinch first touched; then this far up before anything else. */
const RELEASE_PAST_PCT = 3;
const CLEAR_LIFT_CM = 6;
const DEG = 180 / Math.PI;
const r1 = (v: number) => Math.round(v * 10) / 10;

export interface Trace {
	lines: string[];
	say(line: string): void;
	/** Keeps the wrist picture now with the trace, for reading a run back. */
	snap(label: string): Promise<void>;
}
export function tracer(snap: (label: string) => Promise<void> = async () => {}, log?: (line: string) => void): Trace {
	const t0 = performance.now();
	const lines: string[] = [];
	return {
		lines,
		say(line) {
			const l = `+${((performance.now() - t0) / 1000).toFixed(1)}s ${line}`;
			lines.push(l);
			log?.(l);
		},
		snap,
	};
}

type Side = "left" | "right" | "both";
const covered = (r: Robot, s: Scene) => r.check(`Is a ${s.fingers} covering part of the ${s.what} in the picture?`);
async function whichFinger(r: Robot, s: Scene): Promise<Side> {
	const p = await r.chooseAll(`Two ${s.fingers}s reach up from the bottom of the picture: one on the left, one on the right. Look at where each is against the ${s.what}.`, {
		clear: `Neither covers or touches the ${s.what}: it lies in the open gap between them.`,
		left: `The left-hand one covers or touches the ${s.what}.`,
		right: `The right-hand one covers or touches the ${s.what}.`,
		both: `Both cover or touch the ${s.what}.`,
	});
	return (["left", "right", "both"] as const).reduce((a, b) => ((p[b] ?? 0) > (p[a] ?? 0) ? b : a));
}
const shift = async (r: Robot, cm: number) => {
	const at = await r.arm();
	await r.move({ pan_deg: (cm / Math.max(at.reach_cm, 5)) * DEG });
};

/**
 * Closes in on the thing by sight, at the height the arm is: narrows the fingers until one covers it, shifts away
 * from that one, and goes on until it is covered on both sides at once; then opens for room on both sides. For a thing
 * with walls close around it, where "no finger covers it" alone can leave one finger outside the wall.
 */
export async function closeIn(r: Robot, s: Scene, t: Trace): Promise<{ ok: boolean; why: string }> {
	let pushed: Side | null = null;
	let stride = FIRST_SHIFT_CM;
	const from = await r.arm();
	for (let look = 0; look < MAX_LOOKS; look++) {
		const at = await r.arm();
		if ((Math.abs(at.pan_deg - from.pan_deg) / DEG) * at.reach_cm > MAX_WANDER_CM) return { ok: false, why: `the ${s.what} is not within ${MAX_WANDER_CM} cm of where the fingers began` };
		const over = await covered(r, s);
		if (over <= CLEAR) {
			if (at.gripper_pct - NARROW_PCT < NARROWEST_PCT) return { ok: false, why: `nothing covered down to ${at.gripper_pct}%: the ${s.what} is not between the fingers` };
			// Always the small step: at twice this, it took the bread to fill the gap at 32.8% when it is 36-40% wide.
			await r.grip("open", at.gripper_pct - NARROW_PCT);
			pushed = null;
			continue;
		}
		const side = await whichFinger(r, s);
		// Covered on the other side right after a long shift: it overshot. Half as far back.
		if (pushed && side !== "both" && side !== pushed && stride > SHIFT_CM) {
			stride = Math.max(SHIFT_CM, stride / 2);
			await shift(r, side === "left" ? -stride : stride);
			pushed = side;
			t.say(`${side} finger over the ${s.what} now (p ${over}): overshot, ${stride} cm back`);
			continue;
		}
		// Covered on the other side right after a short shift away from the first: it fills the gap.
		if (side === "both" || (pushed && side !== pushed)) {
			// Opening moves only the right finger, so the arm shifts left by half of it.
			await r.grip("open", at.gripper_pct + ROOM_PCT);
			await shift(r, -ROOM_SHIFT_CM);
			const now = await r.arm();
			t.say(`closed in: the ${s.what} fills the gap at ${at.gripper_pct}%; opened to ${now.gripper_pct}% and shifted ${ROOM_SHIFT_CM} cm left for room on both sides (pan ${now.pan_deg}°)`);
			return { ok: true, why: `centred, fingers ${now.gripper_pct}%` };
		}
		await shift(r, side === "left" ? -stride : stride);
		pushed = side;
		t.say(`${side} finger over the ${s.what} at ${at.gripper_pct}% (p ${over}): shifted ${stride} cm ${side}`);
	}
	return { ok: false, why: `not centred after ${MAX_LOOKS} looks` };
}

/** Moves the fingers off the thing until the decision model says neither is over it; why not, when it cannot. */
async function makeClear(r: Robot, s: Scene, t: Trace): Promise<string | null> {
	let shifted = 0;
	for (let fixes = 0; ; fixes++) {
		const over = await covered(r, s);
		if (over <= CLEAR) return null;
		const at = await r.arm();
		if (fixes >= MAX_FIXES || shifted >= MAX_SHIFT_CM) return `a finger is still over the ${s.what} after ${fixes} corrections at ${at.height_cm} cm (p ${over})`;
		const side = await whichFinger(r, s);
		if (side !== "left") await r.grip("open", at.gripper_pct + NARROW_PCT);
		if (side !== "right") {
			// Low down a sideways move drags the thing along (it did, three times in a row): up, across, and back.
			const low = at.height_cm < LOW_CM;
			if (low) await r.move({ height_cm: RETRY_UP_CM }, { speed_dps: FAST_DPS });
			await shift(r, side === "both" ? -SHIFT_CM / 2 : -SHIFT_CM);
			if (low) await r.moveTo({ height_cm: at.height_cm }, { speed_dps: 25 });
			shifted += side === "both" ? SHIFT_CM / 2 : SHIFT_CM;
		}
		t.say(`${at.height_cm} cm: ${side} over it (p ${over}): ${side === "left" ? "shifted left" : side === "right" ? "opened" : "opened and shifted left"}`);
	}
}

/**
 * Down to whatever is underneath, a step at a time: a step that gets less than `MET_SHARE` of the way has met it, and
 * so has one armd refuses (the desk, or the arm's reach at this tilt). Returns the height it stopped at. (armd's own
 * contact stops were tried for this as one move: both took the arm starting to move for contact, 10 cm up.)
 */
async function lowerToSurface(r: Robot, t: Trace): Promise<number> {
	for (let n = 0; n < 16; n++) {
		const at = await r.arm();
		const step = at.height_cm > LOW_CM ? STEP_HIGH_CM : STEP_LOW_CM;
		const m = await r.move({ height_cm: -step }, { speed_dps: 25 }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			return { result: e.message.slice(0, 70), arm: at };
		});
		if (m.result !== "moved" || at.height_cm - m.arm.height_cm < step * MET_SHARE) {
			t.say(`on the surface at ${m.arm.height_cm} cm (${m.result === "moved" ? "no headway" : m.result})`);
			return m.arm.height_cm;
		}
	}
	return (await r.arm()).height_cm;
}

/**
 * Lowers the open fingers to whatever the thing lies on, looking before every step: from above the fingers look
 * further apart than they are at the thing, so they come to cover it on the way, and it never goes down with a finger
 * over the thing. (Looking only at the start, half way and at the bottom let a bad position through to the bottom.)
 * The surface is where a step stops short, or armd refuses to go lower. Returns the height just off it.
 */
async function comeDownToSurface(r: Robot, s: Scene, t: Trace): Promise<{ ok: boolean; why: string; height_cm: number }> {
	for (let n = 0; n < 16; n++) {
		const stuck = await makeClear(r, s, t);
		const at = await r.arm();
		if (stuck) return { ok: false, why: stuck, height_cm: at.height_cm };
		const step = at.height_cm > LOW_CM ? STEP_HIGH_CM : STEP_LOW_CM;
		const m = await r.move({ height_cm: -step }, { speed_dps: 25 }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			return { result: e.message.slice(0, 70), arm: at };
		});
		if (m.result !== "moved" || at.height_cm - m.arm.height_cm < step * MET_SHARE) {
			if (m.result === "moved" || m.result.startsWith("stopped")) await r.move({ height_cm: OFF_FLOOR_CM }, { speed_dps: 15 }).catch(() => undefined);
			const now = await r.arm();
			t.say(`on the surface at ${m.arm.height_cm} cm (${m.result === "moved" ? "no headway" : m.result}); eased off to ${now.height_cm} cm`);
			return { ok: true, why: `surface at ${m.arm.height_cm} cm`, height_cm: now.height_cm };
		}
	}
	return { ok: false, why: "no surface met on the way down", height_cm: (await r.arm()).height_cm };
}

export interface Grip {
	/** Where the grip was taken: the fixed finger's tip around the arm and above the desk. */
	spot: Spot;
	height_cm: number;
	/** The opening the fingers came down with, where the pinch first touched, and where it holds. */
	open_pct: number;
	touched_pct: number;
	held_pct: number;
}

export interface PickResult {
	ok: boolean;
	why: string;
	grip?: Grip;
	ms: number;
	/** Seconds spent in each part, to see where a pick's time goes. */
	phases: Record<string, number>;
}

export interface PickOptions extends Scene {
	/** The thing has walls close around it (it lies in a dish): fit the opening to it before going down. */
	walled?: boolean;
	/** How wide the thing is, as the opening where a pinch first touched one like it: the fingers then start just wider. */
	width_pct?: number;
}

/**
 * From above the thing with the fingers open wider than it: gets both fingers clear of it by sight, comes down beside
 * it to what it lies on, pinches its two side edges by force, and lifts back to where it started. One try: on a miss it
 * opens, rises and says what it felt, for the caller to look and decide.
 */
export async function pick(r: Robot, o: PickOptions, t: Trace): Promise<PickResult> {
	const t0 = performance.now();
	const phases: Record<string, number> = {};
	let mark = t0;
	const phase = (name: string) => {
		phases[name] = r1((performance.now() - mark) / 1000);
		mark = performance.now();
	};
	const start = await r.arm();
	const done = (ok: boolean, why: string, grip?: Grip): PickResult => (t.say(`${ok ? "picked" : "not picked"}: ${why}`), { ok, why, ...(grip ? { grip } : {}), ms: Math.round(performance.now() - t0), phases });
	const back = async (open_pct: number) => {
		await r.grip("open", open_pct);
		await r.moveTo({ height_cm: start.height_cm, pitch_deg: start.pitch_deg }, { speed_dps: FAST_DPS });
	};
	// The opening is this routine's to set: just wider than a thing whose width a pinch has felt before; fitted by
	// sight to one with walls close around it; otherwise wide.
	if (o.width_pct !== undefined) await r.grip("open", Math.min(100, o.width_pct + ROOM_PCT));
	else if (o.walled) {
		const centred = await closeIn(r, o, t);
		await t.snap("closed in");
		if (!centred.ok) return done(false, centred.why);
	} else await r.grip("open", WIDE_PCT);
	phase("centre");
	const down = await comeDownToSurface(r, o, t);
	phase("down");
	if (!down.ok) {
		await t.snap("could not come down clear");
		await back((await r.arm()).gripper_pct);
		return done(false, down.why);
	}
	// The last look, where it counts: the fingers close only when the decision model says neither is over the thing.
	const stuck = await makeClear(r, o, t);
	const beside = await r.arm();
	const open_pct = beside.gripper_pct;
	const spot = { pan_deg: beside.pan_deg, reach_cm: beside.reach_cm };
	await t.snap("beside it, before the pinch");
	phase("check");
	if (stuck) return (await back(open_pct), done(false, `not pinched: ${stuck}`));
	const p = await r.pinch({ max_close_pct: MAX_CLOSE_PCT, firm_pct: FIRM_PCT, past_touch_pct: PAST_TOUCH_PCT });
	const info = p.info ?? {};
	await t.snap("after the pinch");
	phase("pinch");
	if (p.result !== "moved") return (await back(open_pct), done(false, `the pinch was stopped: ${p.result}`));
	// The fingers meet each other near 12%: a "firm" contact down there is the other finger, not the thing.
	if (info.met === "firm" && (info.held_pct ?? 100) <= FINGERS_MEET_PCT) {
		return (await back(open_pct), done(false, `at ${down.height_cm} cm the fingers closed from ${open_pct}% onto each other (${info.held_pct}%) without meeting the ${o.what}: it was not between them`));
	}
	if (info.met !== "firm")
		return (await back(open_pct), done(false, info.met === "weak" ? `at ${down.height_cm} cm the moving finger touched at ${info.touched_pct}% and closed on to ${info.closed_to_pct}% without being held back: it slid over the ${o.what}, or along the surface, not against its edge` : `at ${down.height_cm} cm the fingers closed ${MAX_CLOSE_PCT}% from ${open_pct}% without meeting the ${o.what}`));
	t.say(`pinch at ${down.height_cm} cm: touched ${info.touched_pct}%, firm at ${info.held_pct}% (sent ${info.sent_pct}%)`);
	await r.move({ height_cm: SLOW_LIFT_CM }, { speed_dps: SLOW_DPS });
	const up = await r.moveTo({ height_cm: start.height_cm, pitch_deg: start.pitch_deg }, { speed_dps: FAST_DPS });
	await t.snap("lifted");
	// Fingers still held apart are squeezing it. Fingers that have closed to where they were sent may still carry it
	// lying loose on the spoons: a second pinch, in the air, feels for it.
	const apart = r1(up.arm.gripper_pct - (info.sent_pct ?? up.arm.gripper_pct));
	let held = apart >= HELD_APART_PCT;
	let how = `fingers held ${apart}% apart`;
	if (!held) {
		const again = await r.pinch({ max_close_pct: FEEL_AGAIN_PCT, firm_pct: FIRM_PCT, past_touch_pct: FEEL_AGAIN_PCT });
		held = again.info?.met === "firm";
		how = `fingers not held apart after the lift (${apart}%); a second pinch in the air ${held ? `met it at ${again.info?.touched_pct}%` : "met nothing"}`;
		await t.snap("felt again in the air");
	}
	phase("lift");
	if (!held) return (await back(open_pct), done(false, `it did not come up: ${how}`));
	return done(true, `holding the ${o.what}: gripped at ${down.height_cm} cm, touched ${info.touched_pct}%; ${how}`, { spot, height_cm: down.height_cm, open_pct, touched_pct: info.touched_pct ?? open_pct, held_pct: up.arm.gripper_pct });
}

export interface PlaceResult {
	ok: boolean;
	why: string;
	/** Where it was let go: for picking it up again, or setting the next one on it. */
	spot?: Spot;
	height_cm?: number;
	ms: number;
}

/**
 * Sets down what the fingers hold: over `to` when given (at the height the arm is), then down until the fingers meet
 * what is there, or the arm can go no lower at this tilt; opens just past where the pinch first touched, and rises
 * straight up. The surface is felt, not known: the desk, a dish's floor, and a stack (which strips the slice up off the
 * fingers as they pass beside it) all end the same way.
 */
export async function place(r: Robot, o: { to?: Spot; touched_pct: number }, t: Trace): Promise<PlaceResult> {
	const t0 = performance.now();
	const done = (ok: boolean, why: string, at?: { spot: Spot; height_cm: number }): PlaceResult => (t.say(`${ok ? "set down" : "not set down"}: ${why}`), { ok, why, ...(at ?? {}), ms: Math.round(performance.now() - t0) });
	if (o.to) {
		const over = await r.moveTo({ pan_deg: o.to.pan_deg, reach_cm: o.to.reach_cm }, { speed_dps: FAST_DPS });
		if (over.result !== "moved") return done(false, `the carry stopped: ${over.result}`);
	}
	await t.snap("over the place");
	const height = await lowerToSurface(r, t);
	const low = await r.arm();
	const release = Math.min(100, o.touched_pct + RELEASE_PAST_PCT);
	await r.grip("open", release);
	const up = await r.move({ height_cm: CLEAR_LIFT_CM }, { speed_dps: FAST_DPS });
	await t.snap("after letting go");
	return done(true, `let go at ${height} cm at pan ${r1(low.pan_deg)}°, reach ${r1(low.reach_cm)} cm; fingers to ${r1(release)}%; rose to ${up.arm.height_cm} cm`, { spot: { pan_deg: low.pan_deg, reach_cm: low.reach_cm }, height_cm: low.height_cm });
}
