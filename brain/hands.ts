import type { Robot } from "./program.ts";

/**
 * Picking up and setting down a soft, flat thing (a slice of bread) with the spoons, as code: the planner names what
 * and where, and these loops run without it. Sideways and the opening are found by closing in on the thing by sight,
 * with the one question the decision model answers reliably (is a spoon covering it, and which); height and the grip
 * are felt through the arm and the gripper, never judged from the picture.
 */

export interface Spot {
	pan_deg: number;
	reach_cm: number;
}

/**
 * No spoon is over the thing at or below this. On frames whose truth is known, "is a spoon covering it" read 0.17-0.45
 * with room on both sides (higher with a second slice in view) and 0.69-0.87 with a spoon on the bread, including the
 * frame before the pinch that dug in (0.75). A stricter line (0.25) called half the clear frames covered and sent the
 * spoons wandering; naming which bread, or cropping to the spoon tips, read no better.
 */
const CLEAR = 0.5;
/** Room given on each side once the thing fills the gap: this much wider, shifted left by what half of that is at the tips. */
const ROOM_PCT = 6;
const ROOM_SHIFT_CM = 1;
/** Closing in: one step of the opening, one shift sideways, and how many looks before giving up. */
const NARROW_PCT = 2;
const SHIFT_CM = 0.7;
/** The first shift toward a covering spoon is a guess at how far off it is; a shift that overshoots is halved back. */
const FIRST_SHIFT_CM = 1.4;
const MAX_LOOKS = 16;
/** Closing in never carries the spoons further than this from where it began: the thing was put under them, and things stand beside the work. */
const MAX_WANDER_CM = 5;
const NARROWEST_PCT = 22;
/** Coming down: how far between looks, and how many corrections at one height. */
const STEP_DOWN_CM = 1.2;
const MAX_FIXES = 5;
/** Going down to what the thing lies on: one step, and a step that gets less than this far has met it. */
const FLOOR_STEP_CM = 0.5;
const FLOOR_MET_CM = 0.2;
const OFF_FLOOR_CM = 0.2;
/**
 * The pinch is by force: armd closes until the moving spoon is held this far back from where it is sent, and holds
 * there. Grips that carried a slice were held 1.3-1.7% apart; a set 5% past first touch carried one loose when the
 * first of it went on sliding the slice across the towel to the other spoon. It gives up this far past first touch
 * (11% past dug into the bread), and closes at most this far looking for the thing from an opening with room.
 */
const FIRM_PCT = 2;
const PAST_TOUCH_PCT = 8;
const MAX_CLOSE_PCT = 24;
/** A sideways correction of the spoons never adds up to more than this at one look-and-fix: a second slice in view kept one going for 5 cm. */
const MAX_SHIFT_CM = 2;
/** After letting go the spoons rise this far before moving away. */
const CLEAR_LIFT_CM = 6;
/** Spoons held this far from where they were sent are squeezing something. */
const HELD_APART_PCT = 0.4;
/**
 * Whether a slice lying on the bowls came up: moved this far aside (to the left unless the caller says otherwise), a
 * spoon still "covering bread" is carrying it (0.82 on the one held frame so far), and a slice left behind is no longer
 * under the spoons.
 */
const CHECK_ASIDE_CM = 8;
const CARRIED = 0.5;
/** How far past where the pinch first touched the spoons open to let go. */
const RELEASE_PAST_PCT = 3;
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
const covered = (r: Robot, what: string) => r.check(`Is a metal spoon covering part of the ${what} in the picture?`);
/** Which spoon covers it. The four-way question says "clear" too readily to detect with, but among the three it picked the true side on every swept frame. */
async function whichSpoon(r: Robot, what: string): Promise<Side> {
	const p = await r.chooseAll(`Two metal spoons reach up from the bottom of the picture: one on the left, one on the right. Look at where each spoon is against the ${what}.`, {
		clear: `Neither spoon covers or touches the ${what}: it lies in the open gap between them.`,
		left: `The left-hand spoon covers or touches the ${what}.`,
		right: `The right-hand spoon covers or touches the ${what}.`,
		both: `Both spoons cover or touch the ${what}.`,
	});
	return (["left", "right", "both"] as const).reduce((a, b) => ((p[b] ?? 0) > (p[a] ?? 0) ? b : a));
}
const shift = async (r: Robot, cm: number) => {
	const at = await r.arm();
	await r.move({ pan_deg: (cm / Math.max(at.reach_cm, 5)) * DEG });
};

/**
 * Closes in on the thing by sight, at the height the arm is: narrows the spoons until one covers it, shifts away from
 * that one, and goes on until it is covered on both sides at once; then opens one step. The thing is then in the middle
 * of the gap with the spoons just wider than it looks from here. ("No spoon covers it" alone is true anywhere in a wide
 * gap: a descent from there landed one spoon outside the container and the other on the bread.)
 */
export async function closeIn(r: Robot, what: string, t: Trace): Promise<{ ok: boolean; why: string }> {
	let pushed: Side | null = null;
	let stride = FIRST_SHIFT_CM;
	const from = await r.arm();
	for (let look = 0; look < MAX_LOOKS; look++) {
		const at = await r.arm();
		if ((Math.abs(at.pan_deg - from.pan_deg) / DEG) * at.reach_cm > MAX_WANDER_CM) return { ok: false, why: `the ${what} is not within ${MAX_WANDER_CM} cm of where the spoons began` };
		const over = await covered(r, what);
		if (over <= CLEAR) {
			if (at.gripper_pct - NARROW_PCT < NARROWEST_PCT) return { ok: false, why: `nothing covered down to ${at.gripper_pct}%: the ${what} is not between the spoons` };
			await r.grip("open", at.gripper_pct - NARROW_PCT);
			pushed = null;
			continue;
		}
		const side = await whichSpoon(r, what);
		// Covered on the other side right after a long shift: it overshot. Half as far back.
		if (pushed && side !== "both" && side !== pushed && stride > SHIFT_CM) {
			stride = Math.max(SHIFT_CM, stride / 2);
			await shift(r, side === "left" ? -stride : stride);
			pushed = side;
			t.say(`${side} spoon over the ${what} now (p ${over}): overshot, ${stride} cm back`);
			continue;
		}
		// Covered on the other side right after a short shift away from the first: it fills the gap.
		if (side === "both" || (pushed && side !== pushed)) {
			// Plenty of room on both sides: opening moves only the right spoon, so the arm shifts left by half of it.
			await r.grip("open", at.gripper_pct + ROOM_PCT);
			await shift(r, -ROOM_SHIFT_CM);
			const now = await r.arm();
			t.say(`closed in: the ${what} fills the gap at ${at.gripper_pct}%; opened to ${now.gripper_pct}% and shifted ${ROOM_SHIFT_CM} cm left for room on both sides (pan ${now.pan_deg}°)`);
			return { ok: true, why: `centred, spoons ${now.gripper_pct}%` };
		}
		await shift(r, side === "left" ? -stride : stride);
		pushed = side;
		t.say(`${side} spoon over the ${what} at ${at.gripper_pct}% (p ${over}): shifted ${stride} cm ${side}`);
	}
	return { ok: false, why: `not centred after ${MAX_LOOKS} looks` };
}

/**
 * Lowers the centred spoons to `stop_cm`. From above the spoons look further apart than they are at the thing, so they
 * come to cover it on the way down: each step is followed by a look, and a covering spoon is moved off it (left spoon:
 * shift left; right spoon: open; both: open and shift left by half as much, which moves both off). It never goes down
 * with a spoon over the thing.
 */
/** Moves the spoons off the thing until the decision model is sure neither is over it; why not, when it cannot. */
async function makeClear(r: Robot, what: string, t: Trace): Promise<string | null> {
	let shifted = 0;
	for (let fixes = 0; ; fixes++) {
		const over = await covered(r, what);
		if (over <= CLEAR) return null;
		const at = await r.arm();
		if (fixes >= MAX_FIXES || shifted >= MAX_SHIFT_CM) return `a spoon is still over the ${what}, or too close to tell, after ${fixes} corrections at ${at.height_cm} cm (p ${over})`;
		const side = await whichSpoon(r, what);
		if (side !== "left") await r.grip("open", at.gripper_pct + NARROW_PCT);
		if (side !== "right") {
			await shift(r, side === "both" ? -SHIFT_CM / 2 : -SHIFT_CM);
			shifted += side === "both" ? SHIFT_CM / 2 : SHIFT_CM;
		}
		t.say(`${at.height_cm} cm: ${side} over it (p ${over}): ${side === "left" ? "shifted left" : side === "right" ? "opened" : "opened and shifted left"}`);
	}
}

export async function comeDownBeside(r: Robot, o: { what: string; stop_cm: number }, t: Trace): Promise<{ ok: boolean; why: string }> {
	for (let n = 0; n < 16; n++) {
		const stuck = await makeClear(r, o.what, t);
		if (stuck) return { ok: false, why: stuck };
		const at = await r.arm();
		if (at.height_cm <= o.stop_cm + 0.05) return { ok: true, why: `at ${at.height_cm} cm, no spoon over the ${o.what}, spoons ${at.gripper_pct}%` };
		// Half of what is left each time, and the last stretch in one: closed in with room, the spoons stay clear on the
		// way down (they touched the bread at 38-40% where it had filled the gap at 40% from above).
		const left = at.height_cm - o.stop_cm;
		const m = await r.move({ height_cm: -(left > STEP_DOWN_CM * 2 ? left / 2 : left) });
		if (m.result !== "moved") return { ok: true, why: `met something at ${m.arm.height_cm} cm on the way down (${m.result})` };
	}
	return { ok: false, why: "step budget used up on the way down" };
}

/** Lowers until a step makes no headway (the spoons are on what the thing lies on) or `floor_cm`, then eases off. */
async function downToFloor(r: Robot, floor_cm: number, t: Trace): Promise<number> {
	for (let n = 0; n < 12; n++) {
		const at = await r.arm();
		if (at.height_cm <= floor_cm + 0.05) break;
		// armd refusing to go lower (the desk, or the arm's reach at this tilt) is the floor too.
		const m = await r.move({ height_cm: -Math.min(FLOOR_STEP_CM, at.height_cm - floor_cm) }, { speed_dps: 15 }).catch((e: Error) => {
			if (!e.message.startsWith("refused")) throw e;
			return { result: e.message.slice(0, 60), arm: at };
		});
		if (m.result !== "moved" || at.height_cm - m.arm.height_cm < FLOOR_MET_CM) {
			t.say(`on the floor at ${m.arm.height_cm} cm (${m.result === "moved" ? "no headway" : m.result})`);
			await r.move({ height_cm: OFF_FLOOR_CM }, { speed_dps: 15 });
			break;
		}
	}
	return (await r.arm()).height_cm;
}

export interface Grip {
	/** Where the grip was taken: the fixed spoon's tip around the arm and above the desk. */
	spot: Spot;
	height_cm: number;
	/** The opening the spoons came down with, where the pinch first touched, and where it holds. */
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

/**
 * From above the thing, spoons open wider than it: closes in on it by sight, comes down beside it to what it lies on,
 * pinches its two side edges lightly, and rises a little with armd watching the grip. One try: on a miss it opens,
 * rises clear and says what it felt, for the caller to look and decide.
 */
export async function pick(r: Robot, o: { what: string; hover_cm: number; floor_cm: number; aside_cm?: number; centred?: boolean }, t: Trace): Promise<PickResult> {
	const t0 = performance.now();
	const phases: Record<string, number> = {};
	let mark = t0;
	const phase = (name: string) => {
		phases[name] = r1((performance.now() - mark) / 1000);
		mark = performance.now();
	};
	const done = (ok: boolean, why: string, grip?: Grip): PickResult => (t.say(`${ok ? "picked" : "not picked"}: ${why}`), { ok, why, ...(grip ? { grip } : {}), ms: Math.round(performance.now() - t0), phases });
	const back = async (open_pct: number) => {
		await r.grip("open", open_pct);
		await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
	};
	// The spoons put the thing here themselves, with this opening: centred already, unless the first look says otherwise.
	if (!o.centred || (await covered(r, o.what)) > CLEAR) {
		const centred = await closeIn(r, o.what, t);
		await t.snap("closed in");
		if (!centred.ok) return done(false, centred.why);
	}
	phase("centre");
	const down = await comeDownBeside(r, { what: o.what, stop_cm: o.floor_cm + 1.5 }, t);
	t.say(`came down: ${down.why}`);
	phase("down");
	if (!down.ok) {
		await t.snap("could not come down clear");
		await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
		return done(false, down.why);
	}
	const height_cm = await downToFloor(r, o.floor_cm, t);
	// The last look, where it counts: the spoons close only when the decision model is sure neither is over the thing.
	const stuck = await makeClear(r, o.what, t);
	const beside = await r.arm();
	const open_pct = beside.gripper_pct;
	const spot = { pan_deg: beside.pan_deg, reach_cm: beside.reach_cm };
	await t.snap("beside it, before the pinch");
	phase("floor");
	if (stuck) return (await back(open_pct), done(false, `not pinched: ${stuck}`));
	const p = await r.pinch({ max_close_pct: MAX_CLOSE_PCT, firm_pct: FIRM_PCT, past_touch_pct: PAST_TOUCH_PCT });
	const info = p.info ?? {};
	await t.snap("after the pinch");
	phase("pinch");
	if (p.result !== "moved") return (await back(open_pct), done(false, `the pinch was stopped: ${p.result}`));
	if (info.met !== "firm")
		return (await back(open_pct), done(false, info.met === "weak" ? `at ${height_cm} cm the moving spoon touched at ${info.touched_pct}% and closed on to ${info.closed_to_pct}% without being held back: it slid over the ${o.what}, not against its edge` : `at ${height_cm} cm the spoons closed ${MAX_CLOSE_PCT}% from ${open_pct}% without meeting the ${o.what}`));
	t.say(`pinch at ${height_cm} cm: touched ${info.touched_pct}%, firm at ${info.held_pct}% (sent ${info.sent_pct}%)`);
	const up = await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 15 });
	await t.snap("lifted");
	// Spoons still held apart are squeezing it. Spoons that have closed to where they were sent may still carry it,
	// lying on their bowls (a slice held that way was dropped by taking this for a slip): then the picture decides,
	// after a move aside that leaves a slice that stayed down behind.
	const apart = r1(up.arm.gripper_pct - (info.sent_pct ?? up.arm.gripper_pct));
	let held = apart >= HELD_APART_PCT;
	let how = `spoons held ${apart}% apart`;
	if (!held) {
		const aside = o.aside_cm ?? -CHECK_ASIDE_CM;
		await shift(r, aside);
		const over = await covered(r, o.what);
		await t.snap("moved aside to see whether it came along");
		held = over >= CARRIED;
		how = `spoons not held apart (${apart}%); ${Math.abs(aside)} cm aside, ${held ? `the ${o.what} is still at the spoons` : `no ${o.what} at the spoons`} (p ${over})`;
		if (!held) await shift(r, -aside);
	}
	phase("lift");
	if (!held) return (await back(open_pct), done(false, `it did not come up: ${how}`));
	return done(true, `holding the ${o.what}: gripped at ${height_cm} cm, touched ${info.touched_pct}%; ${how}`, { spot, height_cm, open_pct, touched_pct: info.touched_pct ?? open_pct, held_pct: up.arm.gripper_pct });
}

export interface PlaceResult {
	ok: boolean;
	why: string;
	ms: number;
}

/**
 * Carries what the spoons hold to `to` at `carry_cm`, lowers it to `down_cm`, opens just past where the pinch first
 * touched, and rises straight up. armd watches the grip on the way: a thing that slips out stops the carry.
 */
export async function place(r: Robot, o: { to: Spot; carry_cm: number; down_cm: number; pitch_deg?: number; grip: Grip }, t: Trace): Promise<PlaceResult> {
	const t0 = performance.now();
	const done = (ok: boolean, why: string): PlaceResult => (t.say(`${ok ? "placed" : "not placed"}: ${why}`), { ok, why, ms: Math.round(performance.now() - t0) });
	const now = await r.arm();
	if (now.height_cm < o.carry_cm - 0.3) await r.moveTo({ height_cm: o.carry_cm }, { speed_dps: 20 });
	// The tilt this place needs (close in and low, a steeper one) is taken on the way over, so it comes down straight.
	const over = await r.moveTo({ pan_deg: o.to.pan_deg, reach_cm: o.to.reach_cm, height_cm: o.carry_cm, ...(o.pitch_deg !== undefined ? { pitch_deg: o.pitch_deg } : {}) }, { speed_dps: 30 });
	if (over.result !== "moved") return done(false, `the carry stopped: ${over.result}`);
	await t.snap("over the place");
	// Close in and low the arm cannot hold this tilt: let go from the lowest height it reaches here instead.
	let low: Awaited<ReturnType<Robot["moveTo"]>> | undefined;
	for (let up = 0; !low && up <= 2.4; up += 0.8) {
		try {
			low = await r.moveTo({ height_cm: o.down_cm + up }, { speed_dps: 15 });
		} catch (e) {
			if (!String((e as Error).message).startsWith("refused")) throw e;
		}
	}
	if (!low) return done(false, `the arm cannot lower to ${o.down_cm}-${o.down_cm + 2.4} cm here at this tilt`);
	t.say(`lowered to ${low.arm.height_cm} cm (${low.result})`);
	const release = Math.min(100, o.grip.touched_pct + RELEASE_PAST_PCT);
	await r.grip("open", release);
	const up = await r.move({ height_cm: CLEAR_LIFT_CM }, { speed_dps: 25 });
	await t.snap("after letting go");
	return done(true, `let go at ${low.arm.height_cm} cm over pan ${r1(o.to.pan_deg)}°, reach ${r1(o.to.reach_cm)} cm, spoons to ${r1(release)}%; rose to ${up.arm.height_cm} cm`);
}
