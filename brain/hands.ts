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

/** The decision model's yes to "is a spoon covering the thing" counts from here: swept on the arm it read 0.11-0.16 clear, 0.71-0.87 covered. */
const COVERED = 0.5;
/** Closing in: one step of the opening, one shift sideways, and how many looks before giving up. */
const NARROW_PCT = 2;
const SHIFT_CM = 0.7;
const MAX_LOOKS = 16;
const NARROWEST_PCT = 22;
/** Coming down: how far between looks, and how many corrections at one height. */
const STEP_DOWN_CM = 1.2;
const MAX_FIXES = 4;
/** Going down to what the thing lies on: one step, and a step that gets less than this far has met it. */
const FLOOR_STEP_CM = 0.5;
const FLOOR_MET_CM = 0.2;
const OFF_FLOOR_CM = 0.2;
/**
 * How far past first touch the spoons close. The one grip that held closed 6% past it; 11% and more dug into the bread
 * and lost it. And a pinch that closes nearly all of that without being held back is a spoon dragged over the top.
 */
const SQUEEZE_PCT = 5;
const DRAGGED_GAVE = 0.8;
/** A grip is tried by rising this far while armd watches it; held, it goes on up by the rest. */
const TEST_LIFT_CM = 2;
const CLEAR_LIFT_CM = 6;
const HELD_APART_PCT = 0.4;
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
	for (let look = 0; look < MAX_LOOKS; look++) {
		const at = await r.arm();
		const over = await covered(r, what);
		if (over < COVERED) {
			if (at.gripper_pct - NARROW_PCT < NARROWEST_PCT) return { ok: false, why: `nothing covered down to ${at.gripper_pct}%: the ${what} is not between the spoons` };
			await r.grip("open", at.gripper_pct - NARROW_PCT);
			pushed = null;
			continue;
		}
		const side = await whichSpoon(r, what);
		// Covered on the other side right after shifting away from the first: it fills the gap. One step wider is the fit.
		if (side === "both" || (pushed && side !== pushed)) {
			await r.grip("open", at.gripper_pct + NARROW_PCT);
			if (side === "both" && !pushed) await shift(r, -SHIFT_CM / 2);
			const now = await r.arm();
			t.say(`closed in: the ${what} fills the gap at ${at.gripper_pct}%; opened to ${now.gripper_pct}% at pan ${now.pan_deg}°`);
			return { ok: true, why: `centred, spoons ${now.gripper_pct}%` };
		}
		await shift(r, side === "left" ? -SHIFT_CM : SHIFT_CM);
		pushed = side;
		t.say(`${side} spoon over the ${what} at ${at.gripper_pct}% (p ${over}): shifted ${SHIFT_CM} cm ${side}`);
	}
	return { ok: false, why: `not centred after ${MAX_LOOKS} looks` };
}

/**
 * Lowers the centred spoons to `stop_cm`. From above the spoons look further apart than they are at the thing, so they
 * come to cover it on the way down: each step is followed by a look, and a covering spoon is moved off it (left spoon:
 * shift left; right spoon: open; both: open and shift left by half as much, which moves both off). It never goes down
 * with a spoon over the thing.
 */
export async function comeDownBeside(r: Robot, o: { what: string; stop_cm: number }, t: Trace): Promise<{ ok: boolean; why: string }> {
	for (let n = 0; n < 16; n++) {
		let fixes = 0;
		for (;;) {
			const over = await covered(r, o.what);
			if (over < COVERED) break;
			if (fixes++ >= MAX_FIXES) return { ok: false, why: `a spoon still covers the ${o.what} after ${MAX_FIXES} corrections at ${(await r.arm()).height_cm} cm (p ${over})` };
			const side = await whichSpoon(r, o.what);
			if (side !== "left") await r.grip("open", (await r.arm()).gripper_pct + NARROW_PCT);
			if (side !== "right") await shift(r, side === "both" ? -SHIFT_CM / 2 : -SHIFT_CM);
			t.say(`${(await r.arm()).height_cm} cm: ${side} over it (p ${over}): ${side === "left" ? "shifted left" : side === "right" ? "opened" : "opened and shifted left"}`);
		}
		const at = await r.arm();
		if (at.height_cm <= o.stop_cm + 0.05) return { ok: true, why: `at ${at.height_cm} cm, no spoon over the ${o.what}, spoons ${at.gripper_pct}%` };
		const m = await r.move({ height_cm: -Math.min(STEP_DOWN_CM, at.height_cm - o.stop_cm) });
		if (m.result !== "moved") return { ok: true, why: `met something at ${m.arm.height_cm} cm on the way down (${m.result})` };
	}
	return { ok: false, why: "step budget used up on the way down" };
}

/** Lowers until a step makes no headway (the spoons are on what the thing lies on) or `floor_cm`, then eases off. */
async function downToFloor(r: Robot, floor_cm: number, t: Trace): Promise<number> {
	for (let n = 0; n < 12; n++) {
		const at = await r.arm();
		if (at.height_cm <= floor_cm + 0.05) break;
		const m = await r.move({ height_cm: -Math.min(FLOOR_STEP_CM, at.height_cm - floor_cm) }, { speed_dps: 15 });
		if (m.result !== "moved" || at.height_cm - m.arm.height_cm < FLOOR_MET_CM) {
			t.say(`on the floor at ${m.arm.height_cm} cm (${m.result === "moved" ? "no headway" : m.result})`);
			await r.move({ height_cm: OFF_FLOOR_CM }, { speed_dps: 15 });
			break;
		}
	}
	return (await r.arm()).height_cm;
}

export interface Grip {
	/** The fixed spoon's tip above the desk where the grip was taken. */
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
}

/**
 * From above the thing, spoons open wider than it: closes in on it by sight, comes down beside it to what it lies on,
 * pinches its two side edges lightly, and rises a little with armd watching the grip. One try: on a miss it opens,
 * rises clear and says what it felt, for the caller to look and decide.
 */
export async function pick(r: Robot, o: { what: string; hover_cm: number; floor_cm: number }, t: Trace): Promise<PickResult> {
	const t0 = performance.now();
	const done = (ok: boolean, why: string, grip?: Grip): PickResult => (t.say(`${ok ? "picked" : "not picked"}: ${why}`), { ok, why, ...(grip ? { grip } : {}), ms: Math.round(performance.now() - t0) });
	const back = async (open_pct: number) => {
		await r.grip("open", open_pct);
		await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
	};
	const centred = await closeIn(r, o.what, t);
	await t.snap("closed in");
	if (!centred.ok) return done(false, centred.why);
	const down = await comeDownBeside(r, { what: o.what, stop_cm: o.floor_cm + 1.5 }, t);
	t.say(`came down: ${down.why}`);
	if (!down.ok) {
		await t.snap("could not come down clear");
		await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
		return done(false, down.why);
	}
	const height_cm = await downToFloor(r, o.floor_cm, t);
	const open_pct = (await r.arm()).gripper_pct;
	await t.snap("beside it, before the pinch");
	const p = await r.pinch({ max_close_pct: 12, squeeze_pct: SQUEEZE_PCT });
	const info = p.info ?? {};
	await t.snap("after the pinch");
	if (p.result !== "moved") return (await back(open_pct), done(false, `the pinch was stopped: ${p.result}`));
	if (info.met !== "soft") return (await back(open_pct), done(false, info.met === "hard" ? `at ${height_cm} cm the moving spoon met something hard at ${info.touched_pct}%` : `at ${height_cm} cm the spoons closed 12% from ${open_pct}% without meeting the ${o.what}`));
	const gave = ((info.touched_pct ?? 0) - (info.held_pct ?? 0)) / SQUEEZE_PCT;
	t.say(`pinch at ${height_cm} cm: touched ${info.touched_pct}%, holding ${info.held_pct}% (gave ${Math.round(gave * 100)}% of the squeeze)`);
	if (gave >= DRAGGED_GAVE) return (await back(open_pct), done(false, `the pinch at ${height_cm} cm was hardly held back (touched ${info.touched_pct}%, closed on to ${info.held_pct}%): a spoon dragged over the ${o.what}, not against its edge`));
	const up = await r.move({ height_cm: TEST_LIFT_CM }, { speed_dps: 12, watch_grip: true });
	if (up.result !== "moved" || (up.info?.held_apart_end_pct ?? 0) < HELD_APART_PCT) {
		await t.snap("lost on the first lift");
		return (await back(open_pct), done(false, `it slipped out in the first ${TEST_LIFT_CM} cm (${up.result}; held apart ${up.info?.held_apart_end_pct}%)`));
	}
	const more = await r.move({ height_cm: CLEAR_LIFT_CM - TEST_LIFT_CM }, { speed_dps: 20, watch_grip: true });
	await t.snap("lifted");
	if (more.result !== "moved" || (more.info?.held_apart_end_pct ?? 0) < HELD_APART_PCT) return (await back(open_pct), done(false, `it slipped out higher up (${more.result}; held apart ${more.info?.held_apart_end_pct}%)`));
	return done(true, `holding the ${o.what}: gripped at ${height_cm} cm, touched ${info.touched_pct}%, held ${more.arm.gripper_pct}%`, { height_cm, open_pct, touched_pct: info.touched_pct ?? open_pct, held_pct: more.arm.gripper_pct });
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
export async function place(r: Robot, o: { to: Spot; carry_cm: number; down_cm: number; grip: Grip }, t: Trace): Promise<PlaceResult> {
	const t0 = performance.now();
	const done = (ok: boolean, why: string): PlaceResult => (t.say(`${ok ? "placed" : "not placed"}: ${why}`), { ok, why, ms: Math.round(performance.now() - t0) });
	const lost = (m: { result: string; info?: { held_apart_end_pct?: number } }) => m.result.startsWith("stopped: slip") || (m.info?.held_apart_end_pct ?? 1) < HELD_APART_PCT;
	const now = await r.arm();
	if (now.height_cm < o.carry_cm - 0.3) {
		const up = await r.moveTo({ height_cm: o.carry_cm }, { speed_dps: 20, watch_grip: true });
		if (lost(up)) return done(false, `it slipped out while rising to carry (${up.result})`);
	}
	const over = await r.moveTo({ pan_deg: o.to.pan_deg, reach_cm: o.to.reach_cm, height_cm: o.carry_cm }, { speed_dps: 30, watch_grip: true });
	if (lost(over)) return done(false, `it slipped out on the way over (${over.result})`);
	if (over.result !== "moved") return done(false, `the carry stopped: ${over.result}`);
	const low = await r.moveTo({ height_cm: o.down_cm }, { speed_dps: 15, watch_grip: true });
	t.say(`lowered to ${low.arm.height_cm} cm (${low.result})`);
	const release = Math.min(100, o.grip.touched_pct + RELEASE_PAST_PCT);
	await r.grip("open", release);
	const up = await r.move({ height_cm: CLEAR_LIFT_CM }, { speed_dps: 25 });
	await t.snap("after letting go");
	return done(true, `let go at ${low.arm.height_cm} cm over pan ${r1(o.to.pan_deg)}°, reach ${r1(o.to.reach_cm)} cm, spoons to ${r1(release)}%; rose to ${up.arm.height_cm} cm`);
}
