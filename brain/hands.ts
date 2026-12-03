import type { Robot } from "./program.ts";

/**
 * Picking up and setting down a soft, flat thing (a slice of bread) with the spoons, as code: the planner names what
 * and where, and these loops run without it. Sideways and the opening are corrected from the one question the decision
 * model answers with a gradient (is a spoon covering the thing); height and the grip are felt through the gripper
 * (armd's pinch, and moves that watch the grip), never judged from the picture.
 */

export interface Spot {
	pan_deg: number;
	reach_cm: number;
}

/** The decision model's yes to "is a spoon covering the thing" counts from here: swept on the arm it read 0.11-0.16 clear, 0.71-0.87 covered. */
const COVERED = 0.5;
/** ...and its yes that the right spoon is outside the container (0.76 falling to 0.2 as the spoons narrowed past the wall). */
const OUTSIDE = 0.6;
/** One correction: sideways, and of the opening; and how many at one height. */
const SHIFT_CM = 0.5;
const WIDEN_PCT = 1.5;
const MAX_FIXES = 5;
/** How far down between looks, well above the thing and near it. */
const STEP_HIGH_CM = 1.6;
const STEP_LOW_CM = 0.8;
const NEAR_CM = 2.5;
/** Feeling for the thing: how far lower after a pinch that met nothing, and after one that slipped. */
const FEEL_DOWN_CM = 0.7;
const SLIP_DOWN_CM = 0.6;
/** A grip is tried by rising this far while armd watches it; held, it goes on up by the rest. */
const TEST_LIFT_CM = 1.5;
const CLEAR_LIFT_CM = 5;
const MAX_GRIPS = 6;
/** How far past where the pinch first touched the spoons open to let go. */
const RELEASE_PAST_PCT = 3;
const DEG = 180 / Math.PI;
const r1 = (v: number) => Math.round(v * 10) / 10;

export interface Trace {
	lines: string[];
	/** Seconds since the routine began, for the line being added. */
	say(line: string): void;
}
export function tracer(log?: (line: string) => void): Trace {
	const t0 = performance.now();
	const lines: string[] = [];
	return {
		lines,
		say(line) {
			const l = `+${((performance.now() - t0) / 1000).toFixed(1)}s ${line}`;
			lines.push(l);
			log?.(l);
		},
	};
}

/**
 * Lowers the open spoons to `stop_cm` so they arrive beside the thing: before each step down it asks whether a spoon
 * covers the thing and corrects (left spoon: shift left; right spoon: open; both: both; right spoon outside the
 * container: narrow). The decision model calls a spoon at the crust "covering", so where the gap is as narrow as a
 * spoon nothing reads clear: from there it goes straight down as it is.
 */
export async function comeDownBeside(r: Robot, o: { what: string; container?: string; stop_cm: number }, t: Trace): Promise<{ ok: boolean; why: string }> {
	let tight = false;
	for (let n = 0; n < 24; n++) {
		const now = await r.arm();
		if (!tight) {
			let widened = false;
			let narrowed = false;
			for (let i = 0; ; i++) {
				const over = await r.check(`Is a metal spoon covering part of the ${o.what} in the picture?`);
				if (over < COVERED) {
					if (!o.container) break;
					const out = await r.check(`Is the right-hand metal spoon outside the ${o.container}, beyond its right wall?`);
					if (out < OUTSIDE) break;
					if (widened || i >= MAX_FIXES) {
						tight = true;
						t.say(`${now.height_cm} cm: tight (right spoon outside p ${out}); straight down from here`);
						break;
					}
					await r.grip("open", (await r.arm()).gripper_pct - WIDEN_PCT);
					narrowed = true;
					t.say(`${now.height_cm} cm: narrowed ${WIDEN_PCT}% (right spoon outside the ${o.container}, p ${out})`);
					continue;
				}
				if (i >= MAX_FIXES) {
					tight = true;
					t.say(`${now.height_cm} cm: still covered after ${MAX_FIXES} corrections (p ${over}); straight down from here`);
					break;
				}
				// Which spoon: the four-way question says "clear" too readily to detect with (it missed frames the yes/no
				// caught), but among left, right and both it picked the true side on every swept frame.
				const which = await r.chooseAll(`Two metal spoons reach up from the bottom of the picture: one on the left, one on the right. Look at where each spoon is against the ${o.what}.`, {
					clear: `Neither spoon covers or touches the ${o.what}: it lies in the open gap between them.`,
					left: `The left-hand spoon covers or touches the ${o.what}.`,
					right: `The right-hand spoon covers or touches the ${o.what}.`,
					both: `Both spoons cover or touch the ${o.what}.`,
				});
				const side = (["left", "right", "both"] as const).reduce((a, b) => ((which[b] ?? 0) > (which[a] ?? 0) ? b : a));
				if (side !== "right") {
					const at = await r.arm();
					await r.move({ pan_deg: -(SHIFT_CM / Math.max(at.reach_cm, 5)) * DEG });
				}
				if (side !== "left") {
					if (narrowed) {
						tight = true;
						t.say(`${now.height_cm} cm: tight (right spoon at the ${o.what}'s edge, and wider it is outside the ${o.container}); straight down from here`);
						break;
					}
					await r.grip("open", (await r.arm()).gripper_pct + WIDEN_PCT);
					widened = true;
				}
				t.say(`${now.height_cm} cm: ${side} spoon${side === "both" ? "s" : ""} over it (p ${over}): ${side === "left" ? `shifted ${SHIFT_CM} cm left` : side === "right" ? `opened ${WIDEN_PCT}%` : `shifted left and opened`}`);
			}
		}
		const at = await r.arm();
		if (at.height_cm <= o.stop_cm + 0.05) return { ok: true, why: `at ${at.height_cm} cm${tight ? " (tight fit)" : ", clear"}, spoons ${at.gripper_pct}%` };
		const step = at.height_cm - o.stop_cm > NEAR_CM ? STEP_HIGH_CM : STEP_LOW_CM;
		const m = await r.move({ height_cm: -Math.min(step, at.height_cm - o.stop_cm) });
		if (m.result !== "moved") return { ok: false, why: `the arm met something at ${m.arm.height_cm} cm on the way down (${m.result})` };
	}
	return { ok: false, why: "step budget used up on the way down" };
}

export interface Grip {
	/** The fixed spoon's tip above the desk where the grip was taken. */
	height_cm: number;
	/** The opening the spoons came down with, where the pinch first touched, and where it holds. */
	open_pct: number;
	touched_pct: number;
	held_pct: number;
	squeeze_pct: number;
}

export interface PickResult {
	ok: boolean;
	why: string;
	grip?: Grip;
	/** How many pinches it took, and what each came to. */
	tries: string[];
	ms: number;
}

/**
 * From above the thing, spoons open wider than it: comes down beside it, then feels for it. A pinch that meets nothing
 * is above it: lower and pinch again. One that holds through a short lift is the grip. One that slips is too high on
 * the thing's edge: open, lower a little, squeeze a little more, and try again. `floor_cm` is as low as the spoons go.
 */
export async function pick(r: Robot, o: { what: string; container?: string; feel_from_cm: number; floor_cm: number; squeeze_pct?: number }, t: Trace): Promise<PickResult> {
	const t0 = performance.now();
	const tries: string[] = [];
	const done = (ok: boolean, why: string, grip?: Grip): PickResult => (t.say(`${ok ? "picked" : "not picked"}: ${why}`), { ok, why, ...(grip ? { grip } : {}), tries, ms: Math.round(performance.now() - t0) });
	const down = await comeDownBeside(r, { what: o.what, ...(o.container ? { container: o.container } : {}), stop_cm: o.feel_from_cm }, t);
	t.say(`came down: ${down.why}`);
	if (!down.ok) return done(false, down.why);
	const open_pct = (await r.arm()).gripper_pct;
	let squeeze = o.squeeze_pct ?? 8;
	for (let n = 1; n <= MAX_GRIPS; n++) {
		const at = await r.arm();
		const p = await r.pinch({ max_close_pct: 12, squeeze_pct: squeeze });
		if (p.result !== "moved") return done(false, `the pinch was stopped: ${p.result}`);
		const info = p.info ?? {};
		if (info.met === "hard") {
			tries.push(`${at.height_cm} cm: hard at ${info.touched_pct}%`);
			return done(false, `at ${at.height_cm} cm the moving spoon met something hard at ${info.touched_pct}% (glass, or the other spoon)`);
		}
		if (info.met !== "soft") {
			tries.push(`${at.height_cm} cm: nothing`);
			t.say(`pinch at ${at.height_cm} cm met nothing: above the ${o.what}`);
			if (at.height_cm - 0.2 <= o.floor_cm) return done(false, `no ${o.what} felt between the spoons down to ${at.height_cm} cm`);
			const m = await r.move({ height_cm: -Math.min(FEEL_DOWN_CM, at.height_cm - o.floor_cm) });
			if (m.result !== "moved") t.say(`lowering stopped at ${m.arm.height_cm} cm (${m.result})`);
			continue;
		}
		// A short rise with armd watching the grip: it stops within a few ticks of the thing slipping out.
		const up = await r.move({ height_cm: TEST_LIFT_CM }, { speed_dps: 12, watch_grip: true });
		const kept = up.result === "moved" && (up.info?.held_apart_end_pct ?? 0) >= 0.4;
		tries.push(`${at.height_cm} cm, squeeze ${squeeze}%: touched ${info.touched_pct}%, held ${info.held_pct}%, ${kept ? "kept" : "slipped"}`);
		t.say(`pinch at ${at.height_cm} cm (squeeze ${squeeze}%): touched ${info.touched_pct}%, holding ${info.held_pct}%; ${kept ? `kept through ${TEST_LIFT_CM} cm` : `slipped (${up.result}, held apart ${up.info?.held_apart_end_pct}%)`}`);
		if (kept) {
			const more = await r.move({ height_cm: CLEAR_LIFT_CM - TEST_LIFT_CM }, { speed_dps: 20, watch_grip: true });
			if (more.result === "moved" && (more.info?.held_apart_end_pct ?? 0) >= 0.4) return done(true, `holding the ${o.what}, lifted to ${more.arm.height_cm} cm`, { height_cm: at.height_cm, open_pct, touched_pct: info.touched_pct ?? at.gripper_pct, held_pct: more.arm.gripper_pct, squeeze_pct: squeeze });
			tries.push(`lost it on the way up (${more.result})`);
			t.say(`lost it higher up: ${more.result}`);
		}
		if (n === MAX_GRIPS) break;
		// Slipped: let go, back down a little lower than this grip was, and squeeze a little more.
		await r.grip("open", open_pct);
		const next = Math.max(o.floor_cm, at.height_cm - SLIP_DOWN_CM);
		const m = await r.moveTo({ height_cm: next }, { speed_dps: 20 });
		if (m.result !== "moved") t.say(`going back down stopped at ${m.arm.height_cm} cm (${m.result})`);
		squeeze = Math.min(14, squeeze + 2);
	}
	await r.grip("open", open_pct);
	return done(false, `no grip held in ${MAX_GRIPS} pinches`);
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
	const lost = (m: { result: string; info?: { held_apart_end_pct?: number } }) => m.result.startsWith("stopped: slip") || (m.info?.held_apart_end_pct ?? 1) < 0.4;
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
	return done(true, `let go at ${low.arm.height_cm} cm over pan ${r1(o.to.pan_deg)}°, reach ${r1(o.to.reach_cm)} cm, spoons to ${r1(release)}%; rose to ${up.arm.height_cm} cm`);
}
