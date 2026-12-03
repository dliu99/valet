/**
 * Picking up and setting down by geometry, for a planner that names things (planner.ts). The model chooses what to
 * move where; this code works out how: which tilt reaches, how wide to open (the moving jaw swings on a hinge, so its
 * spoon rises as it opens: armd's /jaws says where both ends would be), where to stand so the thing sits between them,
 * how low to go, and whether the grip held (the gripper's own reading, not a picture).
 */
import type { Robot } from "./program.ts";
import { goTo } from "./skills.ts";

/** A thing on the desk as an overview placed it: the centre of its top, how high that is, and its size and turn. */
export interface Thing {
	n: number;
	at: { pan_deg: number; reach_cm: number };
	top_cm: number;
	/** Its width across, at its top. */
	across_cm: number;
	/** How far its sides are turned from the arm's line to it, -45..45. */
	yaw_deg: number;
}

/** What the jaws hold, and where it sits from the jaw tips (the point moves go to). */
export interface Held {
	thing: Thing;
	/** The jaws' midpoint, which the held thing's centre is at, from the tips: across (pan) and out (reach). */
	mid: { pan_deg: number; reach_cm: number };
	pitch_deg: number;
	roll_deg: number;
	pct: number;
}

export type Outcome = { ok: boolean; why: string; held?: Held };

const DEG = 180 / Math.PI;
/** Tips' height for moving between things with empty jaws: well above any stack of slices. */
const CARRY_CM = 14;
/**
 * Holding something, the tilt and turn stay as they were at the grip (tilting a pinched slice swung it out on its
 * pinch: sim): it is carried at the highest of these heights the grip tilt reaches at both ends.
 */
const HELD_CARRY_CM = [12, 10, 8, 7, 6, 5];
/** The jaws open this much wider than the thing. */
const MARGIN_CM = 2.2;
/** The lower spoon's end stops this far above what the thing rests on. */
const SKIM_CM = 0.4;
/**
 * Tilts tried, steepest first: the steeper, the lower a spoon's face reaches on a thin thing's side (at 70° its
 * tilted corner kept the face at the top edge and the slice slipped out: sim). Placing re-tilts slowly if it must.
 */
const PITCHES = [80, 70, 60, 50];
/** A held thing is let go this far above the top it is set on. */
const DROP_CM = 0.3;
const SLOW_DPS = 25;
/** The jaws at or under this are shut on nothing (armd's own line between empty and holding). */
const EMPTY_PCT = 4;
const CARRY_DPS = 40;
const TILT_DPS = 12;

const r1 = (v: number) => Math.round(v * 10) / 10;
type Spot = { pan_deg: number; reach_cm: number };
type Pose = Spot & { height_cm: number; pitch_deg: number; roll_deg: number };
export const apart = (a: Spot, b: Spot) => Math.hypot(a.reach_cm - b.reach_cm, ((a.pan_deg - b.pan_deg) / DEG) * ((a.reach_cm + b.reach_cm) / 2));
const midOf = (a: Spot, b: Spot): Spot => ({ pan_deg: (a.pan_deg + b.pan_deg) / 2, reach_cm: (a.reach_cm + b.reach_cm) / 2 });

/**
 * The pose and opening that put the thing's centre midway between the spoons' ends, opened MARGIN_CM wider than it,
 * with the lower end SKIM_CM above `rests_cm`. Throws (armd's 422) where the tilt does not reach.
 */
async function pinchPose(r: Robot, t: Thing, pitch_deg: number, roll_deg: number, rests_cm: number) {
	let pose: Pose = { pan_deg: t.at.pan_deg, reach_cm: t.at.reach_cm, height_cm: rests_cm + 3, pitch_deg, roll_deg };
	let pct = 30;
	for (let round = 0; round < 3; round++) {
		let [lo, hi] = [2, 70];
		for (let k = 0; k < 7; k++) {
			pct = (lo + hi) / 2;
			const j = await r.jaws(pose, pct);
			if (apart(j.fixed, j.moving) < t.across_cm + MARGIN_CM) lo = pct;
			else hi = pct;
		}
		pct = r1(hi);
		const j = await r.jaws(pose, pct);
		const mid = midOf(j.fixed, j.moving);
		// The hand's lowest point (a spoon's corner, below its end's centre when tilted) skims what the thing rests on.
		const lowest = j.lowest_cm;
		pose = {
			...pose,
			pan_deg: r1(pose.pan_deg + t.at.pan_deg - mid.pan_deg),
			reach_cm: r1(pose.reach_cm + t.at.reach_cm - mid.reach_cm),
			height_cm: r1(pose.height_cm + rests_cm + SKIM_CM - lowest),
		};
	}
	return { pose, pct };
}

const wrap90 = (d: number) => ((((d + 45) % 90) + 90) % 90) - 45;
const wrap180 = (d: number) => ((((d + 180) % 360) + 360) % 360) - 180;

/**
 * The wrist turn, nearest -90, that has the jaws' faces square to the thing's sides: armd says which way the fixed
 * jaw's face looks for a turn, and a few corrections close the gap (it is not one-to-one at a tilt).
 */
async function squareRoll(r: Robot, pose: Pose, pct: number, yaw_deg: number): Promise<number> {
	const face = async (roll_deg: number) => (await r.jaws({ ...pose, roll_deg }, pct)).face_deg;
	let roll = -90;
	const f0 = await face(roll);
	const slope = wrap180((await face(roll + 10)) - f0) / 10 || 1;
	let f = f0;
	for (let round = 0; round < 3; round++) {
		roll = Math.max(-150, Math.min(-30, roll - wrap90(f - yaw_deg) / slope));
		f = await face(roll);
	}
	return r1(roll);
}

/**
 * The pinch for one tilt: of the wrist turns that square the jaws to the thing's sides (each quarter turn grips the
 * other pair of sides of a square), the one whose spoon ends stand most level when opened, since a moving spoon held
 * high swings over a thin thing instead of against its side (sim).
 */
async function levelPinch(r: Robot, t: Thing, pitch_deg: number, rests_cm: number) {
	const square = await squareRoll(r, { ...t.at, height_cm: rests_cm + 3, pitch_deg, roll_deg: -90 }, 30, t.yaw_deg);
	let best: { pose: Pose; pct: number; rise: number } | undefined;
	for (const roll of [square, square + 90, square - 90, square + 180, square - 180]) {
		try {
			const plan = await pinchPose(r, t, pitch_deg, r1(roll), rests_cm);
			const j = await r.jaws(plan.pose, plan.pct);
			const rise = Math.abs(j.moving.height_cm - j.fixed.height_cm);
			if (!best || rise < best.rise) best = { ...plan, rise };
		} catch {}
	}
	if (!best) throw new Error(`no wrist turn reaches at tilt ${pitch_deg}°`);
	return best;
}

export async function pick(r: Robot, t: Thing, rests_cm = 0): Promise<Outcome> {
	let roll_deg = -90;
	let plan: Awaited<ReturnType<typeof pinchPose>> | undefined;
	const tried: string[] = [];
	let above = 0;
	for (const pitch of PITCHES) {
		try {
			plan = await levelPinch(r, t, pitch, rests_cm);
			roll_deg = plan.pose.roll_deg;
			// Straight down onto it from a little above: the highest of these the tilt reaches.
			for (const up of [6, 4, 2.5]) {
				try {
					await r.jaws({ ...plan.pose, height_cm: plan.pose.height_cm + up }, plan.pct);
					above = up;
					break;
				} catch {}
			}
			if (above) break;
			tried.push(`${pitch}°: not from above`);
			plan = undefined;
		} catch (e) {
			tried.push(`${pitch}°: ${(e as Error).message.slice(0, 80)}`);
		}
	}
	if (!plan) return { ok: false, why: `no tilt reaches around it (${tried.join("; ")})` };
	const { pose, pct } = plan;
	r.log(`pick ${t.n}: tilt ${pose.pitch_deg}°, turned ${roll_deg}°, opened ${pct}%, tips at ${JSON.stringify(pose)}`);
	if ((await r.arm()).height_cm < CARRY_CM) await goTo(r, { height_cm: CARRY_CM });
	await r.grip("open", pct);
	await r.moveTo({ ...pose, height_cm: pose.height_cm + above });
	const down = await r.moveTo(pose, { speed_dps: SLOW_DPS });
	const g = await r.grip("close");
	const closed = await r.arm();
	if (g.grip === "empty") {
		await r.grip("open", pct);
		await goTo(r, { height_cm: CARRY_CM });
		return { ok: false, why: `closed on nothing at tilt ${pose.pitch_deg}°, opened to ${pct}% (${down.result}): it was not between the spoons` };
	}
	const j = await r.jaws({ ...pose, pan_deg: closed.pan_deg, reach_cm: closed.reach_cm, height_cm: closed.height_cm }, closed.gripper_pct);
	const mid = midOf(j.fixed, j.moving);
	const held: Held = {
		thing: t,
		mid: { pan_deg: r1(mid.pan_deg - closed.pan_deg), reach_cm: r1(mid.reach_cm - closed.reach_cm) },
		pitch_deg: pose.pitch_deg,
		roll_deg,
		pct,
	};
	const lift = await reachable(r, pose, closed.gripper_pct, HELD_CARRY_CM);
	await r.moveTo({ ...pose, height_cm: lift ?? pose.height_cm + above }, { speed_dps: SLOW_DPS });
	const after = await r.arm();
	// The jaws close the rest of the way when what they held slips out: still apart means still holding.
	if (after.gripper_pct <= EMPTY_PCT) return { ok: false, why: `the jaws closed to ${after.gripper_pct}% after lifting: it slipped out` };
	return { ok: true, why: `holding it (jaws stopped at ${closed.gripper_pct}%, tilt ${pose.pitch_deg}°, turned ${roll_deg}°), lifted to ${after.height_cm} cm`, held };
}

/** The first of `heights` the jaws reach at `pose`'s spot and tilt. */
async function reachable(r: Robot, pose: Pose, pct: number, heights: readonly number[]): Promise<number | undefined> {
	for (const height_cm of heights) {
		try {
			await r.jaws({ ...pose, height_cm }, pct);
			return height_cm;
		} catch {}
	}
	return undefined;
}

/**
 * Sets the held thing down centred on `spot` with its bottom on `top_cm` (0: the desk), then opens and rises. The
 * steepest tilt that reaches there is used; where the jaws' midpoint (the held thing's centre) and their lowest point
 * fall comes from armd for that tilt and the closed opening, so the drop height does not depend on how it was picked.
 */
export async function placeAt(r: Robot, h: Held, spot: Spot, top_cm: number): Promise<Outcome> {
	const now = await r.arm();
	const pct = now.gripper_pct;
	const here: Pose = { pan_deg: now.pan_deg, reach_cm: now.reach_cm, height_cm: now.height_cm, pitch_deg: h.pitch_deg, roll_deg: h.roll_deg };
	const tried: string[] = [];
	for (const pitch_deg of [h.pitch_deg, ...PITCHES.filter((p) => p !== h.pitch_deg)]) {
		let pose: Pose = { ...spot, height_cm: top_cm + 4, pitch_deg, roll_deg: h.roll_deg };
		try {
			for (let round = 0; round < 3; round++) {
				const j = await r.jaws(pose, pct);
				const mid = midOf(j.fixed, j.moving);
				// The held thing's bottom sits about SKIM_CM under the hand's lowest point, as when it was picked up.
				pose = { ...pose, pan_deg: r1(pose.pan_deg + spot.pan_deg - mid.pan_deg), reach_cm: r1(pose.reach_cm + spot.reach_cm - mid.reach_cm), height_cm: r1(pose.height_cm + top_cm + DROP_CM + SKIM_CM - j.lowest_cm) };
			}
		} catch (e) {
			tried.push(`${pitch_deg}°: ${(e as Error).message.slice(0, 60)}`);
			continue;
		}
		let over: number | undefined;
		for (const c of HELD_CARRY_CM.filter((c) => c > pose.height_cm + 2))
			if ((await reachable(r, pose, pct, [c])) && (await reachable(r, { ...here, pitch_deg }, pct, [c]))) {
				over = c;
				break;
			}
		if (over === undefined) {
			tried.push(`${pitch_deg}°: no carrying height clears it`);
			continue;
		}
		// Up to carrying height; a change of tilt turns the held thing on its pinch, so then slowly.
		await r.moveTo({ ...here, height_cm: over, pitch_deg }, { speed_dps: pitch_deg === h.pitch_deg ? SLOW_DPS : TILT_DPS });
		await r.moveTo({ ...pose, height_cm: over }, { speed_dps: CARRY_DPS });
		const down = await r.moveTo(pose, { speed_dps: SLOW_DPS, contact_deg: 3 });
		await r.grip("open", Math.min(80, h.pct + 15));
		await r.moveTo({ ...pose, height_cm: over }, { speed_dps: SLOW_DPS });
		await goTo(r, { height_cm: CARRY_CM });
		const after = await r.arm();
		return { ok: true, why: `set down at ${JSON.stringify(spot)} on a ${top_cm} cm top, tilt ${pitch_deg}° (${down.result}); jaws ${after.grip}` };
	}
	return { ok: false, why: `no tilt sets it down there (${tried.join("; ")})` };
}
