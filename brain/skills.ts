import type { Robot } from "./program.ts";

/** A place for the grasp point: pan from the arm's forward axis (positive toward its right), reach from the base axis, height above the table. */
export interface Spot {
	pan_deg: number;
	reach_cm: number;
	height_cm: number;
}

/**
 * An upright object as armd's mask fit measures it (an upright square-based box): its side and height, and how far its
 * faces are turned from square to the arm's radial line through it, the way a larger wrist roll turns the jaws.
 */
export interface Shape {
	side_cm: number;
	height_cm: number;
	turn_deg: number;
}

/** What one run's skills know about each other's work. */
export interface Scratch {
	/** Where the object's middle stands on the desk, from find_object. */
	target?: Spot;
	/** The object's measure, from find_object; unknown when only a model's box located it. */
	shape?: Shape;
	/** Where the jaws closed last. */
	closed_at?: Spot;
	/** The object rides in the jaws (checked by sight after lifting), where it was picked up, and where its middle was. */
	held?: { what: string; grasp: Spot; axis?: Spot };
	/** What the held object is to be set down on, as the caller names it ("blue square"); find_object and place_at look for it. */
	where?: string;
	/** Where the middle of the place `where` names was seen on the desk. */
	seen_place?: Spot;
	/** Where place_at carried the held object to. */
	place?: Spot;
	set_down?: boolean;
	/** The tilt and wrist roll approach left the jaws at; carrying keeps them, so the held object stays upright. */
	pitch_deg?: number;
	roll_deg?: number;
	/** Lift found the jaws hold something other than the object. */
	bad_grip?: boolean;
	last?: { skill: string; ok: boolean; why: string };
}

/** What code knows each step, in plain terms: the chooser reads it, and each skill's `ready` is decided on it. */
export interface Facts {
	object_located: boolean;
	/** The object's height as find_object measured it; null when it was not measured. */
	object_height_cm: number | null;
	jaws_beside_object: boolean;
	jaw_tip_height_cm: number;
	gripper: string;
	object_held: boolean;
	/** The goal names where the object goes, so place_at can look for it. */
	place_named: boolean;
	over_set_down_spot: boolean;
	at_set_down_height: boolean;
	object_set_down: boolean;
	/** Lift checked the grip by sight and the object was not in it. */
	grip_failed_check: boolean;
}

const NEAR_CM = 1.5;

/** The jaws just closed on something and lift has not checked it yet: letting go now throws away a grip that may be good. */
const freshGrip = (f: Facts) => f.gripper === "holding" && !f.object_held && !f.grip_failed_check;

/**
 * moveTo, but when the arm cannot hold the asked (or current) tilt there, it goes with the nearest tilt that reaches:
 * far out the arm can only point 40-50° down.
 */
async function goTo(r: Robot, pose: Parameters<Robot["moveTo"]>[0]) {
	try {
		return await r.moveTo(pose);
	} catch (e) {
		const why = String((e as Error).message);
		const can = why.match(/pitches (-?\d+) to (-?\d+)° are reachable/);
		if (!why.startsWith("refused") || !can) throw e;
		const want = pose.pitch_deg ?? (await r.arm()).pitch_deg;
		const pitch_deg = Math.min(Math.max(want, Number(can[1])), Number(can[2]));
		return r.moveTo({ ...pose, pitch_deg });
	}
}

/** move, with goTo's fallback to a tilt the arm can hold at the end point. */
async function goBy(r: Robot, d: { pan_deg?: number; reach_cm?: number; height_cm?: number }) {
	try {
		return await r.move(d);
	} catch (e) {
		if (!String((e as Error).message).startsWith("refused")) throw e;
		const now = await r.arm();
		return goTo(r, { pan_deg: now.pan_deg + (d.pan_deg ?? 0), reach_cm: now.reach_cm + (d.reach_cm ?? 0), height_cm: now.height_cm + (d.height_cm ?? 0) });
	}
}

/**
 * Opens the jaws without dropping anything: if they closed on something and have since risen, they first go back down
 * to where they closed, so whatever they hold is put down rather than let fall.
 */
async function letGo(r: Robot, s: Scratch): Promise<string> {
	const now = await r.arm();
	let put = "";
	if (now.grip !== "open" && s.closed_at && now.height_cm > s.closed_at.height_cm + 1) {
		await goTo(r, { pan_deg: s.closed_at.pan_deg, reach_cm: s.closed_at.reach_cm, height_cm: s.closed_at.height_cm + 0.3 });
		put = "lowered back to where the jaws closed, then ";
	}
	const o = await r.grip("open", GRASP.open_pct);
	s.bad_grip = false;
	return `${put}opened (${o.result})`;
}

export function factsOf(arm: { pan_deg: number; reach_m: number; height_m: number; grip: string }, s: Scratch): Facts {
	const here = { pan_deg: arm.pan_deg, reach_cm: arm.reach_m * 100, height_cm: arm.height_m * 100 };
	const beside = s.target ? graspAt(s.target, s.shape, here.height_cm) : null;
	const over = Boolean(s.held && s.place && apart(here, s.place) < NEAR_CM);
	return {
		object_located: Boolean(s.target),
		object_height_cm: s.shape ? r1(s.shape.height_cm) : null,
		jaws_beside_object: Boolean(beside && !s.held && apart(here, beside) < NEAR_CM),
		jaw_tip_height_cm: r1(here.height_cm),
		gripper: arm.grip,
		object_held: Boolean(s.held),
		place_named: Boolean(s.where),
		over_set_down_spot: over,
		at_set_down_height: Boolean(s.held && here.height_cm < s.held.grasp.height_cm + 1.5),
		object_set_down: Boolean(s.set_down),
		grip_failed_check: Boolean(s.bad_grip),
	};
}

export interface SkillResult {
	ok: boolean;
	why: string;
	[key: string]: unknown;
}

export interface SkillArgs {
	what: string;
	/** The skill's amount, in its unit, when it has one. */
	amount?: number;
	/** Asks Claude about the picture now, when the run has an overseer. */
	oversee?: (kind: "aligned" | "gripped") => Promise<{ agree: boolean; why: string; move?: { right_cm: number; out_cm: number } } | null>;
}

export interface Skill {
	name: string;
	/** One sentence a vision model reads to choose this skill. */
	says: string;
	/** A skill with an amount lets the chooser pick how far, from these levels. */
	amount?: { says: string; unit: "cm" | "deg"; levels: readonly number[] };
	/** Whether the skill can run now; the chooser is offered only skills that can. */
	ready?(f: Facts): boolean;
	/** After it succeeds, Claude checks its claim from the pictures; `refute` undoes the claim when Claude disagrees. */
	checkpoint?: { kind: "found" | "gripped"; refute(s: Scratch): void };
	run(r: Robot, args: SkillArgs, scratch: Scratch): Promise<SkillResult>;
}

const DEG = 180 / Math.PI;
const r1 = (v: number) => Math.round(v * 10) / 10;

export const GRASP = {
	open_pct: 85,
	/** Grasp-point height when the object's height is unknown. */
	grip_cm: 4,
	/** Grip this far below the object's top: above its middle, so it hangs plumb instead of pivoting in the jaws. */
	below_top_cm: 3,
	/** Closing only makes sense with the jaw tips down where they grip: below this. */
	grip_zone_cm: 7,
	min_reach_cm: 14,
	max_reach_cm: 42,
	hover_cm: 13,
	/** Jaw tips at least this high clear the objects this arm picks, so sideways moves there cannot push them. */
	clear_cm: 11,
	/** armd's fit of an upright box to a mask is trusted from this overlap (IoU) up; the sim's fits score 0.95-0.98. */
	fit_iou: 0.85,
	/** Without a segmenter, from a model's box: a view whose centre ray is within about 25° of straight down reads the middle from the box's centre. */
	steep_cos: 0.9,
	/** A box this close to the picture's edge is taken to be cut off by it. */
	edge_margin: 0.04,
	/** Without a measure, an object is taken to be a bottle this thick, its sides read at this height. */
	radius_cm: 3.2,
	mid_height_cm: 5,
	/** How far (in image widths) a held object's box may shift when the arm rises a few cm. */
	held_max_shift: 0.06,
	/** Jev's yes, by eye, that the object is between the jaws, enough to call it held when the box test is unsure. */
	held_seen: 0.6,
	/** Things the jaws must never come down on; descend asks about each first. */
	keep_off: ["computer keyboard"],
	/**
	 * The wrist roll that sets the open jaws' line square to the arm's radial line through the object. Approach turns it
	 * by the object's turn, keeping it in [roll_from, roll_from + 90): a square-based box looks the same every 90°. In the
	 * sim's SO-101 (2026-11-30), jaws turned so, the fixed jaw clearance_cm off a face and the tips below_top_cm under the
	 * top held all 20 benchmark boxes; with the wrist left square to the arm, 8.
	 */
	square_roll_deg: -76.9,
	roll_from: -135,
	/** How far the fixed jaw's tip stays off the object's face as the jaws come down. */
	clearance_cm: 1,
	/** Closing pushes the object this far toward the fixed jaw (sim: 1.3 ± 0.3 cm). */
	slide_cm: 1.3,
	lift_cm: 6,
	/** Lifting straight up stalls the shoulder past ~28 cm with a load; pull in while lifting. */
	lift_pull_in_cm: 4,
};

/** Overview poses to look for the place from while holding the object: high, keeping the grasp's tilt and roll so it stays upright. */
export const PLACE_SCAN: readonly Partial<Spot>[] = [
	{ pan_deg: 0, reach_cm: 18, height_cm: 22 },
	{ pan_deg: -30, reach_cm: 18, height_cm: 22 },
	{ pan_deg: 30, reach_cm: 18, height_cm: 22 },
];

/** Overview poses to scan from when the object is not in view. */
export const SCAN: readonly Partial<Spot & { pitch_deg: number }>[] = [
	{ pan_deg: 0, reach_cm: 16, height_cm: 22, pitch_deg: 40 },
	{ pan_deg: -25, reach_cm: 16, height_cm: 22, pitch_deg: 40 },
	{ pan_deg: 25, reach_cm: 16, height_cm: 22, pitch_deg: 40 },
	{ pan_deg: 0, reach_cm: 14, height_cm: 16, pitch_deg: 60 },
	{ pan_deg: -30, reach_cm: 14, height_cm: 16, pitch_deg: 60 },
	{ pan_deg: 30, reach_cm: 14, height_cm: 16, pitch_deg: 60 },
];

type Box = { left: number; top: number; right: number; bottom: number };
type Fit = Shape & { pan_deg: number; reach_cm: number; iou: number };
/** One view's reading of the object: where its middle stands, its measure when a mask fit gave one, and how steeply the view looked down at it (1 is straight down). */
interface Sighting {
	axis: Spot;
	box: Box;
	how: string;
	shape?: Shape;
	down: number;
}

/** armd's fit of an upright box to a /segment mask (src/valet/armd/fit.py), when it made one this good. */
function fitOf(seen: object): Fit | null {
	const f = (seen as { fit?: Fit | null }).fit;
	return f && f.iou >= GRASP.fit_iou ? f : null;
}

function inReach(r: Robot, what: string, axis: Spot, box: Box): boolean {
	if (axis.reach_cm >= GRASP.min_reach_cm && axis.reach_cm <= GRASP.max_reach_cm) return true;
	r.log(`find ${what}: box ${JSON.stringify(box)} puts it at reach ${axis.reach_cm} cm, out of the arm's range; ignored`);
	return false;
}

/**
 * The object from one view. With a segmenter (SAM 3 on the Mac, the sim's render), armd fits an upright box to a mask
 * wholly in view through the camera model: middle, side, height and turn. Without one, a model's box: looking steeply
 * down, its centre lies over the middle whatever the object's height; from further off its bottom edge is the object's
 * near side on the table, and the middle one radius on.
 */
async function seeAxis(r: Robot, what: string): Promise<Sighting | null> {
	const seen = await r.segment(what).catch(() => null);
	if (seen) {
		if (!seen.found || !seen.whole) return null;
		const f = fitOf(seen);
		if (!f) {
			r.log(`find ${what}: no upright box fits its mask ${JSON.stringify(seen.box)} well enough; ignored`);
			return null;
		}
		const axis = { pan_deg: f.pan_deg, reach_cm: f.reach_cm, height_cm: 0 };
		if (!inReach(r, what, axis, seen.box)) return null;
		return { axis, box: seen.box, how: `mask fit, overlap ${f.iou}`, shape: { side_cm: f.side_cm, height_cm: f.height_cm, turn_deg: f.turn_deg }, down: -(seen.rays.centre?.dir[2] ?? -1) };
	}
	const l = await r.locate(what, { height_cm: GRASP.mid_height_cm });
	if (!l.found) return null;
	const b = l.box;
	if (Math.min(b.left, b.top, 1 - b.right, 1 - b.bottom) < GRASP.edge_margin) {
		r.log(`find ${what}: box ${JSON.stringify(b)} runs off the picture's edge, so its centre and bottom are not the object's; ignored`);
		return null;
	}
	const down = -(l.rays.centre?.dir[2] ?? -1);
	let axis: Spot;
	if (down > GRASP.steep_cos && l.centre) axis = { pan_deg: l.centre.pan_deg, reach_cm: l.centre.reach_cm, height_cm: 0 };
	else if (l.foot) {
		const from = await r.arm();
		const out = l.foot.reach_cm >= from.reach_cm ? 1 : -1;
		axis = { pan_deg: l.foot.pan_deg, reach_cm: r1(l.foot.reach_cm + out * GRASP.radius_cm), height_cm: 0 };
	} else return null;
	if (!inReach(r, what, axis, b)) return null;
	return { axis, box: b, how: down > GRASP.steep_cos ? "box centre, from above" : "box bottom, from the side", down };
}

const apart = (a: Spot, b: Spot) => Math.hypot(a.reach_cm - b.reach_cm, ((a.pan_deg - b.pan_deg) / DEG) * (a.reach_cm + b.reach_cm) / 2);

/**
 * A pose to look at `axis` from: 10 cm nearer the base and above, where the box's bottom edge shows the object's base;
 * an object close to the base is seen steeply from above instead.
 */
export const lookAt = (axis: Spot, nudge_cm = 0) =>
	axis.reach_cm >= 24
		? { pan_deg: axis.pan_deg, reach_cm: r1(axis.reach_cm - 10 + nudge_cm), height_cm: 17, pitch_deg: axis.reach_cm >= 30 ? 35 : 50 }
		: { pan_deg: axis.pan_deg, reach_cm: r1(Math.max(14, axis.reach_cm - 4 + nudge_cm)), height_cm: 16, pitch_deg: 60 };

/**
 * Where an upright object stands, and its measure. One view is not trusted: look again from a pose aimed at the first
 * answer, and keep answers that agree within `agree_cm`. With `place`, every view also looks for that place, and the
 * best fit of it is kept.
 */
export async function find(r: Robot, what: string, o: { agree_cm?: number; views?: number; place?: string } = {}): Promise<SkillResult & { axis?: Spot; shape?: Shape; place?: Spot }> {
	if ((await r.arm()).height_cm < GRASP.hover_cm) await goTo(r, { height_cm: GRASP.hover_cm + 3 });
	let place: Awaited<ReturnType<typeof seePlace>> = null;
	const look = async () => {
		const seen = await seeAxis(r, what);
		if (o.place) {
			const p = await seePlace(r, o.place);
			if (p && (!place || p.iou > place.iou)) place = p;
		}
		return seen;
	};
	const placed = () => (place ? { place: place.at } : {});
	let first = await look();
	for (let i = 0; !first && i < SCAN.length; i++) {
		await goTo(r, SCAN[i]!);
		first = await look();
	}
	if (!first) return { ok: false, why: `${what} not in view from any scan pose`, ...placed() };
	const seen = [first];
	const said = (s: Sighting) => `find ${what}: box ${JSON.stringify(s.box)} (${s.how}) -> axis ${JSON.stringify(s.axis)}${s.shape ? `, ${JSON.stringify(s.shape)}` : ""}`;
	r.log(said(first));
	for (let v = 1; v < (o.views ?? 4); v++) {
		const last = seen.at(-1)!;
		await goTo(r, lookAt(last.axis, v === 1 ? 0 : -3));
		const next = await look();
		if (!next) continue;
		r.log(said(next));
		const match = seen.find((s) => apart(s.axis, next.axis) <= (o.agree_cm ?? 2));
		seen.push(next);
		if (match) {
			const axis = { pan_deg: r1((match.axis.pan_deg + next.axis.pan_deg) / 2), reach_cm: r1((match.axis.reach_cm + next.axis.reach_cm) / 2), height_cm: 0 };
			// Seen from straight above, a box's height and side trade off: measure it from the view that looked least steeply down.
			const shape = [match, next].filter((s) => s.shape).sort((a, b) => a.down - b.down)[0]?.shape;
			return { ok: true, why: `two views agree within ${o.agree_cm ?? 2} cm`, axis, ...(shape ? { shape } : {}), ...placed() };
		}
	}
	if (seen.length === 1 && first.down > GRASP.steep_cos) return { ok: true, why: "one view from above; the others did not see it", axis: first.axis, ...(first.shape ? { shape: first.shape } : {}), ...placed() };
	return { ok: false, why: `views disagree: ${JSON.stringify(seen.map((s) => s.axis))}`, ...placed() };
}

/**
 * Where approach puts the jaws for an upright object: the wrist rolled so they close square to a pair of its faces, and
 * the fixed jaw's tip clearance_cm off the one of those faces on the arm's left, at its middle. Without a measure the
 * object is taken to be a bottle, the jaws square to the arm.
 */
export function graspAt(target: Spot, shape: Shape | undefined, height_cm: number): Spot & { roll_deg: number } {
	const roll = ((((GRASP.square_roll_deg + (shape?.turn_deg ?? 0) - GRASP.roll_from) % 90) + 90) % 90) + GRASP.roll_from;
	const turn = (roll - GRASP.square_roll_deg) / DEG;
	const d = (shape ? shape.side_cm / 2 : GRASP.radius_cm) + GRASP.clearance_cm;
	const right = -d * Math.cos(turn);
	const out = target.reach_cm - d * Math.sin(turn);
	return { pan_deg: r1(target.pan_deg + Math.atan2(right, out) * DEG), reach_cm: r1(Math.hypot(out, right)), height_cm, roll_deg: r1(roll) };
}

/**
 * Whether the object rides in the jaws: a held object moves with the wrist camera, so its box barely shifts when the
 * arm rises `cm`; one left on the desk shrinks and slides. Held a few cm from the lens, its box often runs off the
 * picture and takes in the jaws, so Jev's eye on the grip backs the box test up. Grip current alone also reads
 * "holding" on a jaw jammed on an edge or on something else.
 */
export async function holds(r: Robot, what: string, cm = 3): Promise<{ held: boolean; why: string }> {
	const a = await boxOf(r, what);
	if (!a) return { held: false, why: `${what} not in view` };
	await goBy(r, { height_cm: cm });
	const b = await boxOf(r, what);
	if (!b) return { held: false, why: `${what} left the view when the arm rose ${cm} cm` };
	const centre = (x: Box) => [(x.left + x.right) / 2, (x.top + x.bottom) / 2] as const;
	const [ax, ay] = centre(a);
	const [bx, by] = centre(b);
	const moved = Math.hypot(bx - ax, by - ay);
	const grew = (b.right - b.left) / Math.max(0.01, a.right - a.left);
	const rode = moved <= GRASP.held_max_shift && grew > 0.85;
	const seen = await r.check(`Is the ${what} held between the gripper's two jaws?`);
	const held = rode || seen >= GRASP.held_seen;
	return { held, why: `box moved ${moved.toFixed(3)} and scaled ${grew.toFixed(2)}x when the arm rose ${cm} cm; held between the jaws by eye p ${seen}` };
}

/** The object's box in the wrist frame: SAM 3's mask when armd has a segmenter, else Jev's box. */
async function boxOf(r: Robot, what: string): Promise<Box | null> {
	const seen = await r.segment(what).catch(() => null);
	if (seen) return seen.found ? (seen.box as Box) : null;
	const l = await r.locate(what);
	return l.found ? l.box : null;
}

const spotOf = (a: { pan_deg: number; reach_cm: number; height_cm: number }): Spot => ({ pan_deg: a.pan_deg, reach_cm: a.reach_cm, height_cm: a.height_cm });

/**
 * Where a flat place (a mat, a square) lies on the desk from one view: the middle of the fit to SAM 3's mask, else of
 * the mask, else of Jev's box, on the desk's plane. Null when it is not wholly in view. `iou` ranks views (0: no fit).
 */
async function seePlace(r: Robot, where: string): Promise<{ at: Spot; how: string; iou: number } | null> {
	const seen = await r.segment(where).catch(() => null);
	if (seen) {
		if (!seen.found || !seen.whole) return null;
		const f = fitOf(seen);
		if (f) return { at: { pan_deg: f.pan_deg, reach_cm: f.reach_cm, height_cm: 0 }, how: `mask fit, overlap ${f.iou}`, iou: f.iou };
		return seen.centre ? { at: seen.centre, how: "mask centre", iou: 0 } : null;
	}
	const l = await r.locate(where, { height_cm: 0 });
	if (!l.found || !l.centre || Math.min(l.box.left, l.box.top, 1 - l.box.right, 1 - l.box.bottom) < GRASP.edge_margin) return null;
	return { at: l.centre, how: "box centre", iou: 0 };
}

/**
 * The jaw-tip spot that puts the held object's middle over `place`. It rides where the grip left it: where its middle
 * was from the tip when the jaws closed, slide_cm nearer the fixed jaw that closing pushed it against.
 */
export function carryOver(held: NonNullable<Scratch["held"]>, place: Spot, height_cm: number): Spot {
	const axis = held.axis ?? held.grasp;
	const a = (axis.pan_deg - held.grasp.pan_deg) / DEG;
	const across = axis.reach_cm * Math.sin(a);
	const along = axis.reach_cm * Math.cos(a) - held.grasp.reach_cm;
	const d = Math.hypot(across, along);
	const k = d > GRASP.slide_cm ? (d - GRASP.slide_cm) / d : 0;
	const right = across * k;
	const out = along * k;
	const radial = Math.sqrt(Math.max(1, place.reach_cm ** 2 - right ** 2));
	return { pan_deg: r1(place.pan_deg - Math.atan2(right, radial) * DEG), reach_cm: r1(radial - out), height_cm };
}

/**
 * Jev's eye for the last centimetres: move the open jaws, and take the object to be where the move says it is.
 * Sideways only from above: at the object's height a jaw would shove it. In and out are fine at any height.
 */
function nudge(name: string, says: string, dir: { side?: 1 | -1; out?: 1 | -1 }): Skill {
	return {
		name,
		says,
		amount: { says: "How far should the jaws move?", unit: "cm", levels: [0.5, 1, 2, 3, 5] },
		ready: (f) => f.object_located && !f.object_held && (Boolean(dir.out) || f.jaw_tip_height_cm >= GRASP.clear_cm),
		run: async (r, a, s) => {
			const cm = a.amount ?? 1;
			const now = await r.arm();
			const pan = dir.side ? (-dir.side * cm / now.reach_cm) * DEG : 0;
			const out = dir.out ? dir.out * cm : 0;
			const m = await goBy(r, { ...(pan ? { pan_deg: r1(pan) } : {}), ...(out ? { reach_cm: out } : {}) });
			if (s.target) s.target = { ...s.target, pan_deg: r1(s.target.pan_deg + pan), reach_cm: r1(s.target.reach_cm + out) };
			return { ok: m.result === "moved", why: `jaws moved ${cm} cm ${name.replace("nudge_", "")}: ${m.result}` };
		},
	};
}

/** Small steps; the chooser picks one at a time from the picture and the facts, and each does its own careful motion. */
export const SKILLS: readonly Skill[] = [
	{
		name: "find_object",
		says: "Look for the object and work out where it stands on the desk.",
		ready: (f) => !f.object_held,
		checkpoint: {
			kind: "found",
			refute: (s) => {
				s.target = undefined;
				s.shape = undefined;
			},
		},
		run: async (r, a, s) => {
			const found = await find(r, a.what, s.where ? { place: s.where } : {});
			if (found.axis) {
				s.target = found.axis;
				s.shape = found.shape;
			}
			if (found.place) s.seen_place = found.place;
			s.set_down = false;
			return found;
		},
	},
	{
		name: "approach",
		says: "Open the jaws and bring them above the object, pointing down as steeply as the arm can, the wrist turned square to the object's faces and the fixed jaw just off its left side, ready to come straight down beside it.",
		ready: (f) => f.object_located && !f.object_held,
		run: async (r, a, s) => {
			await letGo(r, s);
			const hover = Math.max(GRASP.clear_cm + 1, (s.shape?.height_cm ?? 0) + 4);
			if ((await r.arm()).height_cm < hover - 0.5) await goTo(r, { height_cm: hover });
			const g = graspAt(s.target!, s.shape, hover);
			const at = await goTo(r, { ...g, pitch_deg: 90 });
			s.pitch_deg = at.arm.pitch_deg;
			s.roll_deg = g.roll_deg;
			return { ok: at.result === "moved", why: `jaws open ${at.arm.height_cm} cm up beside the object at ${JSON.stringify(s.target)}, tilted ${at.arm.pitch_deg}°, wrist rolled to ${g.roll_deg}°: ${at.result}` };
		},
	},
	nudge("nudge_left", "Move the jaws a little toward image left (the arm's left), to line the object up between them.", { side: 1 }),
	nudge("nudge_right", "Move the jaws a little toward image right (the arm's right), to line the object up between them.", { side: -1 }),
	nudge("nudge_out", "Move the jaws a little away from the base (toward image up).", { out: 1 }),
	nudge("nudge_in", "Move the jaws a little toward the base (toward image down).", { out: -1 }),
	{
		name: "descend",
		says: "Lower the open jaws straight down beside the object, once approach has put the fixed jaw just off its side.",
		amount: { says: "How high above the desk should the jaw tips stop? About 3 cm below the object's top (facts.object_height_cm) grips it above its middle, so it hangs plumb when lifted.", unit: "cm", levels: [1, 2, 3, 5, 8] },
		ready: (f) => f.jaws_beside_object && !f.object_held,
		run: async (r, a, s) => {
			if ((await r.arm()).grip !== "open") await letGo(r, s);
			for (const thing of GRASP.keep_off) {
				const p = await r.check(`Is a ${thing} directly below the gripper's jaws, where they would land if they moved straight down?`);
				if (p > 0.5) return { ok: false, why: `refused to go down: a ${thing} looks to be under the jaws (p ${p})` };
			}
			const to = a.amount ?? (s.shape ? Math.max(1, s.shape.height_cm - GRASP.below_top_cm) : GRASP.grip_cm);
			const down = await goTo(r, { height_cm: to });
			return { ok: down.result === "moved", why: `jaw tips at ${down.arm.height_cm} cm: ${down.result}` };
		},
	},
	{
		name: "close",
		says: "Close the jaws on the object.",
		ready: (f) => f.gripper === "open" && !f.object_held && f.jaw_tip_height_cm < GRASP.grip_zone_cm,
		run: async (r, _a, s) => {
			const g = await r.grip("close");
			s.closed_at = spotOf(g.arm);
			if (g.grip === "empty") {
				await r.grip("open", GRASP.open_pct);
				s.target = undefined;
				return { ok: false, why: "the jaws closed on nothing, so the object is not between them; a missed close usually pushes it away, so find it again" };
			}
			const why = { holding: "the jaws stopped part way: something is between them", empty: "the jaws closed on nothing", jammed: "the jaws stopped almost at once", open: "the jaws are open", dropped: "it slipped out", unknown: "unknown" }[g.grip as string] ?? g.grip;
			return { ok: g.grip === "holding", why };
		},
	},
	{
		name: "lift",
		says: "The jaws have closed on something: lift it off the desk and check by sight that it is the object riding in the jaws.",
		ready: (f) => f.gripper === "holding" && !f.object_held,
		checkpoint: {
			kind: "gripped",
			refute: (s) => {
				s.held = undefined;
				s.bad_grip = true;
			},
		},
		run: async (r, a, s) => {
			const before = await r.arm();
			const up = await goBy(r, { reach_cm: -GRASP.lift_pull_in_cm, height_cm: GRASP.lift_cm });
			if (up.arm.grip !== "holding") return { ok: false, why: `the grip reads ${up.arm.grip} after lifting` };
			const rides = await holds(r, a.what);
			let held = rides.held;
			let why = rides.why;
			let claude = false;
			if (!held && a.oversee) {
				const v = await a.oversee("gripped");
				if (v) {
					claude = true;
					held = v.agree;
					why = `${why}; Claude ${v.agree ? "sees it held" : "agrees it is not held"}: ${v.why}`;
				}
			}
			if (held) s.held = { what: a.what, grasp: s.closed_at ?? spotOf(before), ...(s.target ? { axis: s.target } : {}) };
			else s.bad_grip = true;
			return { ok: held, why: held ? `the object rides in the jaws (${why})` : `the jaws hold something, but not the object (${why})`, ...(claude ? { claude_checked: true } : {}) };
		},
	},
	{
		name: "place_at",
		says: "Carry the held object over where it goes (the place the goal names), as seen from the wrist camera, at carrying height.",
		ready: (f) => f.object_held && f.place_named && !f.at_set_down_height,
		run: async (r, _a, s) => {
			const where = s.where!;
			const held = s.held!;
			const start = await r.arm();
			let at = s.seen_place;
			let how = "seen while finding the object";
			if (!at) {
				let seen = await seePlace(r, where);
				for (let i = 0; !seen && i < PLACE_SCAN.length; i++) {
					await goTo(r, PLACE_SCAN[i]!);
					seen = await seePlace(r, where);
				}
				if (!seen) return { ok: false, why: `the ${where} is not in view from here or any scan pose` };
				at = s.seen_place = seen.at;
				how = seen.how;
			}
			const to = carryOver(held, at, Math.max(start.height_cm, held.grasp.height_cm + GRASP.lift_cm));
			s.place = to;
			const moved = await goTo(r, { ...to, pitch_deg: s.pitch_deg ?? start.pitch_deg, roll_deg: s.roll_deg ?? start.roll_deg });
			return { ok: moved.result === "moved", why: `the ${where} is at ${JSON.stringify(at)} (${how}); carried the object over it: ${moved.result}` };
		},
	},
	{
		name: "lower",
		says: "Lower the held object straight down until it stands on the desk, here.",
		ready: (f) => f.object_held && !f.at_set_down_height,
		run: async (r, _a, s) => {
			const at = s.held!.grasp.height_cm;
			await goTo(r, { height_cm: at + 2.5 });
			const down = await goTo(r, { height_cm: at + 0.3 });
			return { ok: true, why: `jaw tips at ${down.arm.height_cm} cm, where they gripped it: ${down.result}` };
		},
	},
	{
		name: "open",
		says: "Open the jaws and let go: to set the held object down on the desk, or to let go of a grip that missed it.",
		ready: (f) => f.gripper !== "open" && (f.at_set_down_height || (!f.object_held && !freshGrip(f))),
		run: async (r, _a, s) => {
			if (s.held) {
				await r.grip("open", GRASP.open_pct);
				s.held = undefined;
				s.set_down = true;
				return { ok: true, why: "let go of the object on the desk" };
			}
			return { ok: true, why: await letGo(r, s) };
		},
	},
	{
		name: "raise",
		says: "Raise the open jaws straight up above the object, to line up again from above.",
		ready: (f) => !f.object_held && f.jaw_tip_height_cm < GRASP.clear_cm,
		run: async (r) => {
			const up = await goTo(r, { height_cm: GRASP.hover_cm });
			return { ok: up.result === "moved", why: `jaw tips at ${up.arm.height_cm} cm: ${up.result}` };
		},
	},
	{
		name: "retreat",
		says: "Raise the gripper straight up, clear of the object, and back off.",
		run: async (r, _a, s) => {
			await goTo(r, { height_cm: Math.max(GRASP.hover_cm, (await r.arm()).height_cm) });
			if (!s.held) await goBy(r, { reach_cm: -5 });
			return { ok: true, why: "raised clear" };
		},
	},
];

export function skillNamed(name: string): Skill {
	const s = SKILLS.find((k) => k.name === name);
	if (!s) throw new Error(`no skill ${name}; skills: ${SKILLS.map((k) => k.name).join(", ")}`);
	return s;
}

export function bindSkills(r: Robot, scratch: Scratch = {}) {
	return {
		skill: (name: string, args: SkillArgs) => skillNamed(name).run(r, args, scratch),
		find: (what: string) => find(r, what),
	};
}
