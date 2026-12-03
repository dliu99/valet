import type { Floor, Ray } from "./arm.ts";
import { topChoice } from "./decision.ts";
import type { Placed, Robot } from "./program.ts";

/** A place for the grasp point: pan from the arm's forward axis (positive toward its right), reach from the base axis, height above the table. */
export interface Spot {
	pan_deg: number;
	reach_cm: number;
	height_cm: number;
}

/** What one run's skills know about each other's work. */
export interface Scratch {
	/** Where the object's axis stands, from find_object, moved along with the jaws' nudges. */
	target?: Spot;
	/** Where find_object last put the object, before any nudge or line-up move. */
	found?: Spot;
	/** The object's height and half-width across the arm's line to it, as find_object measured them from two views. */
	size?: Size;
	/** The centre of the spot or object the goal names to set the object on (the goal's `to`), from find_target. */
	onto?: Spot;
	/**
	 * How high above the desk the object is set down on `onto`: 0 on a flat spot, an object's measured top to stack on
	 * it, or where lowering onto it met resistance. Unset when it is an object find could not measure.
	 */
	onto_top_cm?: number;
	/** Where the jaws closed last. */
	closed_at?: Spot;
	/**
	 * The object rides in the jaws (checked by sight after lifting), where it was picked up, and where its axis sits
	 * from the grasp point: `side_cm` toward the arm's right, `out_cm` away from the base.
	 */
	held?: { what: string; grasp: Spot; offset?: { side_cm: number; out_cm: number }; roll_deg?: number; side?: boolean };
	/** Where the held object is to be set down. */
	place?: Spot;
	/** Other things find saw on the desk around the object (each one's axis and half-width), kept clear of when setting down. */
	others?: { axis: Spot; radius_cm: number }[];
	set_down?: boolean;
	/** The tilt approach found reachable above the object. */
	pitch_deg?: number;
	/** approach_side brought the jaws in level from the side, rather than down from above. */
	side?: boolean;
	/**
	 * A correction by eye (a nudge, or Claude's line-up) moved the jaws since approach placed them by geometry: the gap
	 * between the fixed jaw and the object is no longer approach's clearance, so close must not step in by it.
	 */
	eye_moved?: boolean;
	/** The planner's plan for this goal (one call before it starts): the grasp, and the optional skills it needs. */
	plan?: { grasp: string; skills: string[]; steps: string };
	/** Lift found the jaws hold something other than the object. */
	bad_grip?: boolean;
	last?: { skill: string; ok: boolean; why: string };
}

/** What code knows each step, in plain terms: the chooser reads it, and each skill's `ready` is decided on it. */
export interface Facts {
	object_located: boolean;
	jaws_beside_object: boolean;
	jaw_tip_height_cm: number;
	gripper: string;
	object_held: boolean;
	over_set_down_spot: boolean;
	at_set_down_height: boolean;
	object_set_down: boolean;
	/** Lift checked the grip by sight and the object was not in it. */
	grip_failed_check: boolean;
	/** The open jaws came in level from the side (approach_side): they close where they are, no descend. */
	jaws_from_side: boolean;
	/** How far the wrist has turned since the held object was gripped, -180..180°. */
	held_turned_deg: number;
	/** Gripped from the side and turned about half a turn since: the held object is upside down. */
	held_upside_down: boolean;
	/** Only when the goal names a spot to set the object on: that spot was found by sight. */
	target_located?: boolean;
	/** Only when the goal names a spot: the held object's axis is over it. */
	over_target?: boolean;
}

const NEAR_CM = 1.5;

export interface Size {
	height_cm: number;
	radius_cm: number;
}

/** The jaws just closed on something and lift has not checked it yet: letting go now throws away a grip that may be good. */
const freshGrip = (f: Facts) => f.gripper === "holding" && !f.object_held && !f.grip_failed_check;

/**
 * moveTo, with the nearest pose that works when the asked one does not: when the arm cannot hold the asked (or
 * current) tilt there, the nearest tilt that reaches (far out the arm can only point 40-50° down); when the jaw tips
 * would go so low that part of the gripper or the camera meets the desk, the lowest height armd says that tilt allows
 * there (level jaws stop about 3 cm up, steep ones about 1 cm).
 */
export async function goTo(r: Robot, pose: Parameters<Robot["moveTo"]>[0], o: Parameters<Robot["moveTo"]>[1] = {}, tries = 2): Promise<Awaited<ReturnType<Robot["moveTo"]>>> {
	try {
		return await r.moveTo(pose, o);
	} catch (e) {
		const why = String((e as Error).message);
		if (!why.startsWith("refused") || tries === 0) throw e;
		const floor = (e as { floor?: Floor[] }).floor;
		const can = why.match(/pitches (-?\d+) to (-?\d+)° are reachable/);
		const now = await r.arm();
		const want = pose.pitch_deg ?? now.pitch_deg;
		if (floor?.length) {
			const at = floor.reduce((a, b) => (Math.abs(b.pitch_deg - want) < Math.abs(a.pitch_deg - want) ? b : a));
			const lowest = r1(at.height_m * 100 + 0.1);
			if ((pose.height_cm ?? now.height_cm) >= lowest) throw e;
			return goTo(r, { ...pose, height_cm: lowest, pitch_deg: at.pitch_deg }, o, tries - 1);
		}
		if (!can) throw e;
		const pitch_deg = Math.min(Math.max(want, Number(can[1])), Number(can[2]));
		return goTo(r, { ...pose, pitch_deg }, o, tries - 1);
	}
}

/** move, with goTo's fallback to a tilt the arm can hold at the end point. */
async function goBy(r: Robot, d: { pan_deg?: number; reach_cm?: number; height_cm?: number; pitch_deg?: number; roll_deg?: number }) {
	try {
		return await r.move(d);
	} catch (e) {
		if (!String((e as Error).message).startsWith("refused") || d.pitch_deg || d.roll_deg) throw e;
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

/** Where the jaw tips stand when the held object rests on the desk, or on the goal's target: they hold it as high as they gripped it. */
const setDownAt = (s: Scratch) => s.held!.grasp.height_cm + (s.onto ? (s.onto_top_cm ?? 0) : 0);

/** `to`: the goal's spot to set the object on, when it names one; its facts are left out when it does not. */
export function factsOf(arm: { pan_deg: number; reach_m: number; height_m: number; grip: string; roll_deg?: number }, s: Scratch, to?: string): Facts {
	const turned = s.held?.roll_deg !== undefined && arm.roll_deg !== undefined ? r1(((arm.roll_deg - s.held.roll_deg + 540) % 360) - 180) : 0;
	const here = { pan_deg: arm.pan_deg, reach_cm: arm.reach_m * 100, height_cm: arm.height_m * 100 };
	const beside = s.target ? besideFixedJaw(s.target, here.height_cm, { pitch_deg: s.pitch_deg ?? GRASP.pitch_deg, ...(s.size ? { radius_cm: s.size.radius_cm } : {}) }) : null;
	const over = Boolean(s.held && s.place && apart(here, s.place) < NEAR_CM);
	const target = to ? { target_located: Boolean(s.onto), over_target: Boolean(s.held && s.onto && apart(heldAxis(here, s.held), s.onto) < NEAR_CM) } : {};
	return {
		object_located: Boolean(s.target),
		jaws_beside_object: Boolean(beside && !s.held && apart(here, beside) < NEAR_CM),
		jaw_tip_height_cm: r1(here.height_cm),
		gripper: arm.grip,
		object_held: Boolean(s.held),
		over_set_down_spot: over,
		at_set_down_height: Boolean(s.held && here.height_cm < setDownAt(s) + 1.5),
		object_set_down: Boolean(s.set_down),
		grip_failed_check: Boolean(s.bad_grip),
		jaws_from_side: Boolean(s.side && !s.held),
		held_turned_deg: turned,
		held_upside_down: Boolean(s.held?.side && Math.abs(turned) >= GRASP.upside_down_deg),
		...target,
	};
}

export interface SkillResult {
	ok: boolean;
	why: string;
	[key: string]: unknown;
}

export interface SkillArgs {
	what: string;
	/** The spot the goal names to set the object on, when it names one. */
	to?: string;
	/** The skill's amount, in its unit, when it has one. */
	amount?: number;
	/** Asks Claude about the picture now, when the run has an overseer. */
	oversee?: (kind: "aligned" | "gripped") => Promise<{ agree: boolean; why: string; move?: { right_cm: number; out_cm: number } } | null>;
}

export interface Skill {
	name: string;
	/** One sentence a vision model reads to choose this skill. */
	says: string;
	/**
	 * A skill with an amount lets the chooser pick how far, from these levels: its score is read between them, so the
	 * chooser can never answer below the first or above the last. Words cannot ask for an amount outside them.
	 */
	amount?: { says: string; unit: "cm" | "deg"; levels: readonly number[] };
	/** The skill can only succeed with Claude to ask; a run without an overseer never offers it. */
	needsOverseer?: true;
	/** Offered only when the planner's plan names it: special-purpose skills that otherwise dilute the decider's choice. */
	planned?: true;
	/** Whether the skill can run now; the chooser is offered only skills that can. */
	ready?(f: Facts): boolean;
	/** After it succeeds, Claude checks its claim from the pictures; `refute` undoes the claim when Claude disagrees. */
	checkpoint?: { kind: "found" | "gripped"; refute(s: Scratch): void };
	run(r: Robot, args: SkillArgs, scratch: Scratch): Promise<SkillResult>;
}

const DEG = 180 / Math.PI;
const r1 = (v: number) => Math.round(v * 10) / 10;

export const GRASP = {
	pitch_deg: 55,
	/**
	 * Tilts approach tries in turn. Around 55° the jaws span ~4 cm of depth, enough to absorb find's ±1.5 cm scatter;
	 * near vertical they span ~1 cm and the bottle ends up at the tips (run analysis, 2026-11-20).
	 */
	approach_pitches: [60, 55, 50, 45, 40, 65, 70],
	open_pct: 85,
	/** Grasp-point height when the caller gives none: above the bottle's middle, so it hangs plumb instead of pivoting in the jaws. */
	grip_cm: 4,
	/** Closing and Claude's line-up only make sense with the jaw tips down where they grip: below this. */
	grip_zone_cm: 7,
	/** About the middle of the objects this arm picks, for reading their sides from above. */
	mid_height_cm: 5,
	min_reach_cm: 14,
	/** A view whose centre ray is within about 25° of straight down reads the axis from the mask's centre. */
	steep_cos: 0.9,
	/** How far (in image widths) a held object's mask centre may shift when the arm rises a few cm. */
	held_max_shift: 0.06,
	/** Jev's yes, by eye, that the object is between the jaws, enough to call it held when the mask test is unsure. */
	held_seen: 0.6,
	max_reach_cm: 42,
	hover_cm: 13,
	/** Jaw tips at least this high clear the objects this arm picks, so sideways moves there cannot push them. */
	clear_cm: 11,
	/** Rounds of Claude's look-and-move before closing, and the largest move per round. */
	line_up_rounds: 3,
	line_up_max_cm: 4,
	/**
	 * Claude's line-up moves may take the jaws at most this far from where find_object put the object. With the object
	 * out of the wrist view at grip height, Claude kept asking for "out" until descend was refused at 45 cm (sim bench).
	 */
	line_up_max_drift_cm: 5,
	/** Things the jaws must never come down on; descend asks about each first. */
	keep_off: ["computer keyboard"],
	/**
	 * Which side of the opening the fixed jaw is on, seen from behind the arm: -1 left, the moving jaw closing from the
	 * right. Approach puts the fixed jaw beside the object, and a closed grip holds the object against it.
	 */
	fixed_jaw: -1 as -1 | 1,
	/**
	 * How far the fixed jaw's inner face sits from the object's near side while the jaws come down, room for find's
	 * scatter. Close first steps the fixed jaw in by this much, so the object is not left for the moving jaw to push
	 * across the gap: hinged above it, that jaw lands on a short object's top edge, tips it and stalls (sim).
	 */
	clearance_cm: 1.5,
	/** Close steps the fixed jaw in only with the jaws this close to where approach and descend put them. */
	step_in_within_cm: 0.7,
	/**
	 * How far past the clearance the step goes, so the jaw meets the object's side when the measured width reads wide
	 * (0.3-0.6 cm on sim boxes). Sim, 20 seeds with SAM's find: stepping 0 past lifted 3, 0.5 past lifted 10.
	 */
	step_past_cm: 0.5,
	/**
	 * The object's half-width when find could not measure it (the white bottle's). The mask's left and right extremes
	 * are the top's corners, so find measures it on the plane of the object's measured top, not mid-height (where a sim
	 * box of 2.6 read 4.4-4.5).
	 */
	radius_cm: 3.2,
	/** Two views' rays to the mask's top cross at the object's top when they miss by at most this and meet at least this steeply. */
	top_gap_cm: 0.5,
	top_angle_deg: 5,
	/** Measured sizes outside these are a misread mask, and find keeps the defaults instead. */
	height_range_cm: [2, 20] as const,
	/** An outline whose bottom is this far down the picture is cut by its edge: not placed as something on the desk. */
	edge_frac: 0.93,
	/** Room kept between a set-down object's side and anything else on the desk. */
	place_margin_cm: 1.5,
	radius_range_cm: [1, 5] as const,
	/**
	 * The jaw tips stop no lower than this below the object's measured top. Deeper, the open moving jaw, hinged above
	 * the object, swings down onto its top edge, pushes it over and stalls there before the fixed jaw touches it: in the
	 * sim, boxes 6-9 cm tall with the tips at 4 cm lifted 0 of 20; with the tips 2 cm below the top, 14 of 20 (true
	 * width, fixed jaw at the side). With measured sizes and the step in, 2.5 lifted 10 of 20 and 2 lifted 8.
	 */
	top_in_jaws_cm: 2.5,
	/** ...and at least this far below it, so the jaws close on the object's side rather than over its top. */
	top_below_cm: 1,
	/**
	 * Where the tips stop when find could not measure the object's height: low enough to close on a 2.5 cm tin (real
	 * arm, 2026-12-01), and every taller object this arm picks is between the jaws there too.
	 */
	unmeasured_grip_cm: 1.5,
	/** approach_side's tilts, level first: only level jaws turn a held object upside down with a half turn of the wrist. */
	side_pitches: [0, 10, 20, 30],
	/** How far short of the object's near side approach_side's jaw tips stop before sliding in. */
	side_gap_cm: 4,
	/** roll_wrist lifts a held object at least this high first, so it clears the desk as it turns. */
	roll_clear_cm: 15,
	/** set_down: how slowly it lowers, how much extra joint lag counts as touching, and how low it goes at most. */
	set_down_dps: 12,
	set_down_contact_deg: 3,
	set_down_floor_cm: 0.5,
	/**
	 * Spoons on the jaws (not yet fitted; every number here is a guess to set once they are): the roll that opens them
	 * up-down with level jaws, how far apart, how high the lower spoon skims, how far short of the edge it starts and
	 * how far under it goes (as a fraction of the half-width), how slowly it slides, and a flat thing's default half-width.
	 */
	spoon_roll_deg: 0,
	spoon_open_pct: 60,
	spoon_skim_cm: 0.8,
	spoon_gap_cm: 2,
	spoon_under_frac: 0.6,
	spoon_slide_dps: 15,
	spoon_lift_cm: 3,
	spoon_back_cm: 6,
	flat_half_cm: 5,
	roll_limit_deg: 175,
	/** The decision model's yes counts at this probability or more, and its no at this or less; between, Claude looks. */
	jev_sure_yes: 0.8,
	jev_sure_no: 0.25,
	/** A side-gripped object turned at least this far is upside down. */
	upside_down_deg: 150,
	/**
	 * How far past the object's axis the jaw tips go at a 55° tilt. Grips held with the tips 1.2-6 cm past the bottle's
	 * axis and missed (shoving it out) below that; deep errs safe.
	 */
	depth_cm: 3,
	lift_cm: 6,
	/** Lifting straight up stalls the shoulder past ~28 cm with a load; pull in while lifting. */
	lift_pull_in_cm: 4,
};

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
/** One view's answer, with what `measure` needs; `out` is set when the axis was put one radius past the base's near edge. */
type Sighting = { axis: Spot; box: Box; how: string; planes?: { left: readonly Placed[]; right: readonly Placed[] }; top?: Ray; out?: 1 | -1 };

/** Where the line through a mask point's placements on two planes crosses height `h`, by straight interpolation. */
function atHeight([a, b]: readonly Placed[], h: number): Spot | null {
	if (!a || !b || a.height_cm === b.height_cm) return null;
	const k = (h - a.height_cm) / (b.height_cm - a.height_cm);
	return { pan_deg: a.pan_deg + (b.pan_deg - a.pan_deg) * k, reach_cm: a.reach_cm + (b.reach_cm - a.reach_cm) * k, height_cm: h };
}

/**
 * An upright object's height and half-width, from the views find took of it. The mask's topmost point is the top's far
 * edge in each view, so two views' rays to it cross at the top's height (they missed by at most 0.3 cm on sim boxes,
 * and read within 0.5 cm of the true height). The mask's leftmost and rightmost points are the top's corners, so their
 * gap on the top's plane is the width; on a fixed mid-height plane a box of 5.2 read 8.1-8.8. Undefined when no pair of
 * views crosses cleanly or the numbers fall outside GRASP's ranges.
 */
async function measure(r: Robot, seen: readonly Sighting[]): Promise<{ size?: Size; top_cm?: number }> {
	const heights: number[] = [];
	for (let i = 0; i < seen.length; i++)
		for (let j = i + 1; j < seen.length; j++) {
			const [a, b] = [seen[i]!.top, seen[j]!.top];
			if (!a || !b) continue;
			const t = await r.triangulate({ ray: a }, { ray: b });
			r.log(`measure: views ${i + 1} and ${j + 1}'s rays to the mask top ${t.ok ? `cross at ${t.height_cm} cm, ${t.gap_cm} cm apart, ${r1(t.angle_deg)}° between them` : `do not cross: ${t.why}`}`);
			if (t.ok && t.gap_cm <= GRASP.top_gap_cm && t.angle_deg >= GRASP.top_angle_deg) heights.push(t.height_cm);
		}
	if (!heights.length) return {};
	const height_cm = middle(heights);
	const radii = seen.flatMap((v) => {
		if (!v.planes) return [];
		const [left, right] = [atHeight(v.planes.left, height_cm), atHeight(v.planes.right, height_cm)];
		return left && right ? [apart(left, right) / 2] : [];
	});
	if (!radii.length) return { top_cm: r1(height_cm) };
	const radius_cm = middle(radii);
	const within = (v: number, [lo, hi]: readonly [number, number]) => v >= lo && v <= hi;
	const size = within(height_cm, GRASP.height_range_cm) && within(radius_cm, GRASP.radius_range_cm) ? { height_cm: r1(height_cm), radius_cm: r1(radius_cm) } : undefined;
	return { ...(size ? { size } : {}), top_cm: r1(height_cm) };
}

const middle = (v: number[]) => [...v].sort((a, b) => a - b)[Math.floor((v.length - 1) / 2)]!;

/** One of SAM 3's numbered outlines in a wrist frame, placed around the arm (Robot.candidates). */
type Outline = Awaited<ReturnType<Robot["candidates"]>>["candidates"][number];

/**
 * An upright object's axis from its outline. Looking steeply down, the mask's centre lies over the axis whatever the
 * object's height; from further off, its lowest pixel is the base's near edge on the table, and the axis one radius on.
 * Null when the outline is out of the arm's reach.
 */
async function axisOf(r: Robot, what: string, seen: Outline): Promise<Sighting | null> {
	const steep = (seen.rays.centre?.dir[2] ?? 0) < -GRASP.steep_cos;
	let axis: Spot;
	let out: 1 | -1 | undefined;
	if (steep && seen.centre) axis = { pan_deg: seen.centre.pan_deg, reach_cm: seen.centre.reach_cm, height_cm: 0 };
	else if (seen.foot) {
		const from = await r.arm();
		out = seen.foot.reach_cm >= from.reach_cm ? 1 : -1;
		axis = { pan_deg: seen.foot.pan_deg, reach_cm: r1(seen.foot.reach_cm + out * GRASP.radius_cm), height_cm: 0 };
	} else return null;
	if (!inReach(r, what, seen, axis)) return null;
	return { axis, box: seen.box, how: steep ? "mask centre, from above" : "mask base, from the side", planes: seen.planes, ...(seen.rays.top ? { top: seen.rays.top } : {}), ...(out ? { out } : {}) };
}

function inReach(r: Robot, what: string, seen: Outline, axis: Spot): boolean {
	if (axis.reach_cm >= GRASP.min_reach_cm && axis.reach_cm <= GRASP.max_reach_cm) return true;
	r.log(`find ${what}: outline ${seen.n} ${JSON.stringify(seen.box)} puts it at reach ${axis.reach_cm} cm, out of the arm's range; ignored`);
	return false;
}

const OUTLINE_COLOURS = ["red", "blue", "yellow", "magenta", "cyan", "orange", "green", "white"];

/**
 * Which of the outlines in view is `what`, by the decider's eye on the numbered picture. A SAM prompt only proposes
 * outlines: on a frame where SAM scored "green tin" 0.25, "tin" outlined both tins, and h2o picked the right one at p 0.88.
 */
async function pick(r: Robot, what: string, seen: Awaited<ReturnType<Robot["candidates"]>>): Promise<Outline | null> {
	if (!seen.candidates.length || !seen.outlined) return (r.log(`find ${what}: SAM outlined nothing whole in view`), null);
	const answers = await r.askAbout(seen.outlined, {
		which: {
			type: "choice",
			instructions: `The picture has numbered coloured outlines. Which outline goes around the ${what}?`,
			criteria: {
				...Object.fromEntries(seen.candidates.map((c) => [String(c.n), `Outline ${c.n}, the ${OUTLINE_COLOURS[(c.n - 1) % OUTLINE_COLOURS.length]} one.`])),
				none: `None of the outlines goes around the ${what}.`,
			},
		},
	});
	const top = topChoice(answers.which);
	const outline = top && top.choice !== "none" && top.p >= PICK_MIN_P ? seen.candidates.find((c) => String(c.n) === top.choice) : undefined;
	r.log(`find ${what}: ${seen.candidates.length} outlines (${seen.candidates.map((c) => `${c.n} ${c.prompt}`).join(", ")}); the decider picked ${top ? `${top.choice} (p ${r1(top.p * 100) / 100})` : "nothing"}`);
	return outline ?? null;
}

/** Lower stops the held object's bottom this far above its resting place: a measured top is good to about half a centimetre. */
const STACK_GAP_CM = 0.5;

/** The decider's pick among the outlines counts only at this probability or more. */
const PICK_MIN_P = 0.4;
/** After the first view, the outline whose spot is nearest the last answer, within this, is the same object. */
const TRACK_CM = 6;

const apart = (a: Spot, b: Spot) => Math.hypot(a.reach_cm - b.reach_cm, ((a.pan_deg - b.pan_deg) / DEG) * (a.reach_cm + b.reach_cm) / 2);

/**
 * A pose to look at `axis` from: 10 cm nearer the base and above, where the mask's bottom edge shows the object's base;
 * an object close to the base is seen steeply from above instead.
 */
export const lookAt = (axis: Spot, nudge_cm = 0) =>
	axis.reach_cm >= 24
		? { pan_deg: axis.pan_deg, reach_cm: r1(axis.reach_cm - 10 + nudge_cm), height_cm: 17, pitch_deg: axis.reach_cm >= 30 ? 35 : 50 }
		: { pan_deg: axis.pan_deg, reach_cm: r1(Math.max(14, axis.reach_cm - 4 + nudge_cm)), height_cm: 16, pitch_deg: 60 };

/**
 * The other outlines in the view the object was picked from, as things on the desk to keep clear of: each one's axis
 * and its half-width at 2 cm up. Outlines cut by the picture's bottom edge (the fixed jaw, things under the camera)
 * and ones on the object itself are left out.
 */
async function othersAround(r: Robot, what: string, around: Outline[], axis: Spot): Promise<NonNullable<Scratch["others"]>> {
	const out: NonNullable<Scratch["others"]> = [];
	for (const c of around) {
		if (c.box.bottom > GRASP.edge_frac) continue;
		const at = await axisOf(r, `something beside the ${what}`, c);
		if (!at || apart(at.axis, axis) < GRASP.radius_cm) continue;
		const [left, right] = [atHeight(c.planes.left, 2), atHeight(c.planes.right, 2)];
		const radius_cm = left && right ? Math.min(GRASP.radius_range_cm[1] * 2, r1(apart(left, right) / 2)) : GRASP.radius_cm;
		out.push({ axis: at.axis, radius_cm });
	}
	r.log(`find ${what}: other things nearby: ${JSON.stringify(out)}`);
	return out;
}

/**
 * Where `what` stands. The decider picks it among SAM's outlines in the first view that shows it; one mask can take in a
 * neighbour or miss the base, so one view is not trusted: look again from a pose aimed at the first answer, take the
 * outline nearest it as the same object, and keep answers that agree within `agree_cm`.
 */
export async function find(r: Robot, what: string, o: { agree_cm?: number; views?: number } = {}): Promise<SkillResult & { axis?: Spot; size?: Size; others?: Scratch["others"] }> {
	const see = (c: Outline) => axisOf(r, what, c);
	const look = () => r.candidates(what, { height_cm: GRASP.mid_height_cm }).catch((e) => (r.log(`find ${what}: no outlines: ${(e as Error).message}`), null));
	if ((await r.arm()).height_cm < GRASP.hover_cm) await goTo(r, { height_cm: GRASP.hover_cm + 3 });
	let first: Sighting | null = null;
	let around: Outline[] = [];
	for (let i = -1; !first && i < SCAN.length; i++) {
		if (i >= 0) await goTo(r, SCAN[i]!);
		const seen = await look();
		const picked = seen && (await pick(r, what, seen));
		if (picked) first = await see(picked);
		if (first && seen) around = seen.candidates.filter((c) => c !== picked);
	}
	if (!first) return { ok: false, why: `${what} not picked out from any scan pose` };
	const seen = [first];
	r.log(`find ${what}: mask ${JSON.stringify(first.box)} (${first.how}) -> axis ${JSON.stringify(first.axis)}`);
	for (let v = 1; v < (o.views ?? 4); v++) {
		const last = seen.at(-1)!.axis;
		await goTo(r, lookAt(last, v === 1 ? 0 : -3));
		const outlines = (await look())?.candidates ?? [];
		const sightings = (await Promise.all(outlines.map(see))).filter((x): x is Sighting => x !== null);
		const next = sightings.sort((a, b) => apart(a.axis, last) - apart(b.axis, last))[0];
		if (!next || apart(next.axis, last) > TRACK_CM) {
			r.log(`find ${what}: no outline within ${TRACK_CM} cm of ${JSON.stringify(last)} from this view`);
			continue;
		}
		r.log(`find ${what}: mask ${JSON.stringify(next.box)} (${next.how}) -> axis ${JSON.stringify(next.axis)}`);
		const match = seen.find((s) => apart(s.axis, next.axis) <= (o.agree_cm ?? 2));
		seen.push(next);
		if (match) {
			const { size, top_cm } = await measure(r, seen);
			// Rays to its top that cross higher than anything standing on the desk: the outline follows the camera (the
			// fixed jaw does), so it is not the object (a pick put a "bottle" 21.6 cm tall and the jaws closed 5 cm short).
			if (top_cm !== undefined && top_cm > GRASP.height_range_cm[1]) {
				r.log(`find ${what}: the tracked outline's top is ${top_cm} cm up, higher than anything on the desk; not the object`);
				return { ok: false, why: `the outline picked as the ${what} measured ${top_cm} cm tall, so it is not on the desk (likely part of the gripper)` };
			}
			// A side view put the axis one default radius past the base's near edge: move it by the measured one.
			const fix = (v: Sighting) => (size && v.out ? v.out * (size.radius_cm - GRASP.radius_cm) : 0);
			const axis = { pan_deg: r1((match.axis.pan_deg + next.axis.pan_deg) / 2), reach_cm: r1((match.axis.reach_cm + fix(match) + next.axis.reach_cm + fix(next)) / 2), height_cm: 0 };
			const others = await othersAround(r, what, around, axis);
			return { ok: true, why: `two views agree within ${o.agree_cm ?? 2} cm${size ? `; ${size.height_cm} cm tall, ${r1(2 * size.radius_cm)} cm wide` : ""}${others.length ? `; ${others.length} other thing${others.length > 1 ? "s" : ""} on the desk nearby` : ""}`, axis, ...(size ? { size } : {}), others };
		}
	}
	if (seen.length === 1 && first.how.includes("above")) return { ok: true, why: "one view; the others did not see it", axis: first.axis };
	return { ok: false, why: `views disagree: ${JSON.stringify(seen.map((s) => s.axis))}` };
}

/**
 * The grasp-point spot that puts the fixed jaw `clearance` beside an upright object's side, on GRASP.fixed_jaw's side.
 * The grasp point is the fixed jaw's tip, which stands `depthAt` past the axis, so the turn is taken at its reach.
 */
export function besideFixedJaw(axis: Spot, height_cm: number, o: { radius_cm?: number; clearance_cm?: number; pitch_deg?: number } = {}): Spot {
	const side = (o.radius_cm ?? GRASP.radius_cm) + (o.clearance_cm ?? GRASP.clearance_cm);
	const reach_cm = axis.reach_cm + depthAt(o.pitch_deg ?? GRASP.pitch_deg);
	return { pan_deg: r1(axis.pan_deg + GRASP.fixed_jaw * Math.asin(Math.min(1, side / reach_cm)) * DEG), reach_cm: r1(reach_cm), height_cm };
}

/**
 * Where a held object's axis sits from the grasp point: closing pushes it against the fixed jaw, so one half-width to
 * the moving jaw's side of it, and as far in from the tips as it stood when the jaws closed.
 */
function heldOffset(s: Scratch, grasp: Spot): { side_cm: number; out_cm: number } {
	const out_cm = s.target ? r1(s.target.reach_cm - grasp.reach_cm) : -depthAt(s.pitch_deg ?? GRASP.pitch_deg);
	return { side_cm: r1(-GRASP.fixed_jaw * (s.size?.radius_cm ?? GRASP.radius_cm)), out_cm };
}

/** Where the held object's axis is when the grasp point is at `here`. */
const heldAxis = (here: Spot, held: NonNullable<Scratch["held"]>): Spot => {
	const o = held.offset ?? { side_cm: 0, out_cm: 0 };
	const reach_cm = here.reach_cm + o.out_cm;
	return { pan_deg: here.pan_deg + (o.side_cm / reach_cm) * DEG, reach_cm, height_cm: 0 };
};

/** How far past the object's axis the tips go at a tilt, scaled from GRASP.depth_cm at 55°. */
export const depthAt = (pitch_deg: number) => r1((GRASP.depth_cm * Math.cos((pitch_deg * Math.PI) / 180)) / Math.cos((55 * Math.PI) / 180));

/**
 * Whether the object rides in the jaws: a held object moves with the wrist camera, so its mask barely shifts or
 * shrinks when the arm rises `cm`; one left on the desk shrinks and slides. Held a few cm from the lens, SAM can miss
 * it or take in the jaws, so Jev's eye on the grip backs the mask test up. Grip current alone also reads "holding" on a
 * jaw jammed on an edge or on something else.
 */
export async function holds(r: Robot, what: string, cm = 3): Promise<{ held: boolean; why: string }> {
	const look = () => r.segment(what).catch((e) => ({ found: false as const, score: 0, error: (e as Error).message }));
	const a = await look();
	await goBy(r, { height_cm: cm });
	const b = a.found ? await look() : a;
	let rode = false;
	let test: string;
	if (a.found && b.found) {
		const moved = Math.hypot(b.centroid.u - a.centroid.u, b.centroid.v - a.centroid.v);
		const grew = Math.sqrt(b.area / Math.max(1e-4, a.area));
		rode = moved <= GRASP.held_max_shift && grew > 0.85;
		test = `mask moved ${moved.toFixed(3)} and scaled ${grew.toFixed(2)}x when the arm rose ${cm} cm`;
	} else test = `no mask of the ${what} ${a.found ? `after the arm rose ${cm} cm` : "before rising"}`;
	const seen = await r.check(`Is the ${what} held between the gripper's two jaws?`);
	return { held: rode || seen >= GRASP.held_seen, why: `${test}; held between the jaws by eye p ${seen}` };
}

/** The spot `cm` to the arm's left (negative: right) of `from` along a straight line, at the same reach. */
export function sideways(from: Spot, cm: number): Spot {
	return { ...from, pan_deg: r1(from.pan_deg - 2 * Math.asin(cm / 2 / from.reach_cm) * DEG) };
}

const spotOf = (a: { pan_deg: number; reach_cm: number; height_cm: number }): Spot => ({ pan_deg: a.pan_deg, reach_cm: a.reach_cm, height_cm: a.height_cm });

async function carryTo(r: Robot, s: Scratch, cm: number): Promise<SkillResult> {
	const held = s.held!;
	// Past anything find saw there: further the same way first, then short of it.
	const room = (s.size?.radius_cm ?? GRASP.radius_cm) + GRASP.place_margin_cm;
	const blocker = (go: number) => (s.others ?? []).find((o) => apart(heldAxis(sideways(held.grasp, go), held), o.axis) < room + o.radius_cm);
	const sign = cm >= 0 ? 1 : -1;
	const tries = [0, 2, 4, 6, -2, -4].map((d) => cm + sign * d).filter((go) => Math.sign(go) === sign);
	const go = tries.find((g) => !blocker(g));
	if (go === undefined) return { ok: false, why: `something on the desk is in the way ${Math.abs(cm)} cm ${sign > 0 ? "left" : "right"} (at ${JSON.stringify(blocker(cm)!.axis)}), and 2-6 cm either side of it too` };
	const to = sideways(held.grasp, go);
	s.place = to;
	const now = await r.arm();
	await goBy(r, { pan_deg: to.pan_deg - now.pan_deg });
	const at = await goTo(r, { reach_cm: to.reach_cm });
	const moved = go !== cm ? ` (not ${Math.abs(cm)}: something stands at ${JSON.stringify(blocker(cm)!.axis)})` : "";
	return { ok: true, why: `carried over the spot ${Math.abs(go)} cm ${sign > 0 ? "left" : "right"} of where it was picked up${moved}; ${at.result}` };
}

/** Carries the held object at its carrying height until its axis (not the jaws) is over the found target's centre. */
async function carryOnto(r: Robot, s: Scratch): Promise<SkillResult> {
	const o = s.held!.offset ?? { side_cm: 0, out_cm: 0 };
	const onto = s.onto!;
	const reach_cm = r1(onto.reach_cm - o.out_cm);
	const to = { pan_deg: r1(onto.pan_deg - (o.side_cm / onto.reach_cm) * DEG), reach_cm, height_cm: 0 };
	s.place = to;
	const now = await r.arm();
	// The held object's bottom clears the target's top (an unmeasured one is taken as 10 cm tall).
	const clear = Math.max(GRASP.clear_cm, r1(s.held!.grasp.height_cm + (s.onto_top_cm ?? GRASP.height_range_cm[1] / 2) + 3));
	if (now.height_cm < clear) await goTo(r, { height_cm: clear });
	await goBy(r, { pan_deg: to.pan_deg - now.pan_deg });
	const at = await goTo(r, { reach_cm: to.reach_cm });
	return { ok: at.result === "moved", why: `carried the object over the target at ${JSON.stringify(onto)} (jaws at pan ${to.pan_deg}°, reach ${to.reach_cm} cm); ${at.result}` };
}

/**
 * The decider's eye for the last centimetres over the target: move the held object at carrying height, and take the
 * target to be where the move says it is, so carry_to_target does not undo the correction.
 */
function shiftHeld(name: string, says: string, dir: { side?: 1 | -1; out?: 1 | -1 }): Skill {
	return {
		name,
		says,
		amount: { says: "How far should the held object move?", unit: "cm", levels: [0.5, 1, 2, 3, 5] },
		ready: (f) => f.object_held && f.target_located === true && !f.at_set_down_height,
		run: async (r, a, s) => {
			const cm = a.amount ?? 1;
			const now = await r.arm();
			const pan = dir.side ? (-dir.side * cm / now.reach_cm) * DEG : 0;
			const out = dir.out ? dir.out * cm : 0;
			const m = await goBy(r, { ...(pan ? { pan_deg: r1(pan) } : {}), ...(out ? { reach_cm: out } : {}) });
			if (s.onto) s.onto = { ...s.onto, pan_deg: r1(s.onto.pan_deg + pan), reach_cm: r1(s.onto.reach_cm + out) };
			if (s.place) s.place = { ...s.place, pan_deg: r1(s.place.pan_deg + pan), reach_cm: r1(s.place.reach_cm + out) };
			return { ok: m.result === "moved", why: `held object moved ${cm} cm ${name.replace("shift_", "")}: ${m.result}` };
		},
	};
}


/** Changes the held object's tilt by the amount, the jaw tips staying put (`dir` 1: steeper down). */
function tilt(name: string, says: string, dir: 1 | -1): Skill {
	return {
		name,
		says,
		amount: { says: "How many degrees?", unit: "deg", levels: [10, 20, 45] },
		planned: true,
		ready: (f) => f.object_held,
		run: async (r, a) => {
			const m = await goBy(r, { pitch_deg: dir * (a.amount ?? 20) });
			return { ok: m.result === "moved", why: `jaws tilted ${m.arm.pitch_deg}° down: ${m.result}` };
		},
	};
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
			// The object is taken to be where the jaws actually went, not where they were sent (a move can stop short).
			if (s.target) s.target = { ...s.target, pan_deg: r1(s.target.pan_deg + m.arm.pan_deg - now.pan_deg), reach_cm: r1(s.target.reach_cm + m.arm.reach_cm - now.reach_cm) };
			s.eye_moved = true;
			return { ok: m.result === "moved", why: `jaws moved ${cm} cm ${name.replace("nudge_", "")}: ${m.result}` };
		},
	};
}


/** Moves the open jaws by a correction: sideways moves rise above the object first so the jaws don't shove it. */
async function shift(r: Robot, s: Scratch, right_cm: number, out_cm: number): Promise<void> {
	const now = await r.arm();
	const pan = r1((right_cm / now.reach_cm) * DEG);
	if (Math.abs(right_cm) >= 0.3) {
		const low = now.height_cm < GRASP.clear_cm;
		if (low) await goTo(r, { height_cm: GRASP.clear_cm });
		await goBy(r, { pan_deg: pan, ...(out_cm ? { reach_cm: out_cm } : {}) });
		if (low) await goTo(r, { height_cm: now.height_cm });
	} else if (out_cm) await goBy(r, { reach_cm: out_cm });
	const after = await r.arm();
	if (s.target) s.target = { ...s.target, pan_deg: r1(s.target.pan_deg + after.pan_deg - now.pan_deg), reach_cm: r1(s.target.reach_cm + after.reach_cm - now.reach_cm) };
	s.eye_moved = true;
}

/** Claude lines the open jaws up on the object, a few rounds of look and move; null when there is no Claude to ask. */
async function lineUp(r: Robot, a: SkillArgs, s: Scratch): Promise<SkillResult | null> {
	// The fast decision model looks first; Claude's slower look-and-move only when it is not sure.
	const p = await r.check(`Is the ${a.what} between the gripper's open jaws, ready for them to close on it?`);
	if (p >= GRASP.jev_sure_yes) return { ok: true, why: `the decision model sees it between the jaws (p ${p})` };
	if (!a.oversee) return { ok: p > GRASP.jev_sure_no, why: `the decision model is ${p > GRASP.jev_sure_no ? "unsure whether" : "fairly sure not"} it is between the jaws (p ${p})` };
	const moves: string[] = [];
	for (let round = 0; round < GRASP.line_up_rounds; round++) {
		const v = await a.oversee("aligned");
		if (!v) return null;
		if (v.agree) return { ok: true, why: `Claude sees the object in the jaw opening${moves.length ? ` after ${moves.join(", ")}` : ""}` };
		const m = v.move;
		if (!m || (Math.abs(m.right_cm) < 0.3 && Math.abs(m.out_cm) < 0.3)) return { ok: false, why: `Claude does not see the object in the opening and gave no move: ${v.why}` };
		const right = Math.max(-GRASP.line_up_max_cm, Math.min(GRASP.line_up_max_cm, m.right_cm));
		const out = Math.max(-GRASP.line_up_max_cm, Math.min(GRASP.line_up_max_cm, m.out_cm));
		if (s.found && s.target) {
			const now = await r.arm();
			const next = { ...s.target, pan_deg: s.target.pan_deg + (right / now.reach_cm) * DEG, reach_cm: s.target.reach_cm + out };
			if (apart(next, s.found) > GRASP.line_up_max_drift_cm) {
				s.target = undefined;
				return { ok: false, why: `Claude's move (${r1(right)} cm right, ${r1(out)} cm out) would take the jaws more than ${GRASP.line_up_max_drift_cm} cm from where the object was found; it is likely out of view, so find it again` };
			}
		}
		await shift(r, s, right, out);
		moves.push(`${r1(right)} cm right, ${r1(out)} cm out`);
	}
	return { ok: false, why: `not lined up after ${GRASP.line_up_rounds} rounds (${moves.join("; ")})` };
}

/** Small steps; the chooser picks one at a time from the picture and the facts, and each does its own careful motion. */
export const SKILLS: readonly Skill[] = [
	{
		name: "find_object",
		says: "Look for the object and work out where it stands on the desk.",
		ready: (f) => !f.object_held,
		checkpoint: { kind: "found", refute: (s) => void (s.target = undefined) },
		run: async (r, a, s) => {
			const found = await find(r, a.what);
			if (found.axis) s.target = s.found = found.axis;
			if (found.axis) s.size = found.size;
			if (found.axis) s.others = found.others;
			s.set_down = false;
			return found;
		},
	},
	{
		name: "find_target",
		says: "Look for the spot or object the goal names to set the object on, and work out where it is and how high its top is.",
		ready: (f) => f.target_located === false,
		run: async (r, a, s) => {
			if (!a.to) return { ok: false, why: "the goal names no spot to set the object on" };
			// A measured height is a top to stack on; a flat spot measures nothing, and lower then finds the top by touch.
			const found = await find(r, a.to);
			if (found.axis) {
				s.onto = found.axis;
				s.onto_top_cm = found.size?.height_cm;
			}
			return found;
		},
	},
	{
		name: "approach",
		says: "Open the jaws and move them above the object, pointing down as steeply as the arm can, just to its left, ready to come straight down around it.",
		ready: (f) => f.object_located && !f.object_held,
		run: async (r, a, s) => {
			await letGo(r, s);
			const tried: string[] = [];
			for (const pitch_deg of GRASP.approach_pitches)
				for (const hover of [GRASP.clear_cm + 1, GRASP.clear_cm]) {
					try {
						await r.moveTo({ ...besideFixedJaw(s.target!, hover, { pitch_deg, ...(s.size ? { radius_cm: s.size.radius_cm } : {}) }), pitch_deg });
						s.pitch_deg = pitch_deg;
						s.side = false;
						s.eye_moved = false;
						return { ok: true, why: `jaws open ${hover} cm up, above and left of the object at ${JSON.stringify(s.target)}, tilted ${pitch_deg}°` };
					} catch (e) {
						if (!String((e as Error).message).startsWith("refused")) throw e;
						tried.push(`${pitch_deg}° at ${hover} cm`);
					}
				}
			return { ok: false, why: `the arm cannot reach above the object at any tilt tried (${tried.join(", ")}); it may be too far out` };
		},
	},
	nudge("nudge_left", "Move the jaws a little toward image left (the arm's left), to line the object up between them.", { side: 1 }),
	nudge("nudge_right", "Move the jaws a little toward image right (the arm's right), to line the object up between them.", { side: -1 }),
	nudge("nudge_out", "Move the jaws a little away from the base (toward image up).", { out: 1 }),
	nudge("nudge_in", "Move the jaws a little toward the base (toward image down).", { out: -1 }),
	{
		name: "descend",
		says: "Lower the open jaws straight down around the object, when the object is just right of the fixed jaw with room in between.",
		amount: { says: "How high above the desk should the jaw tips stop? Above the object's middle keeps it upright when lifted.", unit: "cm", levels: [1.5, 3, 4.5, 6, 8] },
		ready: (f) => f.jaws_beside_object && !f.object_held && !f.jaws_from_side,
		run: async (r, a, s) => {
			if ((await r.arm()).grip !== "open") await letGo(r, s);
			for (const thing of GRASP.keep_off) {
				const p = await r.check(`Is a ${thing} directly below the gripper's jaws, where they would land if they moved straight down?`);
				if (p > 0.5) return { ok: false, why: `refused to go down: a ${thing} looks to be under the jaws (p ${p})` };
			}
			const want = a.amount ?? GRASP.grip_cm;
			// The tips stop between top_in_jaws_cm and top_below_cm under a measured top; with no measured height, low,
			// since the decider cannot judge one from the picture (it sent them to 3.4-4.1 cm over a 2.5 cm tin).
			const [lo, hi] = s.size ? [r1(s.size.height_cm - GRASP.top_in_jaws_cm), r1(s.size.height_cm - GRASP.top_below_cm)] : [0, GRASP.unmeasured_grip_cm];
			const at = Math.min(Math.max(want, lo), Math.max(hi, lo));
			const down = await goTo(r, { height_cm: at });
			const held = at !== want ? ` (not ${want}: ${s.size ? `they stop ${GRASP.top_below_cm}-${GRASP.top_in_jaws_cm} cm below the object's measured ${s.size.height_cm} cm top` : "the object's height is unmeasured, so they grip low"})` : "";
			const said = `jaw tips at ${down.arm.height_cm} cm${held}: ${down.result}`;
			const lined = await lineUp(r, a, s);
			return lined ? { ok: lined.ok, why: `${said}; ${lined.why}` } : { ok: down.result === "moved", why: said };
		},
	},
	{
		name: "line_up",
		needsOverseer: true,
		says: "Ask Claude to look and move the open jaws a little, until the object sits in the jaw opening ready to close on.",
		ready: (f) => f.object_located && !f.object_held && f.gripper === "open" && f.jaw_tip_height_cm < GRASP.grip_zone_cm,
		run: async (r, a, s) => (await lineUp(r, a, s)) ?? { ok: false, why: "no Claude to ask in this run" },
	},
	{
		name: "close",
		says: "Close the jaws on the object.",
		// A missed close forgets where the object is (it was likely pushed): closing again in the same place cannot help.
		ready: (f) => f.object_located && f.gripper === "open" && !f.object_held && f.jaw_tip_height_cm < GRASP.grip_zone_cm,
		run: async (r, _a, s) => {
			const now = await r.arm();
			let stepped = "";
			if (s.target && !s.eye_moved && apart(now, besideFixedJaw(s.target, now.height_cm, { pitch_deg: s.pitch_deg ?? GRASP.pitch_deg, ...(s.size ? { radius_cm: s.size.radius_cm } : {}) })) < GRASP.step_in_within_cm) {
				const cm = GRASP.clearance_cm + GRASP.step_past_cm;
				const to = sideways(now, GRASP.fixed_jaw * cm);
				await goBy(r, { pan_deg: r1(to.pan_deg - now.pan_deg) });
				stepped = `the fixed jaw stepped ${r1(cm)} cm in, against the object's side; `;
			}
			const g = await r.grip("close");
			s.closed_at = spotOf(g.arm);
			if (g.grip === "empty") {
				await r.grip("open", GRASP.open_pct);
				s.target = undefined;
				return { ok: false, why: "the jaws closed on nothing, so the object is not between them; a missed close usually pushes it away, so find it again" };
			}
			const said = { holding: "the jaws stopped part way: something is between them", empty: "the jaws closed on nothing", jammed: "the jaws stopped almost at once", open: "the jaws are open", dropped: "it slipped out", unknown: "unknown" }[g.grip as string] ?? g.grip;
			return { ok: g.grip === "holding", why: stepped + said };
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
			if (held) {
				const grasp = s.closed_at ?? spotOf(before);
				s.held = { what: a.what, grasp, offset: heldOffset(s, grasp), roll_deg: before.roll_deg, side: Boolean(s.side) };
			} else s.bad_grip = true;
			return { ok: held, why: held ? `the object rides in the jaws (${why})` : `the jaws hold something, but not the object (${why})`, ...(claude ? { claude_checked: true } : {}) };
		},
	},
	{
		name: "carry_to_target",
		says: "Carry the held object, at its carrying height, until it is above the spot the goal names.",
		ready: (f) => f.object_held && f.target_located === true && !f.over_target && !f.at_set_down_height,
		run: (r, _a, s) => carryOnto(r, s),
	},
	shiftHeld("shift_left", "Move the held object a little toward image left (the arm's left), to bring it over the target spot.", { side: 1 }),
	shiftHeld("shift_right", "Move the held object a little toward image right (the arm's right), to bring it over the target spot.", { side: -1 }),
	shiftHeld("shift_out", "Move the held object a little away from the base (toward image up), to bring it over the target spot.", { out: 1 }),
	shiftHeld("shift_in", "Move the held object a little toward the base (toward image down), to bring it over the target spot.", { out: -1 }),
	{
		name: "move_left",
		says: "Carry the held object to the arm's left, at its carrying height.",
		amount: { says: "How far left of where it was picked up should it go?", unit: "cm", levels: [5, 8, 10, 15, 20] },
		ready: (f) => f.object_held && !f.at_set_down_height && f.target_located === undefined,
		run: (r, a, s) => carryTo(r, s, a.amount ?? 10),
	},
	{
		name: "move_right",
		says: "Carry the held object to the arm's right, at its carrying height.",
		amount: { says: "How far right of where it was picked up should it go?", unit: "cm", levels: [5, 8, 10, 15, 20] },
		ready: (f) => f.object_held && !f.at_set_down_height && f.target_located === undefined,
		run: (r, a, s) => carryTo(r, s, -(a.amount ?? 10)),
	},
	{
		name: "lower",
		says: "Lower the held object straight down until it stands on the desk, or on the spot or object the goal names, here.",
		// With a target named, only over it: lowering short of it sets the object down in the wrong place.
		ready: (f) => f.object_held && !f.at_set_down_height && f.over_target !== false,
		run: async (r, _a, s) => {
			const at = setDownAt(s);
			const on = s.onto ? (s.onto_top_cm ? `on the target's top, ${s.onto_top_cm} cm up` : "on the target") : "on the desk";
			await goTo(r, { height_cm: at + 2.5 });
			const down = await goTo(r, { height_cm: at + (s.onto_top_cm ? STACK_GAP_CM : 0.3) });
			// Stopped on the way down: the object met the target's top higher than measured (or than the desk, when unmeasured).
			if (s.onto && down.result !== "moved" && down.arm.height_cm > at + 1.5) {
				s.onto_top_cm = r1(down.arm.height_cm - s.held!.grasp.height_cm);
				return { ok: true, why: `the object met resistance with the jaw tips at ${down.arm.height_cm} cm (${down.result}): taken as resting on the target, ${s.onto_top_cm} cm up` };
			}
			return { ok: true, why: `jaw tips at ${down.arm.height_cm} cm, the held object ${on}: ${down.result}` };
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
				return { ok: true, why: `let go of the object ${s.onto ? "on the target" : "on the desk"}` };
			}
			return { ok: true, why: await letGo(r, s) };
		},
	},
	{
		name: "approach_side",
		planned: true,
		says: "Open the jaws and bring them in level with the object's middle from the base side, the object between them, ready to close: a grip from the side, which a half turn of the wrist turns upside down.",
		ready: (f) => f.object_located && !f.object_held,
		run: async (r, a, s) => {
			await letGo(r, s);
			const radius = s.size?.radius_cm ?? GRASP.radius_cm;
			const height_cm = r1(Math.max(GRASP.unmeasured_grip_cm + 1, (s.size?.height_cm ?? 2 * GRASP.mid_height_cm) / 2));
			const axis = s.target!;
			const tried: string[] = [];
			for (const pitch_deg of GRASP.side_pitches) {
				const at = besideFixedJaw(axis, height_cm, { pitch_deg, radius_cm: radius });
				// Short of the object on the base side, the same distance to the fixed jaw's side, then straight in.
				const short_reach = r1(axis.reach_cm - radius - GRASP.side_gap_cm);
				const side = radius + GRASP.clearance_cm;
				const short = { pan_deg: r1(axis.pan_deg + GRASP.fixed_jaw * Math.asin(Math.min(1, side / short_reach)) * DEG), reach_cm: short_reach };
				try {
					await goTo(r, { height_cm: Math.max((await r.arm()).height_cm, GRASP.clear_cm) });
					await r.moveTo({ ...short, height_cm: GRASP.clear_cm, pitch_deg });
					await r.moveTo({ ...short, height_cm, pitch_deg });
					const inn = await r.moveTo({ ...at, pitch_deg });
					s.pitch_deg = pitch_deg;
					s.side = true;
					s.eye_moved = false;
					return { ok: inn.result === "moved", why: `jaws open and level ${height_cm} cm up, tilted ${pitch_deg}°, slid in around the object at ${JSON.stringify(axis)} from the base side: ${inn.result}` };
				} catch (e) {
					if (!String((e as Error).message).startsWith("refused")) throw e;
					tried.push(`${pitch_deg}°`);
				}
			}
			return { ok: false, why: `the arm cannot come in level beside the object at any tilt tried (${tried.join(", ")})` };
		},
	},
	{
		name: "roll_wrist",
		planned: true,
		says: "Turn the wrist about the jaws' own axis. With the jaws level, half a turn (180°) turns a held object upside down; with something held, it first rises clear of the desk.",
		amount: { says: "How far should the wrist turn?", unit: "deg", levels: [90, 180] },
		// For turning a held object; once it is upside down, another turn only undoes it.
		ready: (f) => f.object_held && !f.held_upside_down,
		run: async (r, a, s) => {
			const now = await r.arm();
			if (s.held && now.height_cm < GRASP.roll_clear_cm) await goTo(r, { height_cm: GRASP.roll_clear_cm });
			// A quarter or a half turn, never in between (the decider's amount reads between levels: it turned 138° for a flip).
			const quarter = (a.amount ?? 180) < 135;
			// A half turn goes whichever way the wrist has room for; past its stop the cable winds tight (it stalled, and the bus browned out).
			const deg = quarter ? 90 : Math.abs(now.roll_deg + 180) <= GRASP.roll_limit_deg ? 180 : -180;
			if (Math.abs(now.roll_deg + deg) > GRASP.roll_limit_deg) return { ok: false, why: `the wrist is at ${now.roll_deg}°: turning ${deg}° more would pass its stop at ±${GRASP.roll_limit_deg}°` };
			const m = await goBy(r, { roll_deg: deg });
			return { ok: m.result === "moved", why: `wrist turned ${deg}° to ${m.arm.roll_deg}°: ${m.result}` };
		},
	},
	tilt("tilt_down", "Tilt the jaws to point further down, keeping the jaw tips where they are.", 1),
	tilt("tilt_up", "Tilt the jaws to point less steeply down (toward level), keeping the jaw tips where they are.", -1),
	{
		name: "move_up",
		planned: true,
		says: "Move the held object straight up.",
		amount: { says: "How far up?", unit: "cm", levels: [1, 2, 5, 10] },
		// Primitives for a held object: with nothing held, a small decision model reached for them aimlessly (7 move_downs in a row).
		ready: (f) => f.object_held,
		run: async (r, a) => {
			const m = await goBy(r, { height_cm: a.amount ?? 2 });
			return { ok: m.result === "moved", why: `jaw tips at ${m.arm.height_cm} cm: ${m.result}` };
		},
	},
	{
		name: "move_down",
		planned: true,
		says: "Move the held object straight down; it stops if it presses on something.",
		amount: { says: "How far down?", unit: "cm", levels: [1, 2, 5, 10] },
		ready: (f) => f.object_held && f.jaw_tip_height_cm > 1,
		run: async (r, a) => {
			const m = await goBy(r, { height_cm: -(a.amount ?? 2) });
			return { ok: true, why: `jaw tips at ${m.arm.height_cm} cm: ${m.result}` };
		},
	},
	{
		name: "slide_under",
		planned: true,
		says: "For a flat thing lying on the desk (a slice of bread or meat): spoons level and opened up-down, the lower spoon slides in just above the desk from the base side until it is under the thing, then the upper spoon closes gently on top and it lifts a little.",
		ready: (f) => f.object_located && !f.object_held,
		run: async (r, a, s) => {
			await letGo(r, s);
			const axis = s.target!;
			const half = s.size?.radius_cm ?? GRASP.flat_half_cm;
			const tried: string[] = [];
			for (const pitch_deg of GRASP.side_pitches) {
				// Lower spoon's tip: just short of the near edge, then in until it reaches past the middle.
				const start = { pan_deg: axis.pan_deg, reach_cm: r1(axis.reach_cm - half - GRASP.spoon_gap_cm), height_cm: GRASP.spoon_skim_cm };
				const under = { ...start, reach_cm: r1(axis.reach_cm + half * GRASP.spoon_under_frac) };
				try {
					await goTo(r, { height_cm: Math.max((await r.arm()).height_cm, GRASP.clear_cm) });
					await r.moveTo({ ...start, height_cm: GRASP.clear_cm, pitch_deg, roll_deg: GRASP.spoon_roll_deg });
					await r.grip("open", GRASP.spoon_open_pct);
					await r.moveTo({ ...start, pitch_deg });
					const slid = await r.moveTo({ ...under, pitch_deg }, { speed_dps: GRASP.spoon_slide_dps });
					const g = await r.grip("close");
					s.closed_at = spotOf(g.arm);
					if (g.grip === "empty") return { ok: false, why: `slid under and closed on nothing (${slid.result}): the spoon missed it` };
					await goBy(r, { height_cm: GRASP.spoon_lift_cm });
					s.held = { what: a.what, grasp: spotOf(g.arm), roll_deg: g.arm.roll_deg, side: true };
					s.pitch_deg = pitch_deg;
					return { ok: true, why: `slid under at ${pitch_deg}° (${slid.result}), closed (${g.grip}) and lifted ${GRASP.spoon_lift_cm} cm` };
				} catch (e) {
					if (!String((e as Error).message).startsWith("refused")) throw e;
					tried.push(`${pitch_deg}°`);
				}
			}
			return { ok: false, why: `no level-enough tilt reaches the near edge (${tried.join(", ")}); it may be too close to the base` };
		},
	},
	{
		name: "place_on_stack",
		planned: true,
		says: "With a layer held over the stack (or the spot) the goal names: set it down until it touches, open, and rise clear.",
		ready: (f) => f.object_held,
		run: async (r, _a, s) => {
			const from = await r.arm();
			const m = await goTo(r, { height_cm: GRASP.set_down_floor_cm }, { speed_dps: GRASP.set_down_dps, contact_deg: GRASP.set_down_contact_deg });
			const touched = m.result !== "moved";
			await r.grip("open", GRASP.spoon_open_pct);
			s.held = undefined;
			s.set_down = true;
			await goBy(r, { reach_cm: -GRASP.spoon_back_cm });
			await goTo(r, { height_cm: Math.max(from.height_cm, GRASP.clear_cm) });
			return { ok: touched, why: touched ? `set down at ${m.arm.height_cm} cm (${m.result}), opened and backed off` : `went down to ${m.arm.height_cm} cm without touching, opened anyway` };
		},
	},
	{
		name: "set_down",
		planned: true,
		says: "Lower whatever is held slowly, straight down, until it touches the desk (or what is under it), and stop there without letting go.",
		ready: (f) => f.object_held,
		run: async (r, _a, s) => {
			const from = await r.arm();
			// Slow, and stopping at a light touch: a few degrees more lag than the load already causes.
			const m = await goTo(r, { height_cm: GRASP.set_down_floor_cm }, { speed_dps: GRASP.set_down_dps, contact_deg: GRASP.set_down_contact_deg });
			const touched = m.result !== "moved";
			if (touched && s.onto) s.onto_top_cm = r1(m.arm.height_cm - (s.held?.grasp.height_cm ?? 0));
			return { ok: touched, why: touched ? `touched down: the jaw tips stopped at ${m.arm.height_cm} cm (from ${from.height_cm} cm): ${m.result}` : `went all the way down to ${m.arm.height_cm} cm without touching anything` };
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
		// Up high it is already clear: offering it there only dilutes the choice.
		ready: (f) => f.jaw_tip_height_cm < GRASP.hover_cm,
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
