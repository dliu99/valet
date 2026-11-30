/**
 * The bench's privileged side: armd's grading routes (/sim/*) and a decider that answers every question from the sim's
 * truth. The oracle is an upper bound: with its choices, what still fails is the skills' or the motion's doing, not the
 * decisions'. Its step is also the label the bench logs beside every other decider's choice. Never used off the bench.
 */
import type { Answer, Answers, DecisionModel, DecisionRequest, Question } from "./decision.ts";
import { GRASP, graspAt, type Facts } from "./skills.ts";

const DEG = 180 / Math.PI;

/** What armd's POST /sim/truth returns (cm, degrees; `right` and `out` across and along the arm's radial line). */
export interface Truth {
	seed: number;
	t_s: number;
	tip: { pan_deg: number; reach_cm: number; height_cm: number; pitch_deg: number; gripper_pct: number };
	box: { pan_deg: number; reach_cm: number; x_cm: number; y_cm: number; z_cm: number; w_cm: number; h_cm: number; bottom_cm: number; yaw_deg: number; to_jaws_deg: number; across_cm: number; tilt_deg: number };
	box_from_tip: { right_cm: number; out_cm: number; up_cm: number };
	held: boolean;
	touching_jaws: boolean;
	lifted_cm: number;
	score: Score;
	target?: { pan_deg: number; reach_cm: number; x_cm: number; y_cm: number; size_cm: number };
	target_from_box?: { right_cm: number; out_cm: number; dist_cm: number };
	image?: Record<"box" | "target", { left: number; top: number; right: number; bottom: number; area: number; touches: string[] } | null>;
}

export interface Score {
	placed: boolean;
	lifted: boolean;
	off_target_m: number;
	tilt_deg: number;
	resting: boolean;
	released: boolean;
}

/** armd's grading routes. Only the bench calls them: never a skill, never a decider under test. */
export function simClient(url: string) {
	const call = async <T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T> => {
		const res = await fetch(url + path, { method, headers: { "Content-Type": "application/json" }, body: method === "POST" ? JSON.stringify(body ?? {}) : undefined, signal: AbortSignal.timeout(30_000) });
		const data = (await res.json()) as T & { error?: string };
		if (!res.ok) throw new Error(`armd ${method} ${path}: ${data.error ?? res.status}`);
		return data;
	};
	return {
		reset: (seed: number) => call<{ seed: number; t_s: number; realtime: boolean }>("POST", "/sim/reset", { seed }),
		truth: (image = false) => call<Truth>("POST", "/sim/truth", { image }),
		score: () => call<Score & { seed: number; t_s: number }>("GET", "/sim/score"),
	};
}
export type SimClient = ReturnType<typeof simClient>;

/** One step's choice, and the amount for a skill that takes one. */
export interface Label {
	skill: string;
	amount?: number;
	why: string;
	/** Other offered skills just as right from this state; a scorer should count them as right too. */
	also?: string[];
}

/** The oracle closes once the tips are within these of where approach aims them for the box as it truly stands. */
export const ORACLE = {
	side_tolerance_cm: 0.75,
	out_tolerance_cm: 1.25,
	/** A belief this far from the box is not worth nudging toward: find the box again. */
	lost_cm: 4,
	/** Carry again when the box is further than this from the square's middle; placed counts within 3 cm. */
	place_tolerance_cm: 2,
};

/**
 * The step to take from the true state, among the offered choices (ready skills, done, stuck), using the skills as they
 * are meant to be used: the jaws where `approach` aims them for the box where it really is, then down, close, lift,
 * carry over the square, lower, open.
 */
export function oracleStep(offered: readonly string[], f: Facts, t: Truth): Label {
	const has = (k: string) => offered.includes(k);
	const first = (...picks: Label[]): Label => picks.find((p) => has(p.skill)) ?? { skill: "stuck", why: `none of ${picks.map((p) => p.skill).join(", ")} is ready` };
	const or = (label: Label, ...alternatives: string[]): Label => {
		const also = alternatives.filter((k) => has(k) && k !== label.skill);
		return also.length ? { ...label, also } : label;
	};
	const onSquare = (t.target_from_box?.dist_cm ?? Infinity) <= 3 && t.box.tilt_deg <= 15 && !t.held;

	if (t.score.placed) return { skill: "done", why: `the box is on the square (${(t.score.off_target_m * 100).toFixed(1)} cm off), upright, let go` };
	if (onSquare && t.score.resting) return first({ skill: f.gripper === "open" ? "retreat" : "open", why: "the box stands on the square; the jaws still touch it" });
	if (t.box.tilt_deg > 30 && !t.held) return { skill: "stuck", why: `the box is knocked over (tilt ${t.box.tilt_deg}°)` };

	if (f.object_held) {
		if (f.at_set_down_height) return first({ skill: "open", why: "set down: let go" });
		if (!t.held) return first({ skill: "lower", why: "the box is not in the jaws after all; set the grip down to let go" });
		const d = t.target_from_box?.dist_cm ?? 0;
		if (d > ORACLE.place_tolerance_cm && f.place_named) return or(first({ skill: "place_at", why: `the box is ${d} cm from the square` }, { skill: "lower", why: "place_at is not ready" }), ...(d <= 3 ? ["lower"] : []));
		return first({ skill: "lower", why: `the box is over the square (${d} cm off)` });
	}
	if (f.gripper !== "open") {
		if (f.gripper === "holding" && !f.grip_failed_check) return first({ skill: "lift", why: t.touching_jaws ? "the jaws closed on the box" : "the jaws closed on something; lift checks it" }, { skill: "open", why: "lift is not ready" });
		// approach opens the jaws itself, and finding the box first costs nothing.
		return or(first({ skill: "open", why: `the gripper is ${f.gripper}; open it` }, { skill: "retreat", why: "open is not ready" }), f.object_located ? "approach" : "find_object");
	}
	if (!f.object_located) return first({ skill: "find_object", why: "the box has not been located" });

	const ideal = graspAt({ pan_deg: t.box.pan_deg, reach_cm: t.box.reach_cm, height_cm: 0 }, { side_cm: t.box.w_cm, height_cm: t.box.h_cm, turn_deg: t.box.to_jaws_deg }, t.tip.height_cm);
	const right = round1(((ideal.pan_deg - t.tip.pan_deg) / DEG) * t.tip.reach_cm);
	const out = round1(ideal.reach_cm - t.tip.reach_cm);
	const off = `${right} cm ${right >= 0 ? "right" : "left"}, ${out} cm ${out >= 0 ? "out" : "in"} of where they should be`;
	const nudgeSide = { skill: right > 0 ? "nudge_right" : "nudge_left", amount: nudge(right), why: `the jaws must go ${off.replace(" of where they should be", "")}` };
	const nudgeOut = { skill: out > 0 ? "nudge_out" : "nudge_in", amount: nudge(out), why: `the jaws are ${off}` };
	const sideOk = Math.abs(right) <= ORACLE.side_tolerance_cm;
	const outOk = Math.abs(out) <= ORACLE.out_tolerance_cm;

	if (f.jaw_tip_height_cm >= GRASP.clear_cm) {
		if (!f.jaws_beside_object) return first({ skill: "approach", why: "the jaws are not above the box yet" }, { skill: "find_object", why: "approach is not ready" });
		if (Math.hypot(right, out) > ORACLE.lost_cm) return first({ skill: "find_object", why: `the jaws are beside where the box was thought to be, ${off}` });
		if (!sideOk) return or(first(nudgeSide), ...(outOk ? [] : [nudgeOut.skill]));
		if (!outOk) return first(nudgeOut);
		const grip = round1(Math.min(8, Math.max(1, t.box.h_cm - GRASP.below_top_cm)));
		return first({ skill: "descend", amount: grip, why: `the jaws are beside the box (${off}); its top is ${t.box.h_cm} cm up` });
	}
	if (sideOk && outOk && f.jaw_tip_height_cm < GRASP.grip_zone_cm) return first({ skill: "close", why: `the box is between the jaws (${off})` });
	if (sideOk && !outOk) return first(nudgeOut, { skill: "raise", why: "nudge is not ready" });
	return first({ skill: "raise", why: `the jaws are low and ${off}` });
}

const round1 = (v: number) => Math.round(v * 10) / 10;
const nudge = (cm: number) => Math.min(5, Math.max(0.5, Math.round(Math.abs(cm) * 2) / 2));

/** The score on `levels` (their "About N cm." labels) whose value, as the director reads it, is `value`. */
function scoreFor(labels: readonly string[], value: number): number {
	const v = labels.map((l) => Number(/-?\d+(\.\d+)?/.exec(l)?.[0] ?? NaN));
	if (value <= v[0]!) return 0;
	for (let i = 0; i + 1 < v.length; i++) if (value <= v[i + 1]!) return i + (value - v[i]!) / (v[i + 1]! - v[i]!);
	return v.length - 1;
}

/** The oracle's step for one of the director's step requests: its offered choices and facts are in the request. */
export function labelFor(req: DecisionRequest, t: Truth): Label | null {
	const q = req.questions.skill;
	if (q?.type !== "choice") return null;
	return oracleStep(Object.keys(q.criteria), req.state.facts as unknown as Facts, t);
}

/** The words of a box or yes/no question name the square or the box. */
const namesSquare = (text: string) => /square|target|blue/i.test(text);

function answer(q: Question, id: string, t: Truth, step: Label | null): Answer {
	if (q.type === "choice") {
		const keys = Object.keys(q.criteria);
		const choice = step && keys.includes(step.skill) ? step.skill : keys[0]!;
		return { type: "choice", choice, probabilities: Object.fromEntries(keys.map((k) => [k, k === choice ? 1 : 0])), confidence: 1 };
	}
	if (q.type === "score") {
		const mine = step?.amount !== undefined && id === `amount_${step.skill}`;
		return { type: "score", score: mine ? scoreFor(q.criteria, step.amount!) : 0, confidence: mine ? 1 : 0.5 };
	}
	if (q.type === "bool") {
		if (/held between the gripper's two jaws/i.test(q.instructions)) return { type: "bool", probability: t.held ? 0.99 : 0.01 };
		if (/directly below the gripper's jaws/i.test(q.instructions)) return { type: "bool", probability: 0.01 };
		return { type: "bool", probability: 0.5 };
	}
	const seen = t.image?.[namesSquare(q.instructions) ? "target" : "box"];
	return seen ? { type: "box", box: { left: seen.left, top: seen.top, right: seen.right, bottom: seen.bottom }, confidence: 0.99 } : { type: "box", box: { left: 0, top: 0, right: 0, bottom: 0 }, confidence: 0 };
}

/** The truth-oracle decider: reads /sim/truth for every request and answers from it. Bench only. */
export function oracleDecider(sim: SimClient): DecisionModel {
	return {
		id: "oracle",
		caps: { maxSide: 640 },
		async decide(req, ctx) {
			const t = await sim.truth(Object.values(req.questions).some((q) => q.type === "box"));
			const step = labelFor(req, t);
			const answers: Answers = Object.fromEntries(Object.entries(req.questions).map(([id, q]) => [id, answer(q, id, t, step)]));
			ctx.exchange?.({ request: { truth: t }, response: { answers, step }, usage: null });
			return answers;
		},
	};
}
