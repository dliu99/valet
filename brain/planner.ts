/**
 * A goal over several things (a sandwich: ham on bread, then bread on the ham), planned one action at a time by a chat
 * model that sees the desk. Each round: the arm looks from two fixed poses; SAM 3 outlines what is there and each
 * outline's top is placed by crossing the rays from both views (its centre, how high its top is, its width and turn);
 * the model gets the numbered picture and that table and answers with one action (pick n, place_on n, done, give_up);
 * hands.ts carries it out by geometry. Which outline is the ham, and what to do next, is the model's call; where to
 * put the jaws is code's.
 */
import type { Api, Context, Model } from "@earendil-works/pi-ai";
import type { Models } from "@earendil-works/pi-ai/models";
import type { Frame } from "./arm.ts";
import { apart, pick, placeAt, type Held, type Thing } from "./hands.ts";
import { makeRobot, type Placed, type ProgramDeps, type Robot } from "./program.ts";

export interface Task {
	goal: string;
	/** What SAM 3 is asked to outline, besides "object": the things the goal names. */
	nouns: readonly string[];
	/** At most this many actions (default 8). */
	actions?: number;
	id?: string;
}
export interface TaskStep {
	action: string;
	n: number | null;
	/** What the planner said the thing was: outline numbers change from one picture to the next. */
	what: string;
	ok: boolean;
	why: string;
	ms: number;
}
export interface TaskReport {
	exit: "done" | "gave_up" | "budget" | "failed" | "interrupted";
	reason: string;
	steps: TaskStep[];
}
export interface Planner {
	models: Models;
	model: Model<Api>;
}

/** The two poses the desk is looked at from: the jaw tips 13 cm up, 60° down, panned 8° each way for parallax. */
const VIEWS = [-8, 8].map((pan_deg) => ({ pan_deg, reach_cm: 21, height_cm: 13, pitch_deg: 60, roll_deg: -90 }));
/** An outline in the second view is the same thing as one in the first when their table spots are this close. */
const SAME_CM = 5;
/** A thing's top this low is taken to lie on the desk (its bottom is the desk); higher, on something else. */
const ON_DESK_CM = 2.2;
const SLICE_CM = 1.3;

type Outline = Awaited<ReturnType<Robot["candidates"]>>["candidates"][number];
const r1 = (v: number) => Math.round(v * 10) / 10;
const DEG = 180 / Math.PI;

function atHeight([a, b]: readonly Placed[], h: number) {
	if (!a || !b || a.height_cm === b.height_cm) return null;
	const k = (h - a.height_cm) / (b.height_cm - a.height_cm);
	return { pan_deg: a.pan_deg + (b.pan_deg - a.pan_deg) * k, reach_cm: a.reach_cm + (b.reach_cm - a.reach_cm) * k };
}

/** A point's offset from `c` across the table: out along the arm's line to c, and to its left, in cm. */
const local = (c: { pan_deg: number; reach_cm: number }, p: { pan_deg: number; reach_cm: number }) => {
	const d = (p.pan_deg - c.pan_deg) / DEG;
	return { out: p.reach_cm * Math.cos(d) - c.reach_cm, left: -p.reach_cm * Math.sin(d) };
};

/**
 * Width and turn from the outline's extreme points on its top's plane: for a square turned away from the camera's
 * axes they are its corners, so neighbouring ones give a side's length and direction.
 */
function footprint(o: Outline, at: { pan_deg: number; reach_cm: number }, top_cm: number) {
	const pts = [atHeight(o.planes.left, top_cm), atHeight(o.planes.top, top_cm), atHeight(o.planes.right, top_cm)].filter((p): p is NonNullable<typeof p> => p !== null);
	if (pts.length < 3) return { across_cm: 6, yaw_deg: 0 };
	const [l, t, r] = pts.map((p) => local(at, p));
	const sides = [
		[t!.out - l!.out, t!.left - l!.left],
		[r!.out - t!.out, r!.left - t!.left],
	];
	const lens = sides.map(([a, b]) => Math.hypot(a!, b!));
	const longest = lens[0]! >= lens[1]! ? sides[0]! : sides[1]!;
	const yaw = (Math.atan2(longest[1]!, longest[0]!) * DEG + 405) % 90 - 45;
	return { across_cm: r1(Math.min(9, Math.max(3, (lens[0]! + lens[1]!) / 2))), yaw_deg: r1(yaw) };
}

/** What is on the desk: the first view's outlined frame, and a Thing per outline in it. */
async function look(r: Robot, nouns: readonly string[]): Promise<{ frame: Frame; things: Thing[] }> {
	const seen: { outlined: Frame | undefined; candidates: Outline[] }[] = [];
	for (const view of VIEWS) {
		await r.moveTo(view);
		const c = await r.candidates(nouns, { height_cm: 1 });
		seen.push({ outlined: c.outlined, candidates: c.candidates });
	}
	const [a, b] = seen as [(typeof seen)[0], (typeof seen)[0]];
	const things: Thing[] = [];
	for (const o of a.candidates) {
		if (!o.centre) continue;
		const twin = b.candidates.filter((x) => x.centre).sort((x, y) => apart(x.centre!, o.centre!) - apart(y.centre!, o.centre!))[0];
		let at = { pan_deg: o.centre.pan_deg, reach_cm: o.centre.reach_cm };
		let top_cm = 1;
		if (twin?.centre && apart(twin.centre, o.centre) <= SAME_CM && o.rays.centre && twin.rays.centre) {
			const t = await r.triangulate({ ray: o.rays.centre }, { ray: twin.rays.centre });
			if (t.ok && t.height_cm > -0.5 && t.height_cm < 15) {
				at = { pan_deg: r1(t.pan_deg), reach_cm: r1(t.reach_cm) };
				top_cm = r1(Math.max(0.5, t.height_cm));
			}
		}
		things.push({ n: o.n, at, top_cm, ...footprint(o, at, top_cm) });
	}
	return { frame: a.outlined!, things };
}

const SYSTEM = `You plan a robot arm's next action toward a goal on a desk, one action at a time. The arm has a spoon \
taped to each of its two gripper jaws; code moves it, picks a thing up by its sides and sets it down centred on \
another. You see a picture of the desk from the arm's wrist camera with every thing SAM found outlined and numbered, \
and a table of what each numbered thing measured. Decide from the picture which outline is which thing.

Actions:
- pick n: pick up the thing in outline n (only with empty jaws).
- place_on n: set the held thing down centred on top of the thing in outline n (only while holding something).
- done: the goal is reached, judging from the picture.
- give_up: the goal cannot be reached from here.

Outline numbers belong to the current picture only: they change from one picture to the next (a thing in the jaws is not outlined). The history names things by what they are, not by number.

Reply with one JSON object: {"reason": "<one short sentence>", "action": "pick|place_on|done|give_up", "n": <outline number in this picture, or 0>, "what": "<what the thing in outline n is, e.g. the slice of ham>"}.`;

const SCHEMA = {
	type: "object",
	properties: { reason: { type: "string" }, action: { type: "string", enum: ["pick", "place_on", "done", "give_up"] }, n: { type: "integer" }, what: { type: "string" } },
	required: ["reason", "action", "n", "what"],
	additionalProperties: false,
};

async function decide(p: Planner, task: Task, frame: Frame, things: Thing[], held: Held | null, history: TaskStep[]) {
	const table = things.map((t) => ({ n: t.n, top_cm: t.top_cm, width_cm: t.across_cm, where: { pan_deg: t.at.pan_deg, reach_cm: t.at.reach_cm } }));
	const text = JSON.stringify({
		goal: task.goal,
		holding: held ? `${history.findLast((h) => h.action === "pick" && h.ok)?.what ?? "something"}, outline ${held.thing.n} in this picture (taken before it was picked up; it is in the jaws now)` : "nothing",
		outline_numbers_now: things.map((t) => t.n),
		outlines: table,
		done_so_far: history.map((h) => `${h.action} ${h.what}: ${h.ok ? "ok" : "failed"}: ${h.why}`),
	});
	const content: Extract<Context["messages"][number], { role: "user" }>["content"] = [
		{ type: "text", text },
		{ type: "image", data: frame.data_b64, mimeType: frame.mime },
	];
	// A thinking model may think (local servers that read chat_template_kwargs); if its thinking runs out the reply
	// (Ornith once gave no answer at all), it is asked again with thinking off.
	let said = "";
	for (const think of [true, false]) {
		const reply = await p.models.completeSimple(p.model, { systemPrompt: SYSTEM, messages: [{ role: "user", content, timestamp: Date.now() }] }, {
			samplingParams: { max_tokens: 6000, chat_template_kwargs: { enable_thinking: think }, response_format: { type: "json_schema", json_schema: { name: "action", strict: true, schema: SCHEMA } } },
		});
		if (reply.stopReason === "error" || reply.stopReason === "aborted") throw new Error(`planner: ${reply.errorMessage ?? reply.stopReason}`);
		said = reply.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
		try {
			const a = JSON.parse(said.slice(said.indexOf("{"), said.lastIndexOf("}") + 1)) as { reason: string; action: string; n: number; what: string };
			return { ...a, prompt: text, said };
		} catch {}
	}
	throw new Error(`planner: no action in its reply: ${JSON.stringify(said.slice(0, 200))}`);
}

export async function runTask(task: Task, deps: ProgramDeps, signal: AbortSignal, planner: Planner): Promise<TaskReport> {
	const id = task.id ?? "task";
	const log: string[] = [];
	const r = makeRobot(id, deps, signal, log);
	const steps: TaskStep[] = [];
	let held: Held | null = null;
	let last: { frame: Frame; things: Thing[] } | undefined;
	const record = async (n: number, s: TaskStep, result: Record<string, unknown>) => {
		steps.push(s);
		await deps.recorder.step({ task: id, step: n, goal: task.goal, what: task.nouns.join(", "), skill: s.action, amount: s.n, unit: null, p: null, ok: s.ok, why: s.why, result: deps.recorder.redact(result as never), log: log.splice(0), held: null, ms: s.ms });
	};
	try {
		await deps.arm.hold();
		await r.grip("open", 30);
		for (let n = 1; n <= (task.actions ?? 8); n++) {
			if (signal.aborted) return { exit: "interrupted", reason: "stopped from outside", steps };
			const t0 = performance.now();
			// Holding something, the picture taken before the pick stands (moving to look would tilt the held thing,
			// and the desk has not changed); the held thing's outline is left out of the table.
			const scene = held && last ? { frame: last.frame, things: last.things.filter((x) => x.n !== held!.thing.n) } : await look(r, task.nouns);
			if (!held) last = scene;
			const a = await decide(planner, task, scene.frame, scene.things, held, steps);
			const thing = scene.things.find((t) => t.n === a.n);
			let out: { ok: boolean; why: string; held?: Held };
			if (a.action === "done") out = { ok: true, why: a.reason };
			else if (a.action === "give_up") out = { ok: false, why: a.reason };
			else if (!thing) out = { ok: false, why: `there is no outline ${a.n} in that picture (it had ${scene.things.map((t) => t.n).join(", ") || "none"})` };
			else if (a.action === "pick") out = held ? { ok: false, why: "the jaws already hold something" } : await pick(r, thing, thing.top_cm > ON_DESK_CM ? thing.top_cm - SLICE_CM : 0);
			else out = held ? await placeAt(r, held, thing.at, thing.top_cm) : { ok: false, why: "nothing is held" };
			if (a.action === "pick" && out.held) held = out.held;
			if (a.action === "place_on" && out.ok) held = null;
			const step: TaskStep = { action: a.action, n: a.n || null, what: a.what, ok: out.ok, why: out.why, ms: Math.round(performance.now() - t0) };
			await record(n, step, { things: scene.things as never, planner_prompt: a.prompt, planner_said: a.said });
			if (a.action === "done") return { exit: "done", reason: a.reason, steps };
			if (a.action === "give_up") return { exit: "gave_up", reason: a.reason, steps };
		}
		return { exit: "budget", reason: `${task.actions ?? 8} actions taken`, steps };
	} catch (e) {
		return { exit: signal.aborted ? "interrupted" : "failed", reason: (e as Error).message, steps };
	}
}
