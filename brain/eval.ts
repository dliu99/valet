#!/usr/bin/env node
/**
 * Offline eval of a decider's skill choice in `valet do`, without the arm. Each line of runs/eval/steps.jsonl is one
 * recorded step decision (its wrist frame, facts, recent steps) with the skills a careful operator would accept next,
 * judged by looking at the frame. Every decision is asked again with today's skills (offered by their `ready` on the
 * recorded facts) and today's words for this decider (runs/prompts.json, plus any variant being tried), and scored the
 * way the director acts on it, with the decider's thresholds from runs/calibration.json.
 *
 *   npm run eval -- [--decider <kind>] [--chat <provider/model>] [--set <a.jsonl,b.jsonl>] [--variants <file.json>]
 *                   [--only <id,id>] [--clear] [--split train|val|all] [--repeat N] [--no-cache] [--json] [--save <variant>]
 *
 * --set takes one or more labelled sets (default runs/eval/steps.jsonl); runs/eval/auto.jsonl holds the ones `npm run label`
 * labels with hindsight, so `--set runs/eval/steps.jsonl,runs/eval/auto.jsonl` scores both.
 *
 * A variants file maps a name to the texts it changes, by prompt target (`choice`, a skill's name, `<skill>.amount`):
 * { "short_descend": { "descend": "..." } }. The current words always run first, as `current`. `--save` writes the
 * named variant's texts to this decider's own words in runs/prompts.json.
 *
 * Answers are cached under runs/eval/cache/<decider id>/<sha256 of the exact wire request>.json, as a list of samples:
 * pass i of `--repeat N` reads sample i and asks the decider only when there is none yet, so an unchanged variant costs
 * no calls. `--no-cache` asks afresh and leaves the cache alone.
 *
 * Steps are split into train and val by run (steps within a run are correlated): a run is val when the first byte of
 * sha256("<run>") is divisible by 3. Intervals are 90% bootstrap intervals over runs.
 *
 * --json prints one JSON document on stdout (the human summary goes to stderr). This interface is stable; external
 * optimizers build on it:
 *
 *   {
 *     decider: string, split: "train" | "val" | "all", passes: number,
 *     thresholds: { sure, margin, unsure_handback, weights? },
 *     cost: { right: 1, wrong: -3, unsure: -0.25 },
 *     variants: [{
 *       name: string, texts: { <target>: string },   // what this variant changes; {} for current
 *       calls: number, cached: number,               // decider calls made, answers read from the cache
 *       skipped: string[],                           // ids with no accepted choice on offer now
 *       summary: { n, right, acted, actedRight, actedWrong, unsure, accuracy, actedAccuracy, unsureRate,
 *                  value,                            // mean cost per step: +1 acted right, -3 acted wrong, -0.25 unsure
 *                  ci: { accuracy: [lo, hi], actedRight: [lo, hi], value: [lo, hi] },   // actedRight as a share of n
 *                  confusions: [{ phase, wanted, picked, n, acted, ids }] },
 *       rows: [{ id, run, split, pass, phase, ambiguous, offered, wanted, choice, p, margin,
 *                probabilities: { <option>: p },     // as the decider answered, before any weights
 *                amounts: { <skill>: { score, value, unit, levels } },
 *                acted, right, only?, cached, feedback: string }]
 *     }]
 *   }
 */
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import type { ArmState, Frame } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type DeciderKind } from "./config.ts";
import { chatModels } from "./models.ts";
import { makeDecider, type Answers, type DecisionModel, type DecisionRequest } from "./decision.ts";
import { acts, amountId, amountOnly, choiceOnly, CHOICE_ID, compileGoal, readySkills, thresholdsFor, weigh, type GoalStep, type Thresholds } from "./director.ts";
import { applyPrompts, CHOICE_TARGET, currentTexts, readPrompts, savePromptEdits, type Prompts } from "./prompts.ts";
import { fileSink, recorded, Recorder, type RecordedModel } from "./record.ts";
import { GRASP, SKILLS, type Facts, type Skill } from "./skills.ts";
import { levelValue, RECENT } from "./words.ts";

/** One recorded step decision, labelled. */
export interface Labelled {
	/** `<run>.<tick>` */
	id: string;
	run: number;
	tick: number;
	frame: { sha256: string; width: number; height: number };
	state: { goal: string; what: string; held: string | null; arm: ArmState; facts: Facts; recent: GoalStep[] };
	/** What the run offered Jev then, and what Jev picked; for reference only. */
	offered_then: string[];
	jev_then: { choice: string | null; p: number | null };
	/** Skills (or done, stuck) a careful operator would accept as the next step. */
	accepted: string[];
	/** The picture and the facts leave room for doubt (a stale frame, facts that contradict the picture, a close call). */
	ambiguous: boolean;
	reason: string;
}

export type Split = "train" | "val";

export interface Amount {
	score: number;
	value: number;
	unit: string;
	levels: readonly number[];
}

export interface Scored {
	id: string;
	run: number;
	split: Split;
	pass: number;
	phase: string;
	ambiguous: boolean;
	offered: string[];
	/** The accepted choices that are on offer now. */
	wanted: string[];
	choice: string;
	p: number;
	margin: number;
	/** The choice probabilities as the decider answered them, before any weights. */
	probabilities: Record<string, number>;
	amounts: Record<string, Amount>;
	/** The director would run it: p at least `sure` and `margin` ahead of the runner-up. */
	acted: boolean;
	right: boolean;
	/** Only one skill was ready, so the director would run it without asking. */
	only?: boolean;
	cached: boolean;
	feedback: string;
}

/** What a step is worth: acting wrong can knock the object over; an unsure step is wasted, and two hand back. */
export const COST = { right: 1, wrong: -3, unsure: -0.25 } as const;

/** Where the arm is in the pick, from the facts alone: the confusion summary groups by this. */
export function phaseOf(f: Facts): string {
	if (f.object_held) return f.at_set_down_height ? "held, at set-down height" : f.over_set_down_spot ? "held, over the set-down spot" : "held, carrying";
	if (f.gripper === "holding") return f.grip_failed_check ? "gripping, failed its check" : "gripping, not yet lifted";
	if (f.object_set_down) return "set down";
	const shut = f.gripper !== "open" ? ", jaws shut" : "";
	if (!f.object_located) return `nothing located${shut}`;
	return f.jaw_tip_height_cm >= GRASP.clear_cm ? `located, jaws above${shut}` : `located, jaws low${shut}`;
}

/** Train or val, by run: a run is val when the first byte of sha256("<run>") is divisible by 3. */
export const splitOf = (run: number): Split => (createHash("sha256").update(String(run)).digest()[0]! % 3 === 0 ? "val" : "train");

const ENDS = ["done", "stuck"];

/** The skills the decider would be offered now on the recorded facts, worded as `prompts` says. */
export function offeredFor(item: Labelled, skills: readonly Skill[], prompts: Prompts): Skill[] {
	return applyPrompts(readySkills(skills, item.state.facts), prompts);
}

/** The request the director would send now for this recorded situation. */
export function requestFor(item: Labelled, skills: readonly Skill[], prompts: Prompts, frame: Frame, view: string): { request: DecisionRequest; offered: Skill[] } {
	const offered = offeredFor(item, skills, prompts);
	const s = item.state;
	const held = s.held ? { what: s.held, grasp: { pan_deg: 0, reach_cm: 0, height_cm: 0 } } : undefined;
	const request = compileGoal({ text: s.goal, what: s.what }, offered, { arm: s.arm, frame, held, facts: s.facts, recent: s.recent, view }, currentTexts(skills, prompts)[CHOICE_TARGET]);
	return { request, offered };
}

/** How the director reads these probabilities with thresholds `t`: what it picks, and whether it acts and is right. */
export function judge(probabilities: Record<string, number>, wanted: readonly string[], t: Thresholds): Pick<Scored, "choice" | "p" | "margin" | "acted" | "right"> {
	const ranked = Object.entries(weigh(probabilities, t.weights)).sort((x, y) => y[1] - x[1]);
	const [choice, p] = ranked[0] ?? ["(none)", 0];
	const margin = ranked.length > 1 ? p - ranked[1]![1] : 1;
	return { choice, p, margin: Math.round(margin * 1000) / 1000, acted: acts({ p, margin }, t), right: wanted.includes(choice) };
}

/** A row read again with other thresholds. */
export const rejudge = (r: Scored, t: Thresholds): Scored => (r.only ? r : { ...r, ...judge(r.probabilities, r.wanted, t) });

const short = (s: string, n = 140) => (s.length > n ? `${s.slice(0, n)}...` : s);

/** One paragraph on why this row came out as it did, for an optimizer that rewrites the words. */
function feedbackFor(item: Labelled, r: Omit<Scored, "feedback">): string {
	const facts = Object.entries(item.state.facts)
		.map(([k, v]) => `${k}=${v}`)
		.join(", ");
	const recent = item.state.recent.slice(-RECENT).map((s) => `${s.skill}${s.amount !== undefined ? ` ${s.amount}` : ""} (${s.ok ? "ok" : "failed"}: ${short(s.why, 100)})`);
	const verdict = r.only ? "the only skill on offer, run without asking" : `${r.acted ? "acted" : "unsure, ran nothing"}; ${r.right ? "right" : "wrong"}`;
	const lines = [
		`phase: ${r.phase}`,
		`facts: ${facts}`,
		`recent steps: ${recent.length ? recent.join("; ") : "none"}`,
		`offered: ${r.offered.join(", ")}`,
		`wanted: ${r.wanted.join(" | ") || "-"}; picked: ${r.choice} at p ${r.p.toFixed(2)}, ${r.margin.toFixed(2)} ahead of the next (${verdict})`,
		`label: ${item.reason}${item.ambiguous ? " (ambiguous)" : ""}`,
		...Object.entries(r.amounts).map(([k, a]) => `amount ${k}: score ${a.score.toFixed(2)} on levels ${a.levels.join(", ")} ${a.unit} = ${a.value} ${a.unit}`),
	];
	return lines.join("\n");
}

/** Scores the decider's answer against the labels, the way the director reads it. */
export function score(item: Labelled, offered: readonly Skill[], answers: Answers, t: Thresholds, pass: number, cached: boolean, only = false): Scored {
	const a = answers[CHOICE_ID];
	const probabilities = a?.type === "choice" ? (a.probabilities ?? {}) : {};
	const names = [...offered.map((k) => k.name), ...ENDS];
	const wanted = item.accepted.filter((c) => names.includes(c));
	const amounts: Record<string, Amount> = {};
	for (const k of offered) {
		const s = answers[amountId(k.name)];
		if (!k.amount || s?.type !== "score") continue;
		const value = levelValue(k.amount.levels.map((v) => ({ value: v, label: "" })), s.score);
		amounts[k.name] = { score: Math.round(s.score * 100) / 100, value: Math.round(value * 10) / 10, unit: k.amount.unit, levels: k.amount.levels };
	}
	const row = {
		id: item.id,
		run: item.run,
		split: splitOf(item.run),
		pass,
		phase: phaseOf(item.state.facts),
		ambiguous: item.ambiguous,
		offered: offered.map((k) => k.name),
		wanted,
		...judge(probabilities, wanted, only ? { ...t, weights: undefined } : t),
		probabilities,
		amounts,
		...(only ? { acted: true, only: true } : {}),
		cached,
	};
	return { ...row, feedback: feedbackFor(item, row) };
}

export interface Confusion {
	phase: string;
	wanted: string;
	picked: string;
	n: number;
	/** How many of them the director would have acted on. */
	acted: number;
	ids: string[];
}

export type Interval = [number, number];

export interface Summary {
	/** How many times each decision was asked; the counts below add up over all passes. */
	passes: number;
	n: number;
	right: number;
	acted: number;
	actedRight: number;
	actedWrong: number;
	unsure: number;
	/** Top choice among the accepted ones. */
	accuracy: number;
	/** Right among the choices the director would act on. */
	actedAccuracy: number;
	unsureRate: number;
	/** Mean COST per step. */
	value: number;
	/** 90% bootstrap intervals over runs: top-1, acted right as a share of all steps, and value. */
	ci: { accuracy: Interval; actedRight: Interval; value: Interval };
	confusions: Confusion[];
}

const ratio = (a: number, b: number) => (b ? Math.round((a / b) * 1000) / 1000 : 0);

/** The cost of one row. */
export const costOf = (r: Pick<Scored, "acted" | "right">) => (!r.acted ? COST.unsure : r.right ? COST.right : COST.wrong);

/** A seeded generator, so intervals do not move between identical runs. */
function mulberry32(seed: number) {
	return () => {
		seed = (seed + 0x6d2b79f5) | 0;
		let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
		t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

/** The 5th and 95th percentile of `stat` over resamples of whole runs. */
export function bootstrap<R extends { run: number }>(rows: readonly R[], stat: (rows: readonly R[]) => number, resamples = 2000): Interval {
	const byRun = new Map<number, R[]>();
	for (const r of rows) byRun.set(r.run, [...(byRun.get(r.run) ?? []), r]);
	const runs = [...byRun.values()];
	if (!runs.length) return [0, 0];
	const rand = mulberry32(90);
	const out: number[] = [];
	for (let b = 0; b < resamples; b++) {
		const pick: R[] = [];
		for (let i = 0; i < runs.length; i++) pick.push(...runs[Math.floor(rand() * runs.length)]!);
		out.push(stat(pick));
	}
	out.sort((x, y) => x - y);
	const q = (f: number) => Math.round(out[Math.min(out.length - 1, Math.floor(f * out.length))]! * 1000) / 1000;
	return [q(0.05), q(0.95)];
}

const mean = <R>(rows: readonly R[], f: (r: R) => number) => (rows.length ? rows.reduce((a, r) => a + f(r), 0) / rows.length : 0);

export function summarize(rows: readonly Scored[], passes = 1): Summary {
	const acted = rows.filter((r) => r.acted);
	const actedRight = acted.filter((r) => r.right).length;
	const right = rows.filter((r) => r.right).length;
	const byKey = new Map<string, Confusion>();
	for (const r of rows) {
		if (r.right) continue;
		const wanted = r.wanted.join(" | ");
		const key = `${r.phase}\u0000${wanted}\u0000${r.choice}`;
		const c = byKey.get(key) ?? { phase: r.phase, wanted, picked: r.choice, n: 0, acted: 0, ids: [] };
		c.n++;
		if (r.acted) c.acted++;
		c.ids.push(r.id);
		byKey.set(key, c);
	}
	return {
		passes,
		n: rows.length,
		right,
		acted: acted.length,
		actedRight,
		actedWrong: acted.length - actedRight,
		unsure: rows.length - acted.length,
		accuracy: ratio(right, rows.length),
		actedAccuracy: ratio(actedRight, acted.length),
		unsureRate: ratio(rows.length - acted.length, rows.length),
		value: Math.round(mean(rows, costOf) * 1000) / 1000,
		ci: {
			accuracy: bootstrap(rows, (rs) => mean(rs, (r) => Number(r.right))),
			actedRight: bootstrap(rows, (rs) => mean(rs, (r) => Number(r.acted && r.right))),
			value: bootstrap(rows, (rs) => mean(rs, costOf)),
		},
		confusions: [...byKey.values()].sort((x, y) => y.n - x.n || y.acted - x.acted),
	};
}

export function readLabelled(file: string): Labelled[] {
	return readFileSync(file, "utf8")
		.split("\n")
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l) as Labelled);
}

/** Runs `fn` over `items`, at most `width` at a time, keeping their order. */
export async function pool<T, R>(items: readonly T[], width: number, fn: (item: T, i: number) => Promise<R>): Promise<R[]> {
	const out: R[] = new Array(items.length);
	let next = 0;
	await Promise.all(
		Array.from({ length: Math.min(width, items.length) }, async () => {
			while (next < items.length) {
				const i = next++;
				out[i] = await fn(items[i]!, i);
			}
		}),
	);
	return out;
}

/** Answers on disk, a list of samples per decider and exact wire request. */
export class AnswerCache {
	readonly dir: string;
	constructor(dir: string, decider: string) {
		this.dir = join(dir, decider.replace(/[^\w.-]+/g, "_"));
		mkdirSync(this.dir, { recursive: true });
	}

	/** sha256 of the exact wire request, or of the request itself (images by their sha256) for a decider that cannot say. */
	static key(model: DecisionModel, req: DecisionRequest): string {
		const wire = model.wire ? model.wire(req) : { ...req, images: Object.fromEntries(Object.entries(req.images).map(([k, f]) => [k, f && { sha256: f.sha256, width: f.width, height: f.height }])) };
		return createHash("sha256").update(JSON.stringify(wire)).digest("hex");
	}

	private file = (key: string) => join(this.dir, `${key}.json`);

	samples(key: string): Answers[] {
		const f = this.file(key);
		return existsSync(f) ? (JSON.parse(readFileSync(f, "utf8")) as { samples: { answers: Answers }[] }).samples.map((s) => s.answers) : [];
	}

	add(key: string, answers: Answers): void {
		const f = this.file(key);
		const was = existsSync(f) ? (JSON.parse(readFileSync(f, "utf8")) as { samples: unknown[] }) : { samples: [] };
		was.samples.push({ answers, at: Date.now() });
		writeFileSync(f, `${JSON.stringify(was)}\n`);
	}
}

export interface Asker {
	model: RecordedModel;
	/** The decider itself, for its wire request. */
	decider: DecisionModel;
	recorder: Recorder;
	view: string;
	/** Null with --no-cache. */
	cache: AnswerCache | null;
	thresholds: Thresholds;
	calls: number;
	cached: number;
}

/** Asks every labelled decision once (pass `pass`) with these texts; the ones with nothing accepted on offer are left out. */
export async function evaluate(items: readonly Labelled[], skills: readonly Skill[], prompts: Prompts, ask: Asker, label: string, pass = 0, width = 4): Promise<{ rows: Scored[]; skipped: string[] }> {
	const skipped: string[] = [];
	const rows = await pool(items, width, async (item): Promise<Scored | null> => {
		const frame = ask.recorder.loadFrame(item.frame.sha256, "wrist", item.frame);
		if (!frame) throw new Error(`${item.id}: no frame ${item.frame.sha256} in ${ask.recorder.framesDir}`);
		const { request, offered } = requestFor(item, skills, prompts, frame, ask.view);
		const names = offered.map((k) => k.name);
		if (!item.accepted.some((c) => names.includes(c) || ENDS.includes(c))) {
			skipped.push(item.id);
			return null;
		}
		if (offered.length === 1 && !offered[0]!.amount) {
			const choice = offered[0]!.name;
			return score(item, offered, { [CHOICE_ID]: { type: "choice", choice, probabilities: { [choice]: 1 }, confidence: 1 } }, ask.thresholds, pass, true, true);
		}
		let cached = true;
		const once = async (req: DecisionRequest): Promise<Answers> => {
			const key = ask.cache && AnswerCache.key(ask.decider, req);
			const hit = key ? ask.cache!.samples(key)[pass] : undefined;
			if (hit) {
				ask.cached++;
				return hit;
			}
			ask.calls++;
			cached = false;
			const answers = await ask.model.decide(req, { role: "replay", task: `eval:${label}:${item.id}`, tick: item.tick, facts: { arm: item.state.arm, recent: item.state.recent } });
			if (key) ask.cache!.add(key, answers);
			return answers;
		};
		// as the director asks: a decider that pays per question gets the choice alone, then the chosen skill's amount
		if (!ask.decider.caps.askAmountAfterChoice) return score(item, offered, await once(request), ask.thresholds, pass, cached);
		const first = await once(choiceOnly(request));
		const r = score(item, offered, first, ask.thresholds, pass, cached);
		const follow = r.acted ? amountOnly(request, r.choice) : null;
		const answers = follow ? { ...first, ...(await once(follow)) } : first;
		return score(item, offered, answers, ask.thresholds, pass, cached);
	});
	return { rows: rows.filter((r): r is Scored => r !== null), skipped };
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const span = ([lo, hi]: Interval, f: (v: number) => string = pct) => `[${f(lo)}, ${f(hi)}]`;
const num = (v: number) => v.toFixed(2);

/** A count per pass. */
const per = (s: Summary, count: number) => (s.passes === 1 ? String(count) : (count / s.passes).toFixed(1));

export function table(results: readonly { name: string; summary: Summary }[]): string {
	const head = ["variant", "n", "top-1 [90%]", "acted right [90%]", "acted wrong", "unsure", "value [90%]"];
	const lines = results.map(({ name, summary: s }) => [
		name,
		per(s, s.n),
		`${pct(s.accuracy)} ${span(s.ci.accuracy)}`,
		`${per(s, s.actedRight)} = ${pct(ratio(s.actedRight, s.n))} ${span(s.ci.actedRight)}`,
		per(s, s.actedWrong),
		pct(s.unsureRate),
		`${num(s.value)} ${span(s.ci.value, num)}`,
	]);
	const widths = head.map((h, i) => Math.max(h.length, ...lines.map((l) => l[i]!.length)));
	return [head, ...lines].map((l) => l.map((c, i) => c.padEnd(widths[i]!)).join("  ")).join("\n");
}

export function confusionText(s: Summary, top = 10): string {
	return s.confusions
		.slice(0, top)
		.map((c) => `  ${String(c.n).padStart(3)}x (${c.acted} acted)  ${c.phase}: wanted ${c.wanted || "-"}, picked ${c.picked}   e.g. ${c.ids.slice(0, 4).join(", ")}`)
		.join("\n");
}

export interface EvalSetup {
	runsDir: string;
	items: Labelled[];
	decider: DecisionModel;
	ask: Asker;
	base: Prompts;
	stamp: string;
	log: string;
}

/** Reads the labelled steps (filtered by --only, --clear, --split) and makes the decider and its cache. */
export async function setup(values: { config?: string; runs?: string; decider?: string; chat?: string; set?: string; only?: string; clear?: boolean; split?: string; "no-cache"?: boolean }): Promise<EvalSetup> {
	loadEnv();
	const config = loadConfig(values.config);
	const runsDir = values.runs ?? config.runsDir;
	const kind = (values.decider ?? config.decider.kind) as DeciderKind;
	if (values.chat) config.decider.chat = values.chat;
	if (!DECIDER_KINDS.includes(kind)) throw new Error(`--decider must be one of ${DECIDER_KINDS.join(", ")}`);
	const split = values.split ?? "all";
	if (!["train", "val", "all"].includes(split)) throw new Error("--split is train, val or all");
	let items = (values.set ?? join(runsDir, "eval", "steps.jsonl")).split(",").flatMap(readLabelled);
	if (values.only) items = items.filter((i) => values.only!.split(",").includes(i.id));
	if (values.clear) items = items.filter((i) => !i.ambiguous);
	if (split !== "all") items = items.filter((i) => splitOf(i.run) === split);
	const stamp = new Date().toISOString().replace(/[:.]/g, "-");
	const outDir = join(runsDir, "eval");
	mkdirSync(join(outDir, "log"), { recursive: true });
	const log = join(outDir, "log", `${stamp}.jsonl`);
	const recorder = new Recorder(join(runsDir, "frames"), fileSink(log));
	const decider = await makeDecider(kind, { config, chat: chatModels(config) });
	const cache = values["no-cache"] ? null : new AnswerCache(join(outDir, "cache"), decider.id);
	const ask: Asker = { model: recorded(decider, recorder), decider, recorder, view: config.viewpoints.wrist, cache, thresholds: thresholdsFor(runsDir, decider.id), calls: 0, cached: 0 };
	return { runsDir, items, decider, ask, base: readPrompts(runsDir, decider.id), stamp, log };
}

/** Asks every item `passes` times with these words. */
export async function evaluatePasses(s: EvalSetup, prompts: Prompts, name: string, passes: number, width = 4) {
	const rows: Scored[] = [];
	let skipped: string[] = [];
	for (let pass = 0; pass < passes; pass++) {
		const done = await evaluate(s.items, SKILLS, prompts, s.ask, name, pass, width);
		rows.push(...done.rows);
		skipped = done.skipped;
	}
	return { rows, skipped };
}

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			set: { type: "string" },
			variants: { type: "string" },
			only: { type: "string" },
			clear: { type: "boolean" },
			split: { type: "string" },
			save: { type: "string" },
			decider: { type: "string" },
			chat: { type: "string" },
			width: { type: "string" },
			config: { type: "string" },
			runs: { type: "string" },
			repeat: { type: "string" },
			"no-cache": { type: "boolean" },
			json: { type: "boolean" },
		},
	});
	const say = values.json ? (...a: unknown[]) => console.error(...a) : (...a: unknown[]) => console.log(...a);
	const s = await setup(values);
	const { runsDir, base, ask, decider } = s;
	const variants: Record<string, Record<string, string>> = { current: {}, ...(values.variants ? JSON.parse(readFileSync(values.variants, "utf8")) : {}) };
	const targets = currentTexts(SKILLS, base);
	for (const [name, texts] of Object.entries(variants))
		for (const t of Object.keys(texts)) if (!(t in targets)) throw new Error(`variant ${name}: no prompt target ${t} (targets: ${Object.keys(targets).join(", ")})`);
	const width = Number(values.width ?? 4);
	const passes = Math.max(1, Number(values.repeat ?? 1));
	const split = values.split ?? "all";
	say(`${decider.id} on ${s.items.length} labelled steps (split ${split}), sure ${ask.thresholds.sure}, margin ${ask.thresholds.margin}${ask.thresholds.weights ? ", with weights" : ""}`);

	const results: { name: string; texts: Record<string, string>; calls: number; cached: number; summary: Summary; rows: Scored[]; skipped: string[] }[] = [];
	for (const [name, texts] of Object.entries(variants)) {
		const prompts: Prompts = { texts: { ...base.texts, ...texts }, history: base.history };
		const t0 = performance.now();
		const [calls0, cached0] = [ask.calls, ask.cached];
		const { rows, skipped } = await evaluatePasses(s, prompts, name, passes, width);
		const summary = summarize(rows, passes);
		const calls = ask.calls - calls0;
		const cached = ask.cached - cached0;
		results.push({ name, texts, calls, cached, summary, rows, skipped });
		say(`${name}: ${rows.length} scored in ${((performance.now() - t0) / 1000).toFixed(1)} s, ${calls} calls, ${cached} from the cache${skipped.length ? `; ${skipped.length} with nothing accepted on offer now: ${skipped.join(", ")}` : ""}`);
		say(confusionText(summary));
	}
	say(`\n${table(results)}`);
	const clear = results.map((r) => ({ name: r.name, summary: summarize(r.rows.filter((x) => !x.ambiguous), passes) }));
	if (!values.clear && s.items.some((i) => i.ambiguous)) say(`\nwithout the ambiguous ones:\n${table(clear)}`);
	const outDir = join(runsDir, "eval");
	const doc = { decider: decider.id, split, passes, thresholds: ask.thresholds, cost: COST, variants: results };
	writeFileSync(join(outDir, `results-${s.stamp}.json`), `${JSON.stringify({ at: s.stamp, ...doc }, null, 1)}\n`);
	say(`\nscored rows in ${join(outDir, `results-${s.stamp}.json`)}${ask.calls ? `; the decider's exchanges in ${s.log}` : ""}`);
	if (values.json) console.log(JSON.stringify(doc));

	if (values.save) {
		const won = results.find((r) => r.name === values.save);
		if (!won || won.name === "current") throw new Error(`--save names a variant from the file, not ${values.save}`);
		const was = results[0]!.summary;
		const now = won.summary;
		const numbers = `acted right ${per(was, was.actedRight)}->${per(now, now.actedRight)}, acted wrong ${per(was, was.actedWrong)}->${per(now, now.actedWrong)}, top-1 ${pct(was.accuracy)}->${pct(now.accuracy)} on ${per(now, now.n)} labelled steps (split ${split})${passes > 1 ? `, mean of ${passes} passes` : ""}`;
		const refused = savePromptEdits(runsDir, SKILLS, Object.entries(won.texts).map(([target, text]) => ({ target, text, reason: `offline eval: ${numbers}` })), decider.id);
		say(refused.length ? `refused: ${refused.join("; ")}` : `saved ${Object.keys(won.texts).join(", ")} to ${decider.id}'s words in ${join(runsDir, "prompts.json")} (${numbers})`);
	}
	return 0;
}

if (import.meta.main)
	main().then(
		(code) => process.stdout.write("", () => process.exit(code)),
		(e) => {
			console.error(`eval: ${(e as Error).message}`);
			process.exit(1);
		},
	);
