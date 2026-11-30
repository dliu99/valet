#!/usr/bin/env node
/**
 * The one offline evaluator of `valet do`'s step decision, without the arm. A labelled row is one recorded step (its
 * wrist frame, arm, facts, recent steps) with the skills that are right next, from the sim bench's truth. Each row is
 * asked again with today's skills (offered by their `ready` on the recorded facts) and a candidate's words, then read
 * the way the director acts: the director's gatedChoice (per-skill weights for this decider, renormalised, then the
 * gate). Nothing here compiles a request, weighs or gates on its own.
 *
 *   npm run eval -- --from-bench runs/bench/<name> [--json <labelled.jsonl>]   # bench recordings -> labelled rows
 *   npm run eval -- --set <labelled.jsonl> [--frames <dir>] [--prompts <candidate.json>] [--sure P --margin P] [--json <out.json>]
 *   npm run eval -- --rescore <out.json> [--prompts <candidate.json>] [--sure P --margin P] [--json <out2.json>]   # no model calls
 *   npm run eval -- --rescore <out.json> --fit <weights.json>                   # bounded per-skill weights for this decider
 *   npm run eval -- --texts [--prompts <candidate.json>]                        # every prompt target's text, as JSON
 *
 * A candidate is a prompts.json-shaped file, { texts?, weights?: { model, skills } }: its texts override
 * runs/prompts.json's, and its weights apply only when `model` is the decider's id. opt/ drives this as a subprocess.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import type { ArmState, Frame } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type DeciderKind } from "./config.ts";
import { makeDecider, type Answers, type DecisionRequest, type JsonObject } from "./decision.ts";
import { CHOICE_ID, compileGoal, GATE, gatedChoice, readySkills, WEIGHT_RANGE, type Gate, type GoalStep } from "./director.ts";
import { applyPrompts, CHOICE_TARGET, currentTexts, readPrompts, type Prompts } from "./prompts.ts";
import { fileSink, listRuns, openStore, recorded, Recorder, runEntries, TickEntry, type RecordedModel, type TickData } from "./record.ts";
import { SKILLS, type Facts, type Skill } from "./skills.ts";

/** One recorded step decision, labelled. */
export interface Labelled {
	/** `<run>.<tick>` */
	id: string;
	run: number;
	tick: number;
	seed: number;
	/** "heldout" for the benchmark's seeds 0-19, "dev" otherwise. */
	split: string;
	frame: { sha256: string; width: number; height: number };
	state: { goal: string; what: string; held: string | null; arm: ArmState; facts: Facts; recent: GoalStep[] };
	/** The right next step first, then any equally right alternates. */
	accepted: string[];
	/** Why, in one sentence in the arm's frame: the feedback an optimizer reads. */
	reason: string;
	/** What the recorded decider picked then (on-policy context for the optimizer). */
	picked: string | null;
	/** How much the row counts in fits and reports (default 1). */
	weight?: number;
}

export type Weights = NonNullable<Prompts["weights"]>;

/** A prompts.json-shaped candidate: words and weights to try, never written over runs/prompts.json. */
export interface Candidate {
	texts?: Record<string, string>;
	weights?: Weights;
}

export interface Scored {
	id: string;
	seed: number;
	split: string;
	weight: number;
	offered: string[];
	/** The accepted steps that are on offer: the label first, then its alternates. */
	wanted: string[];
	reason: string;
	/** The decider's own probabilities, before weights. */
	probabilities: Record<string, number>;
	/** The decider's own top choice. */
	asked: string;
	/** The top choice after weights, its p and lead over the next. */
	choice: string;
	p: number;
	margin: number;
	/** The director would run it (gatedChoice's `acts`). */
	acted: boolean;
	right: boolean;
	/** +1 acting on a right step, -1 on a wrong one, -0.3 when the gate stops the run. */
	utility: number;
	/** Only one skill was ready, so the director would run it without asking. */
	only?: boolean;
}

export const UTILITY = { right: 1, wrong: -1, unsure: -0.3 } as const;
const ENDS = ["done", "stuck"];
/** Close and descend labels rest on geometry alone until the bench checks grasps with a forked close-and-lift. */
const UNFORKED_GRASP = 0.5;

const round = (v: number) => Math.round(v * 1e4) / 1e4;

/** The request the director would send now for this recorded situation. */
export function requestFor(item: Labelled, skills: readonly Skill[], prompts: Prompts, frame: Frame, view: string): { request: DecisionRequest; offered: Skill[] } {
	const s = item.state;
	const offered = applyPrompts(readySkills(skills, s.facts), prompts);
	const held = s.held ? { what: s.held, grasp: { pan_deg: 0, reach_cm: 0, height_cm: 0 } } : undefined;
	const request = compileGoal({ text: s.goal, what: s.what }, offered, { arm: s.arm, frame, held, facts: s.facts, recent: s.recent, view }, currentTexts(skills, prompts)[CHOICE_TARGET]);
	return { request, offered };
}

/** A scored row read again under these weights (for `decider`) and this gate, through the director's gatedChoice. */
export function rescore(r: Scored, decider: string, gate: Gate, weights: Weights | undefined): Scored {
	if (r.only) return r;
	const skills = SKILLS.filter((k) => r.offered.includes(k.name));
	const answers: Answers = { [CHOICE_ID]: { type: "choice", choice: r.asked, probabilities: r.probabilities, confidence: r.probabilities[r.asked] ?? 0 } };
	const g = gatedChoice(answers, skills, { weights }, decider, gate);
	const right = r.wanted.includes(g.choice);
	return { ...r, choice: g.choice, p: round(g.p), margin: round(g.margin), acted: g.acts, right, utility: g.acts ? (right ? UTILITY.right : UTILITY.wrong) : UTILITY.unsure };
}

export interface Summary {
	n: number;
	acted: number;
	actedWrong: number;
	/** Top choice among the accepted ones. */
	accuracy: number;
	/** Right among the choices the director would act on. */
	actedAccuracy: number;
	/** Mean utility, by row weight. */
	utility: number;
}

const ratio = (a: number, b: number) => (b ? Math.round((a / b) * 1000) / 1000 : 0);

export function summarize(rows: readonly Scored[]): Summary {
	const acted = rows.filter((r) => r.acted);
	const w = rows.reduce((a, r) => a + r.weight, 0);
	return {
		n: rows.length,
		acted: acted.length,
		actedWrong: acted.filter((r) => !r.right).length,
		accuracy: ratio(rows.filter((r) => r.right).length, rows.length),
		actedAccuracy: ratio(acted.filter((r) => r.right).length, acted.length),
		utility: w ? Math.round((rows.reduce((a, r) => a + r.weight * r.utility, 0) / w) * 1000) / 1000 : 0,
	};
}

const utilityOf = (rows: readonly Scored[], decider: string, gate: Gate, skills: Record<string, number>) => {
	let u = 0;
	let n = 0;
	const w = { model: decider, skills };
	for (const r of rows) {
		u += r.weight * rescore(r, decider, gate, w).utility;
		n += r.weight;
	}
	return n ? u / n : 0;
};

const clamp = (w: number) => Math.min(WEIGHT_RANGE[1], Math.max(WEIGHT_RANGE[0], w));

/**
 * Per-skill weights in WEIGHT_RANGE that raise utility under `gate`: coordinate ascent over the weights at which a
 * row's pick flips, preferring weights nearer 1 on ties.
 */
export function fitWeights(rows: readonly Scored[], decider: string, gate: Gate, rounds = 3): Record<string, number> {
	const w: Record<string, number> = {};
	const asked = rows.filter((r) => !r.only);
	const skills = [...new Set(asked.flatMap((r) => Object.keys(r.probabilities)))].sort();
	for (let n = 0; n < rounds; n++)
		for (const k of skills) {
			const cands = new Set<number>([1, ...WEIGHT_RANGE]);
			for (const r of asked) {
				const pk = r.probabilities[k] ?? 0;
				const others = Object.entries(r.probabilities).filter(([j]) => j !== k).map(([j, v]) => v * clamp(w[j] ?? 1));
				if (pk > 0 && others.length) for (const f of [0.98, 1.02]) cands.add(Math.round(clamp((Math.max(...others) / pk) * f) * 100) / 100);
			}
			let best = w[k] ?? 1;
			let bestU = utilityOf(asked, decider, gate, w);
			for (const c of cands) {
				const u = utilityOf(asked, decider, gate, { ...w, [k]: c });
				if (u > bestU + 1e-9 || (Math.abs(u - bestU) <= 1e-9 && Math.abs(Math.log(c)) < Math.abs(Math.log(best)))) [best, bestU] = [c, u];
			}
			if (best === 1) delete w[k];
			else w[k] = best;
		}
	return w;
}

/** Mean out-of-fold utility of no weights and of fitted weights, folds grouped by seed (an episode's steps share a scene). */
export function foldCheck(rows: readonly Scored[], decider: string, gate: Gate, folds = 5): { none: number; fitted: number } {
	const seeds = [...new Set(rows.map((r) => r.seed))].sort((a, b) => a - b);
	let none = 0;
	let fitted = 0;
	let k = 0;
	for (let f = 0; f < Math.min(folds, seeds.length); f++) {
		const out = new Set(seeds.filter((_, i) => i % folds === f));
		const hold = rows.filter((r) => out.has(r.seed));
		const w = fitWeights(rows.filter((r) => !out.has(r.seed)), decider, gate);
		none += utilityOf(hold, decider, gate, {});
		fitted += utilityOf(hold, decider, gate, w);
		k++;
	}
	return { none: k ? none / k : 0, fitted: k ? fitted / k : 0 };
}

/**
 * The bench's recorded steps as labelled rows: every answered step decision (valet.tick, role step) joined to the truth
 * label the bench logged beside it (valet.truth at "decide", same task and tick).
 */
export async function fromBench(runsDir: string): Promise<Labelled[]> {
	const store = await openStore(runsDir);
	try {
		const out: Labelled[] = [];
		for (const { id: run } of listRuns(store).reverse()) {
			const entries = await runEntries(store, run);
			const truths = new Map<string, JsonObject>();
			for (const e of entries) if (e.kind === "valet.truth" && e.data.at === "decide" && e.data.label) truths.set(`${e.data.task}#${e.data.tick}`, e.data);
			for (const e of entries) {
				const t = e.data as TickData;
				if (e.kind !== TickEntry.kind || t.role !== "step" || !t.answers) continue;
				const truth = truths.get(`${t.task}#${t.tick}`);
				const frame = t.frames.find((f) => f.cam === "wrist");
				if (!truth || !frame) continue;
				const label = truth.label as { skill: string; also?: string[]; why?: string; reason?: string; fork?: unknown };
				const state = t.state as JsonObject;
				const reading = t.reading as { action?: string } | null;
				out.push({
					id: `${run}.${t.tick}`,
					run,
					tick: t.tick ?? 0,
					seed: truth.seed as number,
					split: truth.split as string,
					frame: { sha256: frame.sha256, width: frame.width, height: frame.height },
					state: { goal: state.goal as string, what: state.object as string, held: state.held === "nothing" ? null : (state.held as string), arm: t.arm as unknown as ArmState, facts: state.facts as unknown as Facts, recent: t.recent as unknown as GoalStep[] },
					accepted: [label.skill, ...(label.also ?? [])],
					reason: label.why ?? label.reason ?? "",
					picked: reading?.action ?? null,
					...(["close", "descend"].includes(label.skill) && !label.fork ? { weight: UNFORKED_GRASP } : {}),
				});
			}
		}
		return out;
	} finally {
		await store.close();
	}
}

export function readLabelled(file: string): Labelled[] {
	return readFileSync(file, "utf8")
		.split("\n")
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l) as Labelled);
}

/** Runs `fn` over `items`, at most `width` at a time, keeping their order. */
async function pool<T, R>(items: readonly T[], width: number, fn: (item: T) => Promise<R>): Promise<R[]> {
	const out: R[] = new Array(items.length);
	let next = 0;
	await Promise.all(
		Array.from({ length: Math.min(width, items.length) }, async () => {
			while (next < items.length) {
				const i = next++;
				out[i] = await fn(items[i]!);
			}
		}),
	);
	return out;
}

interface Asker {
	model: RecordedModel;
	recorder: Recorder;
	view: string;
}

/** Asks every labelled step once; a step with nothing accepted on offer is skipped, and a failed ask is reported, not scored. */
export async function evaluate(items: readonly Labelled[], prompts: Prompts, ask: Asker, gate: Gate, width = 2): Promise<{ rows: Scored[]; skipped: string[]; failed: { id: string; error: string }[] }> {
	const skipped: string[] = [];
	const failed: { id: string; error: string }[] = [];
	const decider = ask.model.id;
	const rows = await pool(items, width, async (item): Promise<Scored | null> => {
		const frame = ask.recorder.loadFrame(item.frame.sha256, "wrist", item.frame);
		if (!frame) throw new Error(`${item.id}: no frame ${item.frame.sha256} in ${ask.recorder.framesDir}`);
		const { request, offered } = requestFor(item, SKILLS, prompts, frame, ask.view);
		const names = offered.map((k) => k.name);
		const wanted = item.accepted.filter((c) => names.includes(c) || ENDS.includes(c));
		if (!wanted.length) {
			skipped.push(item.id);
			return null;
		}
		const base = { id: item.id, seed: item.seed, split: item.split, weight: item.weight ?? 1, offered: names, wanted, reason: item.reason };
		if (offered.length === 1 && !offered[0]!.amount) {
			const c = names[0]!;
			const right = wanted.includes(c);
			return { ...base, probabilities: { [c]: 1 }, asked: c, choice: c, p: 1, margin: 1, acted: true, right, utility: right ? UTILITY.right : UTILITY.wrong, only: true };
		}
		try {
			const answers = await ask.model.decide(request, { role: "replay", task: `eval:${item.id}`, tick: item.tick });
			const a = answers[CHOICE_ID];
			const probabilities = a?.type === "choice" ? { ...(a.probabilities ?? {}) } : {};
			const asked = a?.type === "choice" ? a.choice : "(none)";
			const row: Scored = { ...base, probabilities, asked, choice: asked, p: 0, margin: 0, acted: false, right: false, utility: UTILITY.unsure };
			return rescore(row, decider, gate, prompts.weights);
		} catch (e) {
			failed.push({ id: item.id, error: (e as Error).message });
			return null;
		}
	});
	return { rows: rows.filter((r): r is Scored => r !== null), skipped, failed };
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export const line = (name: string, s: Summary) =>
	`${name}: n ${s.n}, top-1 ${pct(s.accuracy)}, acted ${s.acted} (${pct(s.actedAccuracy)} right; ${s.actedWrong} wrong), utility ${s.utility.toFixed(3)}`;

/** What `--json` writes and `--rescore` reads. */
export interface Results {
	at: string;
	decider: string;
	gate: Gate;
	weights: Weights | null;
	rows: Scored[];
	skipped: string[];
	failed: { id: string; error: string }[];
}

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			"from-bench": { type: "string" },
			set: { type: "string" },
			rescore: { type: "string" },
			texts: { type: "boolean" },
			prompts: { type: "string" },
			fit: { type: "string" },
			sure: { type: "string" },
			margin: { type: "string" },
			json: { type: "string" },
			only: { type: "string" },
			decider: { type: "string" },
			width: { type: "string" },
			frames: { type: "string" },
			config: { type: "string" },
			runs: { type: "string" },
			quiet: { type: "boolean" },
		},
	});
	const gate: Gate = { sure: Number(values.sure ?? GATE.sure), margin: Number(values.margin ?? GATE.margin) };
	const candidate: Candidate = values.prompts ? JSON.parse(readFileSync(values.prompts, "utf8")) : {};
	const say = (s: string) => values.quiet || console.log(s);
	let out: Results;

	if (values["from-bench"]) {
		const rows = await fromBench(values["from-bench"]);
		const text = rows.map((r) => `${JSON.stringify(r)}\n`).join("");
		if (values.json) writeFileSync(values.json, text);
		else process.stdout.write(text);
		console.error(`${rows.length} labelled steps from ${values["from-bench"]}`);
		return 0;
	}
	if (values.texts) {
		const base = readPrompts(values.runs ?? loadConfig(values.config).runsDir);
		console.log(JSON.stringify(currentTexts(SKILLS, { texts: { ...base.texts, ...candidate.texts }, history: [] }), null, 1));
		return 0;
	}
	if (values.rescore) {
		const was = JSON.parse(readFileSync(values.rescore, "utf8")) as Results;
		const w = candidate.weights?.model === was.decider ? candidate.weights : undefined;
		out = { ...was, at: new Date().toISOString(), gate, weights: w ?? null, rows: was.rows.map((r) => rescore(r, was.decider, gate, w)) };
		if (values.fit) {
			const check = foldCheck(was.rows, was.decider, gate);
			const skills = fitWeights(was.rows, was.decider, gate);
			const kept = check.fitted > check.none;
			writeFileSync(values.fit, `${JSON.stringify({ weights: { model: was.decider, skills: kept ? skills : {} }, fit: { steps: was.rows.length, gate, fitted: skills, outOfFold: check, kept } }, null, 1)}\n`);
			say(`weights ${JSON.stringify(skills)}; out-of-fold utility ${check.none.toFixed(3)} -> ${check.fitted.toFixed(3)}${kept ? "" : " (no better: none kept)"}`);
		}
	} else {
		if (!values.set) throw new Error("--set <labelled.jsonl>, --rescore <results.json>, --from-bench <runs dir> or --texts (see the top of brain/eval.ts)");
		loadEnv();
		const config = loadConfig(values.config);
		const runsDir = values.runs ?? config.runsDir;
		const kind = (values.decider ?? "gemini") as DeciderKind;
		if (!DECIDER_KINDS.includes(kind)) throw new Error(`--decider must be one of ${DECIDER_KINDS.join(", ")}`);
		let items = readLabelled(values.set);
		if (values.only) items = items.filter((i) => values.only!.split(",").includes(i.id));
		const base = readPrompts(runsDir);
		const targets = currentTexts(SKILLS, base);
		for (const t of Object.keys(candidate.texts ?? {})) if (!(t in targets)) throw new Error(`candidate: no prompt target ${t}`);
		const decider = await makeDecider(kind, { config });
		if (candidate.weights && candidate.weights.model !== decider.id) say(`candidate weights are for ${candidate.weights.model}, not ${decider.id}: not applied`);
		const weights = candidate.weights?.model === decider.id ? candidate.weights : undefined;
		const prompts: Prompts = { texts: { ...base.texts, ...candidate.texts }, history: base.history, ...(weights ? { weights } : {}) };
		const recorder = new Recorder(values.frames ?? join(runsDir, "frames"), fileSink(join(runsDir, "eval.jsonl")));
		const t0 = performance.now();
		const done = await evaluate(items, prompts, { model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist }, gate, Number(values.width ?? 2));
		say(`${done.rows.length} asked in ${((performance.now() - t0) / 1000).toFixed(1)} s${done.skipped.length ? `; ${done.skipped.length} with nothing accepted on offer` : ""}${done.failed.length ? `; ${done.failed.length} failed: ${done.failed[0]!.error}` : ""}`);
		out = { at: new Date().toISOString(), decider: decider.id, gate, weights: weights ?? null, rows: done.rows, skipped: done.skipped, failed: done.failed };
	}
	say(line(`gate ${gate.sure}/${gate.margin}${out.weights ? " + weights" : ""}`, summarize(out.rows)));
	if (values.json) writeFileSync(values.json, `${JSON.stringify(out)}\n`);
	return 0;
}

if (import.meta.main)
	main().then(
		(code) => process.exit(code),
		(e) => {
			console.error(`eval: ${(e as Error).message}`);
			process.exit(1);
		},
	);
