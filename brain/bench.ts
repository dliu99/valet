#!/usr/bin/env node
/**
 * The sim benchmark: `valet do`'s brain (runGoal, the skills, a decider, the recorder) on valet_sim's seeded
 * episodes, through `valet-armd serve --sim`, scored from the sim's truth. Each episode appends one line to
 * experiments/<name>/results/episodes.jsonl (valet_sim.scoreboard's format plus accounting) and records every decision,
 * motion and step as a run in runs/bench/<name> (`valet ui --runs runs/bench/<name>`), with the true state beside each
 * step as `valet.truth` entries that no decider ever sees. Formats: sim/README.md.
 *
 *   node brain/bench.ts --name <exp> [--decider oracle|jev|h2o|chat|...] [--seeds 0-19] [--variant <label>] [--task <suite task>] [--errors]
 *        [--steps N] [--armd <url>] [--runs <dir>] [--prompts <dir>] [--chat <provider/model>] [--config <valet.toml>]
 *        [--sure P] [--margin P] [--again]
 *
 * --sure/--margin set the director's choice gate (how sure a step must be to run; 0 and 0 act on the top choice), on
 * a director that takes one (runGoal's Helpers.gate).
 *
 * Resumable: a seed already scored for (name, variant) is skipped unless --again; one that ran out of model quota
 * ("quota"), lost its model to an outage or crashed ("error"), or was interrupted, is not a result and runs again.
 * Per-minute rate limits are waited out.
 */
import { execSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { builtinModels } from "@earendil-works/pi-ai/providers/all";
import { armClient } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type DeciderKind } from "./config.ts";
import { makeDecider, type DecisionModel, type Usage } from "./decision.ts";
import * as director from "./director.ts";
import { runGoal, type GoalReport } from "./director.ts";
import { labelFor, oracleDecider, simClient, type Label, type SimClient, type Truth } from "./oracle.ts";
import type { ProgramDeps } from "./program.ts";
import { readPrompts } from "./prompts.ts";
import { conversationSink, MotionEntry, openStore, recorded, Recorder, startRun, StepEntry, updateRun, type RecordedModel, type Sink } from "./record.ts";
import { SKILLS } from "./skills.ts";

/** valet_sim's task: the white box onto the blue square (sim/src/valet_sim/task.py). */
export const GOAL = { text: "Pick up the white box and put it down on the blue square.", what: "white box", where: "blue square" };
/** Exits that are not results: the seed runs again on the next bench and the scoreboard leaves it out. */
export const NOT_A_RESULT = new Set(["quota", "interrupted", "error"]);
/** USD per million tokens. Decision 1: blog.google's Decisions API launch (2026-11-11); the rest: pi-ai's google.json. */
const PRICES: Record<string, { input: number; output: number }> = {
	"gemini-decision-1": { input: 0.1, output: 0 },
	"gemini-3.1-flash-lite": { input: 0.25, output: 1.5 },
	"gemini-3.5-flash-lite": { input: 0.3, output: 2.5 },
};
const DAILY_QUOTA = /daily quota|PerDay/i;
const RATE_LIMITED = /\b429\b|RESOURCE_EXHAUSTED|rate.?limit/i;
/** The model's service failing (5xx, network, timeout) says nothing about the policy: the episode is an "error", not a result. */
const OUTAGE = /\b50[0-4]\b|fetch failed|ECONN|ETIMEDOUT|socket hang up|timed? ?out|UNAVAILABLE|INTERNAL/;

interface Tally {
	calls: number;
	errors: number;
	input: number;
	output: number;
	thoughts: number;
	usd: number;
	unpriced: Set<string>;
	byModel: Record<string, number>;
	modelMs: number;
	motionMs: number;
	quota: string | null;
	outage: string | null;
	/** Wall time lost to rate limits: from a model's 429 to the next model request going out. */
	limitedMs: number;
	limitedSince: number;
}

const tally = (): Tally => ({ calls: 0, errors: 0, input: 0, output: 0, thoughts: 0, usd: 0, unpriced: new Set(), byModel: {}, modelMs: 0, motionMs: 0, quota: null, outage: null, limitedMs: 0, limitedSince: 0 });

/**
 * Times rate limits on every model request (any fetch off this machine), whichever decider sends it, so an episode's
 * seconds are what it takes with quota to spare rather than how busy a shared free tier was.
 */
function timeRateLimits(current: () => Tally | null): void {
	const send = globalThis.fetch;
	globalThis.fetch = async (input, init) => {
		const url = new URL(input instanceof Request ? input.url : String(input));
		const t = current();
		if (!t || ["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)) return send(input, init);
		const start = performance.now();
		if (t.limitedSince) {
			t.limitedMs += start - t.limitedSince;
			t.limitedSince = 0;
		}
		const res = await send(input, init);
		if (res.status === 429) t.limitedSince = start;
		return res;
	};
}

/** The episode's seed, and the step decision in flight: the true state when it was asked, and the oracle's answer to it. */
interface Pending {
	seed: number;
	split: Split;
	before: Truth | null;
	label: Label | null;
}

type Split = "heldout" | "dev";
/** valet_sim.task.BENCHMARK_SEEDS (0-19) are held out: score and promote on them, never train. Other seeds are for development. */
export const splitOf = (seed: number): Split => (Number.isInteger(seed) && seed >= 0 && seed < 20 ? "heldout" : "dev");

/**
 * The recorder's sink, with the true state appended after every step and the motions' wall time counted. Each step is
 * also handed to `stepped` with the truth after it, for steps.jsonl.
 */
function truthSink(inner: Sink, sim: SimClient, t: Tally, pending: Pending, stepped: (data: Record<string, unknown>, after: Truth) => void): Sink {
	return {
		async append(kind, data) {
			await inner.append(kind, data);
			if (kind === MotionEntry.kind) t.motionMs += Number(data.ms) || 0;
			if (kind === StepEntry.kind) {
				const after = await sim.truth();
				await inner.append("valet.truth", { seed: pending.seed, task: data.task ?? null, step: data.step ?? null, at: "after", truth: after as never });
				stepped(data as Record<string, unknown>, after);
			}
		},
	};
}

/**
 * The decider as the bench sees it: every call counted and priced, the oracle's label and the true state recorded after
 * each step decision, per-minute rate limits waited out, and a used-up daily quota ending the episode as "quota".
 */
function accounted(inner: RecordedModel, sim: SimClient, sink: Sink, t: Tally, stop: AbortController, defaultModel: string, pending: Pending): RecordedModel {
	return {
		id: inner.id,
		caps: inner.caps,
		async decide(req, c) {
			const before = c.role === "step" ? await sim.truth() : null;
			for (let attempt = 0; ; attempt++) {
				const t0 = performance.now();
				try {
					const answers = await inner.decide(req, {
						...c,
						exchange: (e) => {
							count(t, e.usage, defaultModel);
							c.exchange?.(e);
						},
					});
					t.calls++;
					t.modelMs += performance.now() - t0;
					if (before) {
						pending.before = before;
						pending.label = labelFor(req, before);
						await sink.append("valet.truth", { seed: pending.seed, split: pending.split, task: c.task ?? null, tick: c.tick ?? null, at: "decide", truth: before as never, label: pending.label as never });
					}
					return answers;
				} catch (e) {
					t.errors++;
					t.modelMs += performance.now() - t0;
					const why = (e as Error).message;
					if (DAILY_QUOTA.test(why)) {
						t.quota = why;
						stop.abort(new Error(`model quota: ${why}`));
						throw e;
					}
					if (RATE_LIMITED.test(why) && attempt < 4) {
						console.error(`  rate limited, waiting ${15 * 2 ** attempt} s: ${why.slice(0, 160)}`);
						await new Promise((resolve) => setTimeout(resolve, 15_000 * 2 ** attempt));
						continue;
					}
					if (OUTAGE.test(why)) t.outage = why;
					throw e;
				}
			}
		},
	};
}

function count(t: Tally, usage: Usage | null, defaultModel: string): void {
	if (!usage) return;
	const u = usage as Usage & { thoughts?: number; model?: string };
	const model = (u.model ?? defaultModel).replace(/^models\//, "");
	t.input += u.input;
	t.output += u.output;
	t.thoughts += u.thoughts ?? 0;
	t.byModel[model] = (t.byModel[model] ?? 0) + 1;
	const price = PRICES[model];
	if (price) t.usd += (u.input * price.input + (u.output + (u.thoughts ?? 0)) * price.output) / 1e6;
	else t.unpriced.add(model);
}

/** --sure/--margin as runGoal's Helpers.gate: an error on a director without a gate, rather than its default unsaid. */
function choiceGate(sure: string | undefined, margin: string | undefined): { sure: number; margin: number } | undefined {
	if (sure === undefined && margin === undefined) return undefined;
	const base = (director as unknown as Record<string, unknown>).GATE as { sure: number; margin: number } | undefined;
	if (!base) throw new Error("--sure/--margin need a director with a choice gate (runGoal's Helpers.gate); this checkout's has none");
	const gate = { sure: Number(sure ?? base.sure), margin: Number(margin ?? base.margin) };
	if (![gate.sure, gate.margin].every((v) => v >= 0 && v <= 1)) throw new Error(`--sure and --margin are probabilities from 0 to 1; got ${sure}, ${margin}`);
	return gate;
}

function seedList(spec: string): number[] {
	return spec.split(",").flatMap((part) => {
		const [a, b] = part.split("-").map((s) => Number(s.trim()));
		if (!Number.isInteger(a) || (b !== undefined && !Number.isInteger(b))) throw new Error(`--seeds is like 0-19 or 0,3,7; got ${JSON.stringify(spec)}`);
		return b === undefined ? [a!] : Array.from({ length: b - a! + 1 }, (_, i) => a! + i);
	});
}

function scored(file: string, experiment: string, variant: string, task: string, errors: string): Set<number> {
	if (!existsSync(file)) return new Set();
	const rows = readFileSync(file, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as { experiment: string; config: string; seed: number; exit?: string; task?: string; errors?: string });
	return new Set(
		rows
			.filter((r) => r.experiment === experiment && r.config === variant && (r.task ?? "box") === task && (r.errors ?? "off") === errors && !NOT_A_RESULT.has(r.exit ?? ""))
			.map((r) => r.seed),
	);
}

/** POST /sim/reset for a suite task (valet_sim.tasks): the episode's goal sentence and how long the grader lets it settle. */
async function resetTask(url: string, seed: number, task: string, errors: boolean) {
	const res = await fetch(`${url}/sim/reset`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seed, task, errors }), signal: AbortSignal.timeout(60_000) });
	const data = (await res.json()) as { t_s: number; realtime: boolean; settle_s: number; goal: typeof GOAL; error?: string };
	if (!res.ok) throw new Error(`armd POST /sim/reset: ${data.error ?? res.status}`);
	return data;
}

async function settle(url: string, seconds: number): Promise<void> {
	const res = await fetch(`${url}/sim/settle`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seconds }) });
	if (!res.ok) throw new Error(`armd POST /sim/settle: ${res.status}`);
}

/** The commit of the code that runs (this file's checkout), which need not be the working directory's. */
const git = (args: string) => execSync(`git ${args}`, { encoding: "utf8", cwd: dirname(fileURLToPath(import.meta.url)) }).trim();
const commit = () => {
	try {
		return git("rev-parse --short HEAD") + (git("status --porcelain --untracked-files=no") ? "+dirty" : "");
	} catch {
		return "unknown";
	}
};
const r2 = (v: number) => Math.round(v * 100) / 100;

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			name: { type: "string" },
			decider: { type: "string", default: "oracle" },
			seeds: { type: "string", default: "0-19" },
			variant: { type: "string" },
			steps: { type: "string" },
			armd: { type: "string" },
			runs: { type: "string" },
			prompts: { type: "string" },
			chat: { type: "string" },
			config: { type: "string" },
			again: { type: "boolean" },
			sure: { type: "string" },
			margin: { type: "string" },
			task: { type: "string", default: "box" },
			errors: { type: "boolean", default: false },
		},
	});
	const task = values.task!;
	const errors = values.errors ? "on" : "off";
	if (!values.name) throw new Error("node brain/bench.ts --name <experiment> [--decider oracle] [--seeds 0-19] (see the top of brain/bench.ts)");
	loadEnv();
	// Before any decider exists: a client may keep the fetch it was made with.
	let current: Tally | null = null;
	timeRateLimits(() => current);
	const config = loadConfig(values.config);
	if (values.armd) config.armdUrl = values.armd;
	if (values.chat) config.decider.chat = values.chat;
	const kind = values.decider!;
	if (kind !== "oracle" && !DECIDER_KINDS.includes(kind as DeciderKind)) throw new Error(`--decider is oracle or one of ${DECIDER_KINDS.join(", ")}`);
	const steps = values.steps === undefined ? undefined : Number(values.steps);

	const arm = armClient(config.armdUrl);
	const sim = simClient(config.armdUrl);
	const state = await arm.state();
	if (state.kind !== "sim" || !state.allow_motion) throw new Error(`armd at ${config.armdUrl} is ${state.kind}${state.allow_motion ? "" : " without motion"}: the bench needs \`valet-armd serve --sim --allow-motion\``);
	const decider: DecisionModel = kind === "oracle" ? oracleDecider(sim) : await makeDecider(kind as DeciderKind, { config, models: builtinModels() });
	const defaultModel = kind === "chat" ? config.decider.chat.split("/").slice(1).join("/") : (config.decider.model || decider.id);
	const gate = choiceGate(values.sure, values.margin);
	const variant = values.variant ?? (gate ? `${decider.id}@sure${gate.sure},margin${gate.margin}` : decider.id);
	const results = join("experiments", values.name, "results", "episodes.jsonl");
	const runsDir = values.runs ?? join("runs", "bench", values.name);
	const done = values.again ? new Set<number>() : scored(results, values.name, variant, task, errors);
	const todo = seedList(values.seeds!).filter((s) => !done.has(s));
	console.log(`bench ${values.name}/${variant}: task ${task}, errors ${errors}, decider ${decider.id}, armd ${config.armdUrl}, runs in ${runsDir}, ${todo.length} seeds to run${done.size ? ` (${done.size} already scored)` : ""}`);

	mkdirSync(dirname(results), { recursive: true });
	const stepsFile = join(dirname(results), "steps.jsonl");
	const store = await openStore(runsDir);
	const outer = new AbortController();
	process.on("SIGINT", () => {
		if (outer.signal.aborted) process.exit(130);
		console.log("\nstopping this episode at its next arm call (it will run again next time); Ctrl-C again to quit now");
		outer.abort(new Error("stopped from the terminal"));
	});
	const sha = commit();
	try {
		for (const seed of todo) {
			if (outer.signal.aborted) break;
			const t = (current = tally());
			const stop = new AbortController();
			outer.signal.addEventListener("abort", () => stop.abort(outer.signal.reason), { once: true });
			const reset = await resetTask(config.armdUrl, seed, task, values.errors!);
			const goal = reset.goal ?? GOAL;
			const run = await startRun(store, { kind: "do", goal: `bench ${values.name}/${variant} seed ${seed}: ${goal.text} (${goal.what})`, planner: "none", decider: decider.id, ...(gate ? { gate } : {}) } as Parameters<typeof startRun>[1]);
			const pending: Pending = { seed, split: splitOf(seed), before: null, label: null };
			const stepped = (d: Record<string, unknown>, after: Truth) => {
				const row = { experiment: values.name, config: variant, seed, split: pending.split, run, step: d.step, skill: d.skill, amount: d.amount ?? null, p: d.p ?? null, ok: d.ok, why: d.why, label: pending.label, before: pending.before, after };
				appendFileSync(stepsFile, `${JSON.stringify(row)}\n`);
				pending.before = pending.label = null;
			};
			const sink = truthSink(conversationSink(store, run), sim, t, pending, stepped);
			const recorder = new Recorder(store.framesDir, sink);
			const deps: ProgramDeps = { arm, model: accounted(recorded(decider, recorder), sim, sink, t, stop, defaultModel, pending), recorder, view: config.viewpoints.wrist };
			const t0 = performance.now();
			let report: GoalReport;
			try {
				const helpers = { ...(values.prompts ? { prompts: () => readPrompts(values.prompts!) } : {}), ...(gate ? { gate } : {}) } as Parameters<typeof runGoal>[5];
				report = await runGoal({ text: goal.text, what: goal.what, id: `seed${seed}`, ...(steps ? { steps } : {}) }, deps, stop.signal, SKILLS, { where: goal.where }, helpers);
			} catch (e) {
				t.outage = `the bench caught: ${(e as Error).message}`;
				report = { exit: "failed", reason: t.outage, steps: [] };
			}
			if (t.limitedSince) t.limitedMs += performance.now() - t.limitedSince;
			const wall = (performance.now() - t0) / 1000;
			const waited = t.limitedMs / 1000;
			// a task graded after a pause (a tower must still stand) gets it before its truth; it is not episode time
			if (reset.settle_s) await settle(config.armdUrl, reset.settle_s);
			const end = await sim.truth();
			const s = end.score as typeof end.score & { success?: boolean; progress?: number; reason?: string };
			const exit = t.quota ? "quota" : t.outage && report.exit === "failed" ? "error" : report.exit;
			const simS = end.t_s - reset.t_s - (reset.settle_s ?? 0);
			const row = {
				experiment: values.name,
				config: variant,
				seed,
				split: pending.split,
				task,
				errors,
				success: s.success ?? s.placed,
				progress: s.progress ?? null,
				placed: s.placed ?? s.success,
				lifted: s.lifted,
				/**
				 * What the episode would take on the arm, with model quota to spare. In real time that is the wall clock;
				 * run fast, the physics only advance inside motions, so it is the simulated motion time plus the wall time
				 * outside them (models, looking). Either way without the time spent waiting out rate limits.
				 */
				seconds: r2((reset.realtime ? wall : simS + Math.max(0, wall - t.motionMs / 1000)) - waited),
				slow_calls: 0,
				fast_calls: t.calls,
				usd: Math.round(t.usd * 1e6) / 1e6,
				calls: t.byModel,
				exit,
				reason: t.quota ?? (exit === "error" ? t.outage : report.reason),
				steps: report.steps.length,
				skills: report.steps.map((st) => `${st.skill}${st.amount !== undefined ? ` ${st.amount}` : ""}${st.ok ? "" : " x"}`),
				tokens: { input: t.input, output: t.output, thoughts: t.thoughts },
				unpriced: [...t.unpriced],
				model_errors: t.errors,
				sim_s: r2(simS),
				wall_s: r2(wall),
				model_s: r2(t.modelMs / 1000 - waited),
				rate_wait_s: r2(waited),
				off_target_cm: s.off_target_m === undefined ? null : r2(s.off_target_m * 100),
				tilt_deg: s.tilt_deg ?? null,
				released: s.released ?? null,
				score_reason: s.reason ?? null,
				decider: decider.id,
				/** The choice gate it ran with; null: the director's default. */
				gate: gate ?? null,
				run,
				runs: runsDir,
				commit: sha,
				at: new Date().toISOString(),
			};
			appendFileSync(results, `${JSON.stringify(row)}\n`);
			await updateRun(store, run, (r) => Object.assign(r, { status: exit === "done" ? "done" : exit === "failed" ? "failed" : "stopped", endedAt: Date.now(), summary: `${s.placed ? "placed" : s.lifted ? "lifted" : "not lifted"}; ${exit}: ${row.reason}` }));
			console.log(`seed ${String(seed).padStart(2)}: ${s.placed ? "placed " : s.lifted ? "lifted " : "failed "} ${exit.padEnd(11)} ${String(row.steps).padStart(2)} steps ${row.seconds.toFixed(0).padStart(4)} s  ${t.calls} calls $${row.usd.toFixed(4)}  run #${run}  ${row.skills.join(", ")}`);
		}
	} finally {
		await store.close();
	}
	console.log(`scoreboard: uv run --no-sync python -m valet_sim.scoreboard ${dirname(results)}`);
	return 0;
}

main().then(
	(code) => process.exit(code),
	(e) => {
		console.error(`bench: ${(e as Error).message}`);
		process.exit(1);
	},
);
