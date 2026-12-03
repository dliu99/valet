#!/usr/bin/env node
/**
 * The sim benchmark of `valet do`, shaped like RoboDojo's protocol: fixed categories and seeds, a success rate and a
 * progress score per category, and the repo's scalability bar of at most SLOW_CALLS_PER_EPISODE slow model calls.
 * Each episode resets armd's MuJoCo scene (`valet-armd serve --sim`), runs runGoal in this process, polls the sim's
 * ground truth to score it, and appends one JSON line. Episodes run one at a time against one sim.
 */
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import { chatModels } from "./models.ts";
import { createRegistry } from "@earendil-works/pi-durable";
import { armClient, type ArmClient } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type DeciderKind } from "./config.ts";
import type { DecisionModel } from "./decision.ts";
import { makeDecider } from "./decision.ts";
import { runGoal, thresholdsFor } from "./director.ts";
import { runTask, type Planner } from "./planner.ts";
import { overseerExtension, startOverseer, type Overseer } from "./overseer.ts";
import { readPrompts } from "./prompts.ts";
import { conversationSink, openStore, recorded, Recorder, startRun, updateRun, type Store } from "./record.ts";
import { SKILLS, type Scratch } from "./skills.ts";

const HELP = `npm run bench -- [options]: valet do on armd's MuJoCo scenes, scored from the sim's ground truth.

  --decider <kind>     ${DECIDER_KINDS.join(" | ")} (default from [decider], jev)
  --chat <p/m>         with --decider chat: the chat model, e.g. anthropic/claude-haiku-5-5
  --category <list>    ${CATEGORIES_HELP()} (default all)
  --seeds <list>       episode seeds (default 0,1,2)
  --steps <n>          decisions per episode (default 24)
  --minutes <n>        wall-clock limit per episode (default 12)
  --place-at           the goal names the blue square instead of the oracle side and distance (find_target)
  --no-claude          no overseer: Jev alone (the scalable configuration)
  --overseer <p/m>     the overseer model (default from [overseer])
  --runner <name>      director (valet do: Jev picks each small step) | planner (a chat model picks pick/place
                       actions from a numbered overview; code does the geometry); sandwich only (default director)
  --planner <p/m>      with --runner planner: its chat model (default from [overseer])
  --armd <url>         a sim armd (default from [armd])
  --config <file>      valet.toml (default: ./valet.toml if present)
  --out <file>         episode lines (default runs/bench/episodes.jsonl)
  --label <text>       names this configuration in the table (default: decider, +claude, +place_at when on)
  --report <file>      print the table for an episodes file and exit

Start the sim first: uv run --no-sync valet-armd serve --sim --allow-motion [--config valet.toml]
`;
function CATEGORIES_HELP() {
	return "generalization,precision,language,sandwich";
}

/**
 * The sandwich (category sandwich, armd started with --spoon-m 0.035): two placements in order, each a goal runGoal takes.
 * The second names the bread by what a person would see, so the decider tells the two slices apart.
 */
export const SANDWICH_GOAL = "Make a sandwich: put the slice of ham on a slice of bread, then the other slice of bread on top of the ham.";
const SANDWICH_STEPS = [
	{ text: "Put the slice of ham on top of a slice of bread.", what: "slice of ham", to: "slice of bread" },
	{ text: "Put the slice of bread that has nothing on it on top of the slice of ham.", what: "slice of bread that has nothing on it", to: "slice of ham" },
];

export const SLOW_CALLS_PER_EPISODE = 5;
/** find_object's answer counts as locating the named object when it is this close to its true axis. */
const LOCATED_CM = 3;
const POLL_MS = 500;
const SETTLE_AFTER_MS = 1500;

interface SimObject {
	name: string;
	x: number;
	y: number;
	z: number;
	pan_deg: number;
	reach_m: number;
	held: boolean;
	grasped: boolean;
	lifted_m: number;
}
interface Truth {
	category: string;
	seed: number;
	what: string;
	objects: SimObject[];
	target: { pan_deg: number; reach_m: number; size_m: number; placed_within_m: number };
	oracle: { side: "left" | "right"; cm: number };
	score: { placed: boolean; lifted: boolean; grasped: boolean; off_target_m?: number; tilt_deg?: number; resting?: boolean; released: boolean; layers?: number };
}

export interface EpisodeLine {
	label: string;
	category: string;
	seed: number;
	placed: boolean;
	lifted: boolean;
	grasped: boolean;
	located: boolean;
	progress: number;
	seconds: number;
	slow_calls: number;
	fast_calls: number;
	decider: string;
	/** The goal named the side and distance computed from ground truth (see src/valet/armd/simtask.py); false when it named the square. */
	oracle_instruction: boolean;
	/** With a goal that names the square: find_target's answer came within LOCATED_CM of its true centre. */
	target_located?: boolean;
	goal: string;
	exit: string;
	reason: string;
	steps: number;
	/** Each step: skill, amount, Jev's p, and whether it worked. */
	trace: string[];
	/** The jaws closed on an object other than the named one. */
	wrong_object: boolean;
	off_target_cm: number;
	/** Sandwich: how many layers sit on the one below (0-2). */
	layers?: number;
	run: number;
	t: number;
}

async function sim<T>(url: string, method: "GET" | "POST", path: string, body?: unknown): Promise<T> {
	const res = await fetch(url + path, { method, headers: { "Content-Type": "application/json" }, body: method === "POST" ? JSON.stringify(body ?? {}) : undefined, signal: AbortSignal.timeout(20_000) });
	const data = (await res.json()) as T & { error?: string };
	if (!res.ok) throw new Error(`armd ${path}: ${data.error ?? res.status}`);
	return data;
}

const DEG = 180 / Math.PI;
const apartCm = (a: { pan_deg: number; reach_cm: number }, b: { pan_deg: number; reach_cm: number }) =>
	Math.hypot(a.reach_cm - b.reach_cm, ((a.pan_deg - b.pan_deg) / DEG) * ((a.reach_cm + b.reach_cm) / 2));

/** Counts the calls each kind of model makes: the decider's and SAM's are fast, the overseer's slow. */
function counting(arm: ArmClient, decider: DecisionModel, overseer: Overseer | undefined) {
	const n = { fast: 0, slow: 0 };
	return {
		n,
		arm: { ...arm, segment: (...a: Parameters<ArmClient["segment"]>) => arm.segment(...a).then((s) => (n.fast++, s)) } as ArmClient,
		decider: { ...decider, decide: (...a: Parameters<DecisionModel["decide"]>) => (n.fast++, decider.decide(...a)) } as DecisionModel,
		overseer: overseer && ({ look: (l) => (n.slow++, overseer.look(l)), plan: (p) => (n.slow++, overseer.plan(p)) } satisfies Overseer),
	};
}

/** The scene's target, as a goal that names it (see simscene.py: a blue square on the table). */
const TARGET_NAME = "blue square";

async function episode(o: { planner: Planner | null; url: string; store: Store; category: string; seed: number; label: string; placeAt: boolean; steps: number; minutes: number; decider: DecisionModel; claude: { provider: string; modelId: string } | null; view: string; wordsDir: string; stop: AbortSignal }): Promise<EpisodeLine> {
	const start = await sim<Truth>(o.url, "POST", "/sim/reset", { category: o.category, seed: o.seed });
	const what = start.what;
	const goal = o.category === "sandwich" ? SANDWICH_GOAL : o.placeAt ? `Pick up the ${what} and set it down on the ${TARGET_NAME}.` : `Pick up the ${what} and set it down ${start.oracle.cm} cm to the arm's ${start.oracle.side} of where it was picked up.`;
	const id = await startRun(o.store, { kind: "do", goal: `[bench ${o.category} ${o.seed}] ${goal} (${what}${o.placeAt ? ` onto ${TARGET_NAME}` : ""})`, planner: o.claude ? `${o.claude.provider}/${o.claude.modelId}` : "none", decider: o.decider.id });
	const recorder = new Recorder(o.store.framesDir, conversationSink(o.store, id));
	const overseer = o.claude ? await startOverseer(o.store, id, o.claude, recorder) : undefined;
	const c = counting(armClient(o.url), o.decider, overseer);
	const scratch: Scratch = {};
	const seen = { located: false, wrong: false, target: false };
	const watch = async () => {
		const t = await sim<Truth>(o.url, "GET", "/sim/truth");
		const [named, ...others] = t.objects;
		if (scratch.target && named && apartCm(scratch.target, { pan_deg: named.pan_deg, reach_cm: named.reach_m * 100 }) <= LOCATED_CM) seen.located = true;
		if (scratch.onto && apartCm(scratch.onto, { pan_deg: t.target.pan_deg, reach_cm: t.target.reach_m * 100 }) <= LOCATED_CM) seen.target = true;
		if (others.some((x) => x.grasped)) seen.wrong = true;
		return t;
	};
	const limit = AbortSignal.any([o.stop, AbortSignal.timeout(o.minutes * 60_000)]);
	const poll = setInterval(() => void watch().catch(() => undefined), POLL_MS);
	const t0 = performance.now();
	let report;
	const deps = { arm: c.arm, model: recorded(c.decider, recorder), recorder, view: o.view };
	const helpers = { prompts: () => readPrompts(o.wordsDir, o.decider.id), thresholds: thresholdsFor(o.wordsDir, o.decider.id), ...(c.overseer ? { overseer: c.overseer } : {}) };
	try {
		if (o.category === "sandwich" && o.planner) {
			const t = await runTask({ goal: SANDWICH_GOAL, nouns: ["slice of bread", "slice of ham"], actions: 10, id: `bench.sandwich.${o.seed}` }, deps, limit, o.planner);
			report = { exit: t.exit, reason: t.reason, steps: t.steps.map((s) => ({ skill: s.n ? `${s.action} ${s.n}` : s.action, amount: undefined, p: 1, ok: s.ok, why: s.why, ms: s.ms })) };
		} else if (o.category === "sandwich") {
			const steps = [];
			for (const [k, g] of SANDWICH_STEPS.entries()) {
				report = await runGoal({ ...g, steps: o.steps, id: `bench.sandwich.${o.seed}.${k + 1}` }, deps, limit, SKILLS, {}, helpers);
				steps.push(...report.steps);
				if (limit.aborted) break;
			}
			report = { ...report!, steps };
		} else report = await runGoal({ text: goal, what, ...(o.placeAt ? { to: TARGET_NAME } : {}), steps: o.steps, id: `bench.${o.category}.${o.seed}` }, deps, limit, SKILLS, scratch, helpers);
	} finally {
		clearInterval(poll);
	}
	const seconds = Math.round((performance.now() - t0) / 100) / 10;
	await new Promise((r) => setTimeout(r, SETTLE_AFTER_MS));
	const end = await watch();
	const s = end.score;
	const stage = o.category === "sandwich" ? (s.placed ? 4 : 2 * (s.layers ?? 0)) : s.placed ? 4 : s.lifted ? 3 : s.grasped ? 2 : seen.located ? 1 : 0;
	await updateRun(o.store, id, (r) => Object.assign(r, { status: report.exit === "done" ? "done" : report.exit === "failed" ? "failed" : "stopped", endedAt: Date.now(), summary: `${report.exit}: ${report.reason}; bench: placed ${s.placed}, lifted ${s.lifted}, progress ${stage / 4}` }));
	return {
		label: o.label,
		category: o.category,
		seed: o.seed,
		placed: s.placed,
		lifted: s.lifted,
		grasped: s.grasped,
		located: seen.located || stage >= 2,
		progress: stage / 4,
		seconds,
		slow_calls: c.n.slow,
		fast_calls: c.n.fast,
		decider: o.decider.id,
		oracle_instruction: !o.placeAt,
		...(o.placeAt ? { target_located: seen.target } : {}),
		goal,
		exit: report.exit,
		reason: report.reason,
		steps: report.steps.length,
		trace: report.steps.map((x) => `${x.skill}${x.amount === undefined ? "" : ` ${x.amount}`} p${x.p.toFixed(2)} ${x.ok ? "ok" : "no"}`),
		wrong_object: seen.wrong,
		off_target_cm: Math.round((s.off_target_m ?? 0) * 1000) / 10,
		...(s.layers !== undefined ? { layers: s.layers } : {}),
		run: Number(id),
		t: Date.now(),
	};
}

const median = (v: number[]) => {
	const s = [...v].sort((a, b) => a - b);
	return s.length ? (s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2) : 0;
};

/** One row per (label, category): later lines for the same label, category and seed replace earlier ones. */
export function table(lines: readonly EpisodeLine[]): string {
	const latest = new Map<string, EpisodeLine>();
	for (const l of lines) latest.set(`${l.label}|${l.category}|${l.seed}`, l);
	const groups = new Map<string, EpisodeLine[]>();
	for (const l of latest.values()) {
		const k = `${l.label}|${l.category}`;
		groups.set(k, [...(groups.get(k) ?? []), l]);
	}
	const head = ["config", "category", "n", "success", "lifted", "grasped", "located", "target", "progress", "median_s", "slow/ep", "fast/ep", "scalable"];
	const rows = [...groups.entries()].map(([k, ls]) => {
		const [label, category] = k.split("|");
		const n = ls.length;
		const frac = (f: (l: EpisodeLine) => boolean) => `${ls.filter(f).length}/${n}`;
		const slow = median(ls.map((l) => l.slow_calls));
		return [label!, category!, String(n), frac((l) => l.placed), frac((l) => l.lifted), frac((l) => l.grasped), frac((l) => l.located), ls.some((l) => !l.oracle_instruction) ? frac((l) => Boolean(l.target_located)) : "-", (ls.reduce((a, l) => a + l.progress, 0) / n).toFixed(2), String(Math.round(median(ls.map((l) => l.seconds)))), String(slow), String(median(ls.map((l) => l.fast_calls))), slow <= SLOW_CALLS_PER_EPISODE ? "yes" : "no"];
	});
	const widths = head.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i]!.length)));
	return [head, ...rows].map((r) => r.map((v, i) => v.padEnd(widths[i]!)).join("  ")).join("\n");
}

const readLines = (file: string): EpisodeLine[] =>
	readFileSync(file, "utf8")
		.split("\n")
		.filter((l) => l.trim())
		.map((l) => JSON.parse(l) as EpisodeLine);

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			decider: { type: "string" },
			chat: { type: "string" },
			category: { type: "string" },
			seeds: { type: "string" },
			steps: { type: "string" },
			minutes: { type: "string" },
			"no-claude": { type: "boolean" },
			"place-at": { type: "boolean" },
			runner: { type: "string" },
			planner: { type: "string" },
			overseer: { type: "string" },
			armd: { type: "string" },
			config: { type: "string" },
			out: { type: "string" },
			label: { type: "string" },
			report: { type: "string" },
			help: { type: "boolean", short: "h" },
		},
	});
	if (values.help) {
		process.stdout.write(HELP);
		return 0;
	}
	if (values.report) {
		console.log(table(readLines(values.report)));
		return 0;
	}
	loadEnv();
	const config = loadConfig(values.config);
	if (values.decider) {
		if (!DECIDER_KINDS.includes(values.decider as DeciderKind)) throw new Error(`--decider must be one of ${DECIDER_KINDS.join(", ")}`);
		config.decider.kind = values.decider as DeciderKind;
	}
	if (values.chat) config.decider.chat = values.chat;
	const url = values.armd ?? config.armdUrl;
	const categories = (values.category ?? CATEGORIES_HELP()).split(",").map((c) => c.trim());
	const seeds = (values.seeds ?? "0,1,2").split(",").map(Number);
	if (seeds.some((s) => !Number.isInteger(s))) throw new Error("--seeds is a comma-separated list of integers");
	const steps = Number(values.steps ?? 24);
	const minutes = Number(values.minutes ?? 12);
	const out = values.out ?? join("runs", "bench", "episodes.jsonl");
	const runsDir = join("runs", "bench");
	const spec = values["no-claude"] ? null : (values.overseer ?? config.overseer);
	const claude = spec ? { provider: spec.slice(0, spec.indexOf("/")), modelId: spec.slice(spec.indexOf("/") + 1) } : null;

	const state = (await armClient(url).state()) as { kind: string; allow_motion: boolean };
	if (state.kind !== "sim") throw new Error(`armd at ${url} is ${state.kind}, not the sim: the bench never runs on the arm`);
	if (!state.allow_motion) throw new Error("the sim armd has allow_motion off: start it with --allow-motion");

	const chat = chatModels(config);
	if (spec) chat.resolve(spec);
	const models = chat.models;
	const decider = await makeDecider(config.decider.kind, { config, chat });
	const placeAt = Boolean(values["place-at"]);
	const plannerSpec = values.runner === "planner" ? (values.planner ?? config.overseer) : null;
	const planner: Planner | null = plannerSpec ? { models: chat.models, model: chat.resolve(plannerSpec) } : null;
	const label = values.label ?? `${decider.id}${claude ? "+claude" : ""}${placeAt ? "+place_at" : ""}`;
	const registry = createRegistry();
	const store = await openStore(runsDir, { models, registry });
	registry.install(overseerExtension({ store }));
	mkdirSync(dirname(out), { recursive: true });
	const stop = new AbortController();
	process.on("SIGINT", () => {
		if (stop.signal.aborted) process.exit(130);
		console.log("\nstopping after this episode's next arm call; Ctrl-C again to quit now");
		stop.abort(new Error("stopped from the terminal"));
	});
	const done: EpisodeLine[] = [];
	try {
		for (const category of categories)
			for (const seed of seeds) {
				if (stop.signal.aborted) break;
				console.log(`${label} ${category} seed ${seed} ...`);
				const line = await episode({ planner, url, store, category, seed, label, placeAt, steps, minutes, decider, claude, view: config.viewpoints.wrist, wordsDir: config.runsDir, stop: stop.signal });
				appendFileSync(out, JSON.stringify(line) + "\n");
				done.push(line);
				console.log(`  placed ${line.placed} lifted ${line.lifted} grasped ${line.grasped} located ${line.located} progress ${line.progress} | ${line.seconds} s, ${line.fast_calls} fast, ${line.slow_calls} slow | run #${line.run} ${line.exit}: ${line.reason}`);
			}
	} finally {
		await store.close();
	}
	console.log(`\n${table(done)}\n\n(${placeAt ? `goals name the ${TARGET_NAME}; find_target locates it by sight` : "goals are oracle instructions: side and distance from ground truth"})\nlines appended to ${out}`);
	return 0;
}

if (import.meta.url === `file://${process.argv[1]}`)
	main().then(
		(code) => process.stdout.write("", () => process.exit(code)),
		(e) => {
			console.error(`bench: ${(e as Error).message}`);
			process.exit(1);
		},
	);
