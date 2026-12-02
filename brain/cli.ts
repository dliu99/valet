#!/usr/bin/env node
import { parseArgs } from "node:util";
import { armClient, type ArmClient, type ArmState } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, probability, type Config, type DeciderKind } from "./config.ts";
import { makeDecider, topChoice, type Answers } from "./decision.ts";
import { CHOICE_ID, GATE, runGoal, runSkill, type Exit } from "./director.ts";
import { makeJudge } from "./judge.ts";
import { makeOverseer } from "./overseer.ts";
import type { ProgramDeps } from "./program.ts";
import { readPrompts } from "./prompts.ts";
import { JudgeEntry, openStore, recorded, recordedDecisions, Recorder, requestOf, runSink, startRun, StepEntry, TickEntry, updateRun, type JudgeData, type RunId, type RunStatus, type Sink, type StepData, type Store, type TickData } from "./record.ts";
import { skillNamed, SKILLS, type Scratch } from "./skills.ts";
import { serveUI } from "./ui.ts";

const HELP = `valet: a decision model picks every step of the SO-101 from code skills; armd owns the hardware.

  valet do "<goal>" --what "<object>" [--steps N] [--sure P] [--margin P] [--no-judge]
                            the decider picks skills (and how far) toward a goal on the arm, at most N steps (default 24);
                            a choice runs only when at least P sure and P ahead of the next (default from [decider],
                            0.25 and 0.05; --sure 0 --margin 0 acts on the top choice); the judge checks key states
  valet skill <name> --what "<object>" [--amount N]
                            run one skill on the arm (find_object, approach, descend, close, lift, ...)
  valet replay --run <id>   re-ask a run's recorded skill choices (same pictures, same words) with --decider;
                            report how often the top choice is the same
  valet ui                  the debug UI over runs/valet.db; it never moves the arm

  --decider <kind>          jev | h2o | gemini (default from [decider], else jev; gemini without TYPESAFE_API_KEY)
  --judge <model>           the model that checks do's checkpoints (default from [judge], claude-haiku-5-5;
                            without ANTHROPIC_API_KEY, [judge] fallback, a Gemini model)
  --armd <url>              armd's URL (default from [armd], http://127.0.0.1:8750)
  --config <file>           valet.toml (default: ./valet.toml if present)
  --runs <dir>              where runs are kept (default runs)
  --port <n>                the debug UI's port (default 8760)
  --ui                      with do: serve the debug UI while the run goes

Keys (TYPESAFE_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY) come from .env here, else from the main checkout's .env.
`;

async function main(): Promise<number> {
	const { positionals, values } = parseArgs({
		allowPositionals: true,
		options: {
			decider: { type: "string" },
			judge: { type: "string" },
			armd: { type: "string" },
			config: { type: "string" },
			runs: { type: "string" },
			port: { type: "string" },
			run: { type: "string" },
			what: { type: "string" },
			steps: { type: "string" },
			sure: { type: "string" },
			margin: { type: "string" },
			amount: { type: "string" },
			ui: { type: "boolean" },
			"no-judge": { type: "boolean" },
			help: { type: "boolean", short: "h" },
		},
	});
	const [cmd, arg] = positionals;
	if (values.help || !cmd || !["do", "skill", "replay", "ui"].includes(cmd)) {
		process.stdout.write(HELP);
		return cmd && !values.help ? 2 : 0;
	}
	loadEnv();
	const config = loadConfig(values.config);
	if (values.runs) config.runsDir = values.runs;
	if (values.port) config.uiPort = Number(values.port);
	if (values.decider) {
		if (!DECIDER_KINDS.includes(values.decider as DeciderKind)) throw new Error(`--decider must be one of ${DECIDER_KINDS.join(", ")}`);
		config.decider.kind = values.decider as DeciderKind;
	}
	if (values.judge) config.judge.model = values.judge;
	if (values.armd) config.armdUrl = values.armd;
	for (const k of ["sure", "margin"] as const) if (values[k] !== undefined) config.decider.gate[k] = probability(`--${k}`, values[k]);

	if (cmd === "ui") {
		const store = await openStore(config.runsDir);
		await serveUI({ store, config, port: config.uiPort });
		console.log(`debug UI on http://127.0.0.1:${config.uiPort}`);
		return new Promise(() => {});
	}
	if (cmd === "replay") return replay(values.run, config);
	const arm = armClient(config.armdUrl);
	if (cmd === "do") return doGoal(arg, values.what, values.steps, config, arm, Boolean(values.ui), !values["no-judge"]);
	return oneSkill(arg, values.what, values.amount, config, arm);
}

async function doGoal(text: string | undefined, what: string | undefined, stepsArg: string | undefined, config: Config, arm: ArmClient, withUI: boolean, judged: boolean): Promise<number> {
	if (!text || !what) throw new Error('valet do "<goal>" --what "<object>" [--steps N]');
	const steps = stepsArg === undefined ? undefined : Number(stepsArg);
	if (steps !== undefined && !(Number.isInteger(steps) && steps > 0)) throw new Error("--steps is a whole number above 0");
	const decider = await makeDecider(config.decider.kind, { config });
	const judge = judged ? makeJudge(config.judge) : null;
	const words = readPrompts(config.runsDir);
	const store = await openStore(config.runsDir);
	const gate = { ...GATE, ...config.decider.gate };
	const id = await startRun(store, { kind: "do", goal: `${text} (${what})`, overseer: judge?.id ?? "none", decider: decider.id, gate });
	return finish(store, id, async () => {
		if (withUI) {
			await serveUI({ store, config, port: config.uiPort });
			console.log(`debug UI on http://127.0.0.1:${config.uiPort}`);
		}
		console.log(`run #${id}: ${text}\nobject ${what}, decider ${decider.id} (acts at p ${gate.sure}, ${gate.margin} ahead), judge ${judge?.id ?? "none"}, armd ${arm.url}`);
		const recorder = new Recorder(store.framesDir, printing(runSink(store, id)));
		const overseer = judge ? makeOverseer({ store, run: id, recorder, judge }) : undefined;
		const helpers = { prompts: () => words, gate, ...(overseer ? { overseer } : {}) };
		const report = await runGoal({ text, what, ...(steps ? { steps } : {}) }, { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist }, stopOnCtrlC(), SKILLS, {}, helpers);
		console.log(`run #${id}: ${report.exit}: ${report.reason}`);
		return { status: RUN_STATUS[report.exit], summary: `${report.exit}: ${report.reason}`, code: report.exit === "done" ? 0 : 1 };
	});
}

const RUN_STATUS: Record<Exit, RunStatus> = { done: "done", stuck: "stopped", unsure: "stopped", budget: "stopped", interrupted: "stopped", failed: "failed" };

async function oneSkill(name: string | undefined, what: string | undefined, amountArg: string | undefined, config: Config, arm: ArmClient): Promise<number> {
	if (!name || !what) throw new Error('valet skill <name> --what "<object>" [--amount N]');
	const skill = skillNamed(name);
	const amount = amountArg === undefined ? undefined : Number(amountArg);
	if (amount !== undefined && (!skill.amount || !Number.isFinite(amount))) throw new Error(skill.amount ? "--amount is a number" : `${name} takes no amount`);
	const decider = await makeDecider(config.decider.kind, { config });
	const store = await openStore(config.runsDir);
	const label = `${name}${skill.amount && amount !== undefined ? ` ${amount} ${skill.amount.unit}` : ""}: ${what}`;
	const id = await startRun(store, { kind: "skill", goal: label, decider: decider.id });
	return finish(store, id, async () => {
		await arm.hold();
		const recorder = new Recorder(store.framesDir, printing(runSink(store, id)));
		const deps: ProgramDeps = { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist };
		const scratch: Scratch = {};
		const args = { what, ...(amount !== undefined ? { amount } : {}) };
		const run = await runSkill(skill, args, scratch, deps, stopOnCtrlC(), "skill");
		const step: StepData = { task: "skill", step: 1, goal: label, what, skill: name, amount: amount ?? null, unit: (amount !== undefined && skill.amount?.unit) || null, p: null, ok: run.result.ok, why: run.result.why, result: recorder.redact(run.result), log: run.log, held: recorder.redact(scratch.held ?? null), ms: run.ms };
		await recorder.step(step);
		console.log(JSON.stringify({ run: id, ...run }, null, 2));
		return { status: run.result.ok ? "done" : "failed", summary: run.result.why, code: run.result.ok ? 0 : 1 };
	});
}

/** Re-asks every skill choice a run recorded, verbatim, and counts how often the top choice is the same. */
async function replay(runId: string | undefined, config: Config): Promise<number> {
	if (!runId) throw new Error("valet replay --run <id> [--decider <kind>]");
	const decider = await makeDecider(config.decider.kind, { config });
	const store = await openStore(config.runsDir);
	const asked = (await recordedDecisions(store, Number(runId))).filter((t) => t.role === "step");
	if (!asked.length) {
		await store.close();
		throw new Error(`run ${runId} has no recorded skill choices`);
	}
	const id = await startRun(store, { kind: "replay", goal: `replay of run #${runId}`, decider: decider.id });
	return finish(store, id, async () => {
		const recorder = new Recorder(store.framesDir, runSink(store, id));
		const model = recorded(decider, recorder);
		let same = 0;
		for (const t of asked) {
			const then = topChoice((t.answers as unknown as Answers)[CHOICE_ID]);
			const answers = await model.decide(requestOf(t, recorder), {
				role: "replay",
				task: t.task ?? "replay",
				tick: t.tick ?? 0,
				facts: { arm: t.arm as unknown as ArmState, recent: t.recent as unknown as object[] },
				plan: (a) => {
					const top = topChoice(a[CHOICE_ID]);
					return { reading: { action: top?.choice ?? "?", p: top?.p ?? 0 }, motion: null, step: null };
				},
			});
			const now = topChoice(answers[CHOICE_ID]);
			if (now?.choice === then?.choice) same++;
			console.log(`${t.task}#${t.tick}: recorded ${then?.choice} (p ${then?.p.toFixed(2)}) -> now ${now?.choice} (p ${now?.p.toFixed(2)})`);
		}
		const summary = `same top choice as recorded on ${same}/${asked.length} steps`;
		console.log(`run #${id}: ${summary}`);
		return { status: "done", summary, code: 0 };
	});
}

/** Runs a run's body and records how it ended; a body that throws marks the run failed with the error. */
async function finish(store: Store, id: RunId, body: () => Promise<{ status: RunStatus; summary: string; code: number }>): Promise<number> {
	let end: { status: RunStatus; summary: string; code: number };
	try {
		end = await body();
	} catch (e) {
		end = { status: "failed", summary: (e as Error).message, code: 1 };
		console.error(`valet: ${end.summary}`);
	}
	try {
		await updateRun(store, id, (r) => Object.assign(r, { status: end.status, endedAt: Date.now(), summary: end.summary }));
	} finally {
		await store.close();
	}
	return end.code;
}

/** The first Ctrl-C stops the goal or skill at its next arm call and holds the arm; a second one quits at once. */
function stopOnCtrlC(): AbortSignal {
	const stop = new AbortController();
	process.on("SIGINT", () => {
		if (stop.signal.aborted) process.exit(130);
		console.log("\nstopping at the next arm call; Ctrl-C again to quit now");
		stop.abort(new Error("stopped from the terminal"));
	});
	return stop.signal;
}

/** Records to `sink`, and prints a line for each decision, step and judge verdict as it is recorded. */
function printing(sink: Sink): Sink {
	return {
		async append(kind, data) {
			await sink.append(kind, data);
			if (kind === TickEntry.kind) {
				const t = data as TickData;
				const r = t.reading as { action?: string; p?: number } | null;
				const what = r?.action ?? Object.keys((t.questions as object | null) ?? {}).join(", ");
				const line = t.error ? `error: ${t.error}` : `${what}${t.step ? ` ${t.step}` : ""}${r?.p == null ? "" : ` (p ${r.p.toFixed(2)})`}`;
				console.log(`  ${t.role} ${t.task}#${t.tick ?? "-"} ${line}  [${t.ms.model} ms]`);
			} else if (kind === StepEntry.kind) {
				const s = data as StepData;
				console.log(`  -> ${s.skill}${s.amount == null ? "" : ` ${s.amount} ${s.unit}`}: ${s.ok ? "ok" : "not ok"}: ${s.why}  [${(s.ms / 1000).toFixed(1)} s]`);
			} else if (kind === JudgeEntry.kind) {
				const j = data as JudgeData;
				const v = j.verdict as { agree?: boolean; why?: string } | null;
				console.log(`  judge ${j.checkpoint}: ${v ? `${v.agree ? "agrees" : "disagrees"}: ${v.why}` : `error: ${j.error}`}  [${j.ms} ms]`);
			}
		},
	};
}

main().then(
	(code) => process.exit(code),
	(e) => {
		console.error(`valet: ${(e as Error).message}`);
		process.exit(1);
	},
);
