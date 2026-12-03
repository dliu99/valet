#!/usr/bin/env node
import { parseArgs } from "node:util";
import { createRegistry, type ConversationId } from "@earendil-works/pi-durable";
import { runAgent } from "./agent.ts";
import { armClient, type ArmClient } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type Config, type DeciderKind } from "./config.ts";
import { makeDecider } from "./decision.ts";
import { chatModels, splitModel, type ChatModels } from "./models.ts";
import { runGoal, runSkill, thresholdsFor, type Exit } from "./director.ts";
import { overseerExtension, startOverseer } from "./overseer.ts";
import type { ProgramDeps } from "./program.ts";
import { readPrompts } from "./prompts.ts";
import { conversationSink, ctx, openStore, recorded, Recorder, startRun, StepEntry, TickEntry, updateRun, type RunStatus, type StepData, type Store, type TickData } from "./record.ts";
import { skillNamed, SKILLS, type Scratch } from "./skills.ts";
import { serveUI } from "./ui.ts";

const HELP = `valet: Jev picks every step of the SO-101 from code skills, Claude checks the key states, armd owns the hardware.

  valet do "<goal>" --what "<object>" [--to "<spot>"] [--steps N] [--no-claude]
                            Jev picks skills (and how far) toward a goal on the arm, at most N steps (default 24);
                            --to names the spot to set the object on, found by sight (e.g. "blue square")
  valet skill <name> --what "<object>" [--to "<spot>"] [--amount N]
                            run one skill on the arm (find_object, approach, descend, close, lift, ...)
  valet agent "<command>" [--model <p/m>]
                            a vision-language model drives the arm directly: it sees the wrist picture after every
                            action and acts through general tools (move, tilt, roll, grip, locate); default
                            anthropic/claude-opus-5-5
  valet app                 the app: the live cameras with keyboard control, what the decision model and the planner
                            are doing over the picture, and a task typed or spoken (Whistle; \`cd voice && uv sync\`)
  valet ui                  the debug UI: every run in runs/valet.sqlite, the live arm, and buttons for torque, the
                            jaws, small moves, stopping a run and recording moves made by hand

  --decider <kind>          jev | gemini | h2o | chat (default from [decider], jev)
  --chat <p/m>              with --decider chat: the chat model, e.g. anthropic/claude-haiku-5-5, local/<ollama model>
  --overseer <p/m>          the model that checks the key states: anthropic/..., google/..., local/<ollama model>
                            (default from [overseer])
  --armd <url>              armd's URL (default from [armd], http://127.0.0.1:8750)
  --config <file>           valet.toml (default: ./valet.toml if present)
  --runs <dir>              where runs are kept (default runs)
  --port <n>                the app's and debug UI's port (default 8760)
  --ui                      with do: serve the debug UI while the run goes

Keys (TYPESAFE_API_KEY for jev, GEMINI_API_KEY for gemini and google/..., ANTHROPIC_API_KEY) come from .env here, else from the main checkout's .env.
`;

async function main(): Promise<number> {
	const { positionals, values } = parseArgs({
		allowPositionals: true,
		options: {
			decider: { type: "string" },
			chat: { type: "string" },
			overseer: { type: "string" },
			armd: { type: "string" },
			config: { type: "string" },
			runs: { type: "string" },
			port: { type: "string" },
			what: { type: "string" },
			to: { type: "string" },
			steps: { type: "string" },
			amount: { type: "string" },
			ui: { type: "boolean" },
			"no-claude": { type: "boolean" },
			model: { type: "string" },
			help: { type: "boolean", short: "h" },
		},
	});
	const [cmd, arg] = positionals;
	if (values.help || !cmd || !["do", "skill", "ui", "app", "agent"].includes(cmd)) {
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
	if (values.chat) config.decider.chat = values.chat;
	if (values.armd) config.armdUrl = values.armd;

	if (cmd === "ui" || cmd === "app") {
		const store = await openStore(config.runsDir, { readOnly: true });
		await serveUI({ store, config, chat: chatModels(config), port: config.uiPort });
		const base = `http://127.0.0.1:${config.uiPort}`;
		console.log(cmd === "app" ? `app on ${base} (debug UI on ${base}/dev)` : `debug UI on ${base}/dev (runs read-only; the console's buttons drive armd); the app is ${base}`);
		return new Promise(() => {});
	}

	const arm = armClient(config.armdUrl);
	const chat = chatModels(config);
	if (cmd === "agent") return agentCommand(arg, values.model ?? "anthropic/claude-opus-5-5", config, arm, chat, Boolean(values.ui));
	if (cmd === "do") return doGoal(arg, values.what, values.to, values.steps, config, arm, chat, Boolean(values.ui), values["no-claude"] ? null : (values.overseer ?? config.overseer));
	return oneSkill(arg, values.what, values.to, values.amount, config, arm, chat);
}

async function doGoal(text: string | undefined, what: string | undefined, to: string | undefined, stepsArg: string | undefined, config: Config, arm: ArmClient, chat: ChatModels, withUI: boolean, overseerSpec: string | null): Promise<number> {
	if (!text || !what) throw new Error('valet do "<goal>" --what "<object>" [--steps N]');
	const steps = stepsArg === undefined ? undefined : Number(stepsArg);
	if (steps !== undefined && !(Number.isInteger(steps) && steps > 0)) throw new Error("--steps is a whole number above 0");
	if (overseerSpec) chat.resolve(overseerSpec);
	const claude = overseerSpec ? splitModel(overseerSpec) : null;
	const decider = await makeDecider(config.decider.kind, { config, chat });
	const registry = createRegistry();
	const store = await openStore(config.runsDir, { models: chat.models, registry });
	registry.install(overseerExtension({ store }));
	try {
		await stopUnfinishedRuns(store);
		const id = await startRun(store, { pid: process.pid, kind: "do", goal: `${text} (${what}${to ? ` onto ${to}` : ""})`, planner: claude ? `${claude.provider}/${claude.modelId}` : "none", decider: decider.id });
		if (withUI) {
			// A standing `valet ui` already shows this run: it reads the same store.
			const served = await serveUI({ store, config, chat, port: config.uiPort }).catch((e: NodeJS.ErrnoException) => (e.code === "EADDRINUSE" ? null : Promise.reject(e)));
			console.log(served ? `debug UI on http://127.0.0.1:${config.uiPort}/dev` : `debug UI already serving on http://127.0.0.1:${config.uiPort}/dev`);
		}
		console.log(`run #${id}: ${text}\nobject ${what}${to ? `, onto ${to}` : ""}, decider ${decider.id}, armd ${arm.url}`);
		void follow(store, id);
		const recorder = new Recorder(store.framesDir, conversationSink(store, id));
		const overseer = claude ? await startOverseer(store, id, claude, recorder) : undefined;
		const helpers = { prompts: () => readPrompts(config.runsDir, decider.id), thresholds: thresholdsFor(config.runsDir, decider.id), ...(overseer ? { overseer } : {}) };
		const report = await runGoal({ text, what, ...(to ? { to } : {}), ...(steps ? { steps } : {}) }, { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist }, stopOnCtrlC(), SKILLS, {}, helpers);
		await updateRun(store, id, (r) => Object.assign(r, { status: RUN_STATUS[report.exit], endedAt: Date.now(), summary: `${report.exit}: ${report.reason}` }));
		console.log(`run #${id}: ${report.exit}: ${report.reason}`);
		return report.exit === "done" ? 0 : 1;
	} finally {
		await store.close();
	}
}

async function agentCommand(command: string | undefined, modelSpec: string, config: Config, arm: ArmClient, chat: ChatModels, withUI: boolean): Promise<number> {
	if (!command) throw new Error('valet agent "<command>" [--model <provider/model>]');
	chat.resolve(modelSpec);
	const decider = await makeDecider(config.decider.kind, { config, chat });
	const store = await openStore(config.runsDir, { models: chat.models });
	try {
		await stopUnfinishedRuns(store);
		await arm.hold();
		const id = await startRun(store, { pid: process.pid, kind: "do", goal: command, planner: modelSpec, decider: `agent:${modelSpec}` });
		if (withUI) {
			const served = await serveUI({ store, config, chat, port: config.uiPort }).catch((e: NodeJS.ErrnoException) => (e.code === "EADDRINUSE" ? null : Promise.reject(e)));
			console.log(served ? `debug UI on http://127.0.0.1:${config.uiPort}/dev` : `debug UI already serving on http://127.0.0.1:${config.uiPort}/dev`);
		}
		console.log(`run #${id}: ${command}
agent ${modelSpec}, armd ${arm.url}`);
		const recorder = new Recorder(store.framesDir, conversationSink(store, id));
		const deps: ProgramDeps = { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist };
		const report = await runAgent({ command, model: modelSpec, chat, deps, recorder, signal: stopOnCtrlC(), say: (l) => console.log(l) }).catch((e: Error) => ({ done: false, success: false, summary: `failed: ${e.message}`, turns: 0 }));
		await updateRun(store, id, (r) => Object.assign(r, { status: report.success ? "done" : report.summary.startsWith("stopped") ? "stopped" : "failed", endedAt: Date.now(), summary: report.summary }));
		console.log(`run #${id}: ${report.success ? "done" : "not done"} after ${report.turns} turns: ${report.summary}`);
		return report.success ? 0 : 1;
	} finally {
		await store.close();
	}
}

const RUN_STATUS: Record<Exit, RunStatus> = { done: "done", stuck: "stopped", unsure: "stopped", budget: "stopped", interrupted: "stopped", failed: "failed" };

async function oneSkill(name: string | undefined, what: string | undefined, to: string | undefined, amountArg: string | undefined, config: Config, arm: ArmClient, chat: ChatModels): Promise<number> {
	if (!name || !what) throw new Error('valet skill <name> --what "<object>" [--amount N]');
	const skill = skillNamed(name);
	const amount = amountArg === undefined ? undefined : Number(amountArg);
	if (amount !== undefined && (!skill.amount || !Number.isFinite(amount))) throw new Error(skill.amount ? "--amount is a number" : `${name} takes no amount`);
	const decider = await makeDecider(config.decider.kind, { config, chat });
	const store = await openStore(config.runsDir, { models: chat.models });
	try {
		await stopUnfinishedRuns(store);
		await arm.hold();
		const label = `${name}${skill.amount && amount !== undefined ? ` ${amount} ${skill.amount.unit}` : ""}: ${what}`;
		const id = await startRun(store, { pid: process.pid, kind: "skill", goal: label, planner: "none", decider: decider.id });
		const recorder = new Recorder(store.framesDir, conversationSink(store, id));
		const deps: ProgramDeps = { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist };
		const scratch: Scratch = {};
		const args = { what, ...(to ? { to } : {}), ...(amount !== undefined ? { amount } : {}) };
		const run = await runSkill(skill, args, scratch, deps, stopOnCtrlC(), "skill");
		const step: StepData = { task: "skill", step: 1, goal: label, what, skill: name, amount: amount ?? null, unit: (amount !== undefined && skill.amount?.unit) || null, p: null, ok: run.result.ok, why: run.result.why, result: recorder.redact(run.result), log: run.log, held: recorder.redact(scratch.held ?? null), ms: run.ms };
		await recorder.step(step);
		await updateRun(store, id, (r) => Object.assign(r, { status: run.result.ok ? "done" : "failed", endedAt: Date.now(), summary: run.result.why }));
		console.log(JSON.stringify({ run: id, ...run }, null, 2));
		return run.result.ok ? 0 : 1;
	} finally {
		await store.close();
	}
}

/** The first Ctrl-C stops the goal or skill at its next arm call and holds the arm; a second one quits at once. */
function stopOnCtrlC(): AbortSignal {
	const stop = new AbortController();
	process.on("SIGINT", () => {
		if (stop.signal.aborted) process.exit(130);
		console.log("\nstopping at the next arm call; Ctrl-C again to quit now");
		stop.abort(new Error("stopped from the terminal or the debug UI"));
	});
	return stop.signal;
}

/**
 * Runs an earlier process left unfinished would resume as soon as this process schedules work, and could move the arm
 * for a goal nobody is watching; they are stopped instead, and their records kept.
 */
async function stopUnfinishedRuns(store: Store): Promise<void> {
	const inspection = await store.harness.inspect(ctx);
	const ids = new Set(inspection.tasks.map((t) => t.record.conversationId as ConversationId));
	for (const id of ids) {
		const conv = await store.harness.conversation(id, ctx);
		if (!conv) continue;
		console.log(`stopping run #${id}, left unfinished by an earlier process`);
		await conv.abort(ctx);
		await updateRun(store, id, (r) => {
			if (r.status === "running") Object.assign(r, { status: "stopped", summary: "left unfinished by an earlier process; stopped when a new run started", endedAt: Date.now() });
		}).catch(() => undefined);
	}
}

async function follow(store: Store, id: ConversationId): Promise<void> {
	const conv = await store.harness.conversation(id, ctx);
	if (!conv) return;
	const watch = await conv.watch(ctx);
	const seen = new Set<string>();
	const show = (entries: readonly { id: unknown; kind: string; data?: unknown; model?: readonly unknown[] }[]) => {
		for (const e of entries) {
			const key = String(e.id);
			if (seen.has(key)) continue;
			seen.add(key);
			if (e.kind === TickEntry.kind) {
				const t = e.data as TickData;
				const r = t.reading as { action?: string; p?: number } | null;
				const delta = t.motion && (t.motion as { kind?: string }).kind === "delta" ? ` ${JSON.stringify(t.motion).replace(/"kind":"delta",?/, "")}` : "";
				const what = r?.action ?? Object.keys((t.questions as object | null) ?? {}).join(", ");
				const line = t.error ? `error: ${t.error}` : `${what}${delta || (t.step ? ` ${t.step}` : "")}${r?.p == null ? "" : ` (p ${r.p.toFixed(2)})`}`;
				console.log(`  ${t.role} ${t.task}#${t.tick ?? "-"} ${line}  [${t.ms.model} ms]`);
			} else if (e.kind === StepEntry.kind) {
				const s = e.data as StepData;
				console.log(`  -> ${s.skill}${s.amount == null ? "" : ` ${s.amount} ${s.unit}`}: ${s.ok ? "ok" : "not ok"}: ${s.why}  [${(s.ms / 1000).toFixed(1)} s]`);
			} else if (e.kind === "pi.assistant") {
				const msg = e.model?.[0] as { content?: { type: string; name?: string; text?: string }[] } | undefined;
				for (const c of msg?.content ?? []) {
					if (c.type === "toolCall") console.log(`claude: ${c.name}`);
					else if (c.type === "text" && c.text?.trim()) console.log(`claude: ${c.text.trim().slice(0, 400)}`);
				}
			}
		}
	};
	show(watch.value.entries as never);
	watch.start(async (call) => {
		if (call.kind === "value") show(call.value.entries as never);
	});
}

main().then(
	(code) => process.stdout.write("", () => process.exit(code)),
	(e) => {
		console.error(`valet: ${(e as Error).message}`);
		process.exit(1);
	},
);
