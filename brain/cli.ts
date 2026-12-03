#!/usr/bin/env node
import { join } from "node:path";
import { parseArgs } from "node:util";
import type { ConversationId } from "@earendil-works/pi-durable";
import { runAgent } from "./agent.ts";
import { armClient, type ArmClient } from "./arm.ts";
import { DECIDER_KINDS, loadConfig, loadEnv, type Config, type DeciderKind } from "./config.ts";
import { makeDecider } from "./decision.ts";
import { chatModels, type ChatModels } from "./models.ts";
import type { ProgramDeps } from "./program.ts";
import { conversationSink, ctx, openStore, recorded, Recorder, startRun, updateRun, type Store } from "./record.ts";
import { serveUI } from "./ui.ts";

const HELP = `valet: a planner drives the SO-101's spoons from the wrist picture, a fast decision model answers its yes/no questions, armd owns the hardware.

  valet agent "<command>" [--model <p/m>] [--ui]
                            a vision-language model drives the arm directly: it sees the wrist picture after every
                            action and acts through a few tools (move, move_to, spoons, check, look, done); default
                            anthropic/claude-opus-5-5
  valet app                 the app: the live cameras with keyboard control, what the planner and the decision model
                            are doing over the picture, and a task typed or spoken (Whistle; \`cd voice && uv sync\`)
  valet ui                  the debug UI: every run in runs/valet.sqlite, the live arm, and buttons for torque, the
                            jaws, small moves, stopping a run and recording moves made by hand

  valet cycle               the benchmark: carries the bread from one station to another and back, --cycles times,
                            timing each leg and scoring it from the gripper (stations: [cycle] in valet.toml;
                            --start b begins at station b, --label names the variant in runs/bench.jsonl)
  valet export <run>        a run as files to read or hand on: runs/exports/run-<n>/trace.html (one page with every
                            turn, tool output and picture), trace.md with frames/, and trace.json (--out <dir>)

  --decider <kind>          who answers the agent's checks: jev | gemini | h2o | chat (default from [decider], h2o)
  --chat <p/m>              with --decider chat: the chat model, e.g. anthropic/claude-haiku-5-5, local/<ollama model>
  --armd <url>              armd's URL (default from [armd], http://127.0.0.1:8750)
  --config <file>           valet.toml (default: ./valet.toml if present)
  --runs <dir>              where runs are kept (default runs)
  --port <n>                the app's and debug UI's port (default 8760)
  --ui                      with agent: serve the app and the debug UI while the run goes

Keys (TYPESAFE_API_KEY for jev, GEMINI_API_KEY for gemini and google/..., ANTHROPIC_API_KEY) come from .env here, else from the main checkout's .env.
`;

async function main(): Promise<number> {
	const { positionals, values } = parseArgs({
		allowPositionals: true,
		options: {
			decider: { type: "string" },
			chat: { type: "string" },
			armd: { type: "string" },
			config: { type: "string" },
			runs: { type: "string" },
			port: { type: "string" },
			ui: { type: "boolean" },
			out: { type: "string" },
			cycles: { type: "string" },
			label: { type: "string" },
			start: { type: "string" },
			at: { type: "string" },
			model: { type: "string" },
			help: { type: "boolean", short: "h" },
		},
	});
	const [cmd, arg] = positionals;
	if (values.help || !cmd || !["agent", "app", "ui", "export", "cycle"].includes(cmd)) {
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

	if (cmd === "export") {
		if (!arg || !Number.isInteger(Number(arg))) throw new Error("valet export <run number> [--out <dir>]");
		const store = await openStore(config.runsDir, { readOnly: true });
		try {
			const { writeExport } = await import("./export.ts");
			console.log(await writeExport(store, Number(arg), values.out ?? join(config.runsDir, "exports", `run-${arg}`)));
		} finally {
			await store.close();
		}
		return 0;
	}
	if (cmd === "ui" || cmd === "app") {
		const store = await openStore(config.runsDir, { readOnly: true });
		await serveUI({ store, config, chat: chatModels(config), port: config.uiPort });
		const base = `http://127.0.0.1:${config.uiPort}`;
		console.log(cmd === "app" ? `app on ${base} (debug UI on ${base}/dev)` : `debug UI on ${base}/dev (runs read-only; the console's buttons drive armd); the app is ${base}`);
		return new Promise(() => {});
	}

	if (cmd === "cycle") return cycleCommand(config, armClient(config.armdUrl), chatModels(config), { cycles: Number(values.cycles ?? 1), label: values.label ?? "", startAtB: values.start === "b", at: values.at });
	return agentCommand(arg, values.model ?? "anthropic/claude-opus-5-5", config, armClient(config.armdUrl), chatModels(config), Boolean(values.ui));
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

/** `valet cycle`: the stations and the hover come from [cycle] in valet.toml; each leg is recorded as a step of one run. */
async function cycleCommand(config: Config, arm: ArmClient, chat: ChatModels, o: { cycles: number; label: string; startAtB: boolean; at?: string }): Promise<number> {
	const { parse } = await import("smol-toml");
	const { readFileSync } = await import("node:fs");
	const { runCycles } = await import("./cycle.ts");
	const c = (config.file ? (parse(readFileSync(config.file, "utf8")) as { cycle?: Record<string, any> }).cycle : undefined) ?? undefined;
	if (!c?.a || !c?.b) throw new Error("valet cycle needs [cycle], [cycle.a] and [cycle.b] in valet.toml (see valet.example.toml)");
	const station = (s: Record<string, any>): import("./cycle.ts").Station => ({ name: String(s.name), spot: { pan_deg: Number(s.pan_deg), reach_cm: Number(s.reach_cm) }, ...(s.container ? { container: String(s.container) } : {}), floor_cm: Number(s.floor_cm), release_cm: Number(s.release_cm), aside_cm: Number(s.aside_cm ?? -8), pitch_deg: Number(s.pitch_deg ?? c.pitch_deg ?? 47) });
	const decider = await makeDecider(config.decider.kind, { config, chat });
	const store = await openStore(config.runsDir, { models: chat.models });
	try {
		await stopUnfinishedRuns(store);
		await arm.hold();
		const goal = `cycle x${o.cycles}: ${c.what ?? "bread"} between ${c.a.name} and ${c.b.name}${o.label ? ` [${o.label}]` : ""}`;
		const id = await startRun(store, { pid: process.pid, kind: "do", goal, planner: "none (valet cycle)", decider: config.decider.kind });
		console.log(`run #${id}: ${goal}`);
		const recorder = new Recorder(store.framesDir, conversationSink(store, id));
		const deps: ProgramDeps = { arm, model: recorded(decider, recorder), recorder, view: config.viewpoints.wrist };
		const [first, second] = o.startAtB ? [station(c.b), station(c.a)] : [station(c.a), station(c.b)];
		// --at "pan,reach": where the thing lies now at the first station, when a run left it off its spot.
		if (o.at) {
			const [pan_deg, reach_cm] = o.at.split(",").map(Number);
			if (!Number.isFinite(pan_deg) || !Number.isFinite(reach_cm)) throw new Error('--at is "pan_deg,reach_cm"');
			first.at = { pan_deg: pan_deg as number, reach_cm: reach_cm as number };
		}
		const report = await runCycles({ what: String(c.what ?? "bread"), a: first, b: second, cycles: o.cycles, hover_cm: Number(c.hover_cm ?? 9.5), roll_deg: Number(c.roll_deg ?? -97), open_pct: Number(c.open_pct ?? 42), label: o.label, log: join(config.runsDir, "bench.jsonl"), deps, recorder, signal: stopOnCtrlC(), say: (l) => console.log(l) }).catch((e: Error) => ({ legs: [], done: 0, summary: `failed: ${e.message}` }));
		await updateRun(store, id, (r) => Object.assign(r, { status: report.done === o.cycles ? "done" : "failed", endedAt: Date.now(), summary: report.summary }));
		console.log(`run #${id}: ${report.summary}`);
		return report.done === o.cycles ? 0 : 1;
	} finally {
		await store.close();
	}
}

/** The first Ctrl-C stops the run at its next arm call and holds the arm; a second one quits at once. */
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

main().then(
	(code) => process.stdout.write("", () => process.exit(code)),
	(e) => {
		console.error(`valet: ${(e as Error).message}`);
		process.exit(1);
	},
);
