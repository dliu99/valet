import { spawn, type ChildProcess } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import type { ConversationId, EntryRecord } from "@earendil-works/pi-durable";
import { armClient, CAMS, type ArmClient, type ArmState, type Cam } from "./arm.ts";
import type { Config } from "./config.ts";
import type { Answer, Question } from "./decision.ts";
import { CHOICE_ID } from "./director.ts";
import { ctx, RunDoc, RunIndex, type RunState, type SamData, type StepData, type Store, type TickData, type TurnData } from "./record.ts";

/**
 * The app (ui/app.html): the person's page for the arm. The live cameras fill it; over them, who is acting in the
 * running run, the decision model's latest answers, the planner's words and SAM 3's boxes; keys drive the arm; a task
 * typed or spoken (Whistle, voice/) starts a run as `valet agent` or `valet do` in a child process.
 * Served by brain/ui.ts at / (the debug UI, which keeps every record, is at /dev); this page shows only what is happening now.
 */

const PAGE = new URL("../ui/app.html", import.meta.url);
const CLI = fileURLToPath(new URL("./cli.ts", import.meta.url));
const VOICE = fileURLToPath(new URL("../voice/", import.meta.url));

/**
 * The shared camera poll while a page watches: the cameras give 10 frames a second, and each armd /frames also reads
 * the joints on the servo bus (to turn the wrist frame upright), so it asks about 8 times a second for every page at once.
 */
const FRAME_MS = 125;
const FRAME_SIDE = 960;
const STATE_MS = 300;
/** How many of the newest records a look at the running run reads. */
const RECENT = 120;
/** A run that ended longer ago than this is shown as the last run, without its decisions over the picture. */
const FRESH_MS = 120_000;
const FEED = 14;

export interface AppOptions {
	store: Store;
	config: Config;
}

type Send = (status: number, body: unknown, type?: string) => void;
export type AppRoute = (req: IncomingMessage, res: ServerResponse, url: URL, send: Send, body: () => Promise<string>) => Promise<boolean>;

export function appRoutes(o: AppOptions): AppRoute {
	const arm = armClient(o.config.armdUrl, 3000);
	const feed = cameraFeed(arm);
	const tasks = taskRunner(o.config);
	const voice = whistle();
	let cached: { at: number; value: Promise<unknown> } | undefined;

	const now = async () => {
		const [state, run] = await Promise.all([feed.state(), newestRun(o.store)]);
		const live = run && run.live;
		const fresh = run && (live || (run.endedAt ?? 0) > Date.now() - FRESH_MS);
		const entries = fresh ? await recentEntries(o.store, run.id as ConversationId) : [];
		return {
			t: Date.now(),
			armd: { url: o.config.armdUrl, ...state, cams: feed.cams() },
			run,
			task: tasks.view(),
			voice: voice.status(),
			...(run ? happening(run, entries, o.config.decider.kind) : { actor: null, decision: null, llm: null, sam: null, feed: [] }),
		};
	};

	return async (req, res, url, send, body) => {
		const path = url.pathname;
		if (req.method === "GET" && path === "/") {
			send(200, readFileSync(PAGE), "text/html; charset=utf-8");
			return true;
		}
		const cam = /^\/api\/live\/(\w+)\.mjpg$/.exec(path)?.[1];
		if (req.method === "GET" && cam && (CAMS as readonly string[]).includes(cam)) {
			stream(req, res, feed, cam as Cam);
			return true;
		}
		if (req.method === "GET" && path === "/api/now") {
			// Several open pages share one read of the store.
			if (!cached || Date.now() - cached.at > 200) cached = { at: Date.now(), value: now() };
			send(200, await cached.value);
			return true;
		}
		if (req.method === "POST" && path === "/api/task") {
			const t = JSON.parse(await body()) as TaskAsk;
			const running = await liveRun(o.store);
			const armd = await feed.state();
			if (running) send(409, { error: `run #${running.id} is driving the arm: stop it first` });
			else if (armd.error) send(409, { error: `no arm: ${armd.error}` });
			else send(...tasks.start(t));
			return true;
		}
		if (req.method === "POST" && path === "/api/stop") {
			// One SIGINT, as one Ctrl-C: a second one quits the run without recording how it ended.
			const running = await liveRun(o.store);
			if (running) {
				process.kill(running.pid!, "SIGINT");
				send(200, { stopping: running.id });
			} else if (tasks.stop()) send(200, { stopping: "starting" });
			else send(409, { error: "nothing is running" });
			return true;
		}
		if (req.method === "GET" && path === "/api/voice") {
			voice.warm();
			send(200, voice.status());
			return true;
		}
		if (req.method === "POST" && path === "/api/voice") {
			const { pcm, language } = JSON.parse(await body()) as { pcm?: string; language?: string };
			if (typeof pcm !== "string" || !pcm) send(400, { error: "pcm: base64 of 16 kHz mono float32 samples" });
			else {
				const heard = await voice.transcribe(pcm, language).catch((e: Error) => ({ error: e.message }));
				send("error" in heard ? 503 : 200, heard);
			}
			return true;
		}
		return false;
	};
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export const alive = (pid: number | null | undefined): boolean => {
	if (!pid) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
};

export interface RunInfo {
	id: number;
	kind: RunState["kind"];
	goal: string;
	status: RunState["status"];
	decider: string;
	planner: string;
	startedAt: number;
	endedAt: number | null;
	summary: string | null;
	pid: number | null;
	/** Its process is still running (a run left "running" by a killed process is not live). */
	live: boolean;
}

/** The newest runs, newest first: a new run stops any unfinished one, so a live run is among these. */
async function newestRuns(store: Store, n = 4): Promise<RunInfo[]> {
	const root = await store.harness.root(ctx).catch(() => undefined);
	const index = root ? await store.harness.snapshot(RunIndex, root.id, ctx) : undefined;
	const out: RunInfo[] = [];
	for (const r of [...(index?.runs ?? [])].slice(-n).reverse()) {
		const run = await store.harness.snapshot(RunDoc, r.conversationId as ConversationId, ctx);
		if (!run) continue;
		const pid = (run.pid as number | null) ?? null;
		out.push({ id: r.conversationId, kind: run.kind, goal: run.goal, status: run.status, decider: run.decider, planner: run.planner, startedAt: run.startedAt, endedAt: run.endedAt, summary: run.summary, pid, live: run.status === "running" && alive(pid) });
	}
	return out;
}

/** The run whose process is driving the arm now, if any. */
export async function liveRun(store: Store): Promise<RunInfo | null> {
	return (await newestRuns(store)).find((r) => r.live) ?? null;
}

async function newestRun(store: Store): Promise<RunInfo | null> {
	const runs = await newestRuns(store);
	return runs.find((r) => r.live) ?? runs[0] ?? null;
}

async function recentEntries(store: Store, id: ConversationId): Promise<EntryRecord[]> {
	const conv = await store.harness.conversation(id, ctx);
	if (!conv) return [];
	const page = await conv.entries({ order: "descending" }, RECENT, undefined, ctx);
	return [...page.items].reverse();
}

// ---- The camera feed ----

interface Shot {
	at: number;
	frames: Partial<Record<Cam, Buffer>>;
	/** Why a camera has no frame (armd's word, or that armd is unreachable). */
	missing: Partial<Record<Cam, string>>;
}

/** One poll of armd's cameras and state, shared by every page; it stops when no page watches. */
function cameraFeed(arm: ArmClient) {
	const watchers = new Set<(s: Shot) => void>();
	let shot: Shot = { at: 0, frames: {}, missing: {} };
	let polling = false;
	const poll = async () => {
		if (polling) return;
		polling = true;
		while (watchers.size) {
			const t0 = Date.now();
			try {
				const real = await read();
				if (real.error) throw new Error(real.error);
				const look = await arm.frames(CAMS, FRAME_SIDE);
				const frames: Shot["frames"] = {};
				for (const [cam, f] of Object.entries(look.frames)) frames[cam as Cam] = Buffer.from(f.data_b64, "base64");
				shot = { at: Date.now(), frames, missing: look.missing };
			} catch (e) {
				shot = { at: Date.now(), frames: {}, missing: Object.fromEntries(CAMS.map((c) => [c, (e as Error).message])) };
			}
			for (const w of watchers) w(shot);
			await sleep(Object.keys(shot.frames).length ? FRAME_MS - (Date.now() - t0) : 1000);
		}
		polling = false;
	};
	let state: { at: number; value: Promise<{ state: ArmState | null; error: string | null }> } | undefined;
	/** The arm's state, only from an armd on the servo bus: a fake or simulated arm is no arm to this page. */
	function read() {
		if (!state || Date.now() - state.at > STATE_MS)
			state = {
				at: Date.now(),
				value: arm.state().then(
					(s) => (s.kind === "so101" ? { state: s, error: null } : { state: null, error: `armd is running a ${s.kind} arm, not the SO-101's servos: restart it without --${s.kind}` }),
					(e: Error) => ({ state: null, error: e.message }),
				),
			};
		return state.value;
	}
	return {
		watch(fn: (s: Shot) => void): () => void {
			watchers.add(fn);
			void poll();
			return () => void watchers.delete(fn);
		},
		/** Each camera: null when it gives frames, else why not; unknown until a page has watched. */
		cams: (): Partial<Record<Cam, string | null>> => (shot.at ? Object.fromEntries(CAMS.map((c) => [c, shot.frames[c] ? null : (shot.missing[c] ?? "no frame")])) : {}),
		state: read,
	};
}

const BOUNDARY = "valetframe";

/** One camera as MJPEG. Each frame is followed by the next boundary, so a browser shows it without waiting for the next. */
function stream(req: IncomingMessage, res: ServerResponse, feed: ReturnType<typeof cameraFeed>, cam: Cam): void {
	res.writeHead(200, { "Content-Type": `multipart/x-mixed-replace; boundary=${BOUNDARY}`, "Cache-Control": "no-store", Connection: "keep-alive" });
	res.write(`--${BOUNDARY}\r\n`);
	let last: Buffer | undefined;
	let backed = false;
	const stop = feed.watch((s) => {
		const jpg = s.frames[cam];
		if (!jpg || jpg === last || backed) return;
		last = jpg;
		const ok = res.write(Buffer.concat([Buffer.from(`Content-Type: image/jpeg\r\nContent-Length: ${jpg.length}\r\n\r\n`), jpg, Buffer.from(`\r\n--${BOUNDARY}\r\n`)]));
		// A slow page skips frames rather than queueing them.
		if (!ok) {
			backed = true;
			res.once("drain", () => (backed = false));
		}
	});
	req.on("close", stop);
}

// ---- What is happening in the run ----

type Kind = "llm" | "decider" | "skill" | "sam" | "arm" | "idle";

interface FeedItem {
	key: string;
	kind: Kind;
	who: string;
	text: string;
	sub?: string;
	ok?: boolean;
}

const cut = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s);
const r2 = (p: number) => Math.round(p * 100) / 100;
const str = (v: unknown) => (typeof v === "string" ? v : v == null ? "" : JSON.stringify(v));

/** A tool call of the planner in a few words. */
function callText(c: { name: string; arguments: unknown }): string {
	const a = (c.arguments ?? {}) as Record<string, unknown>;
	switch (c.name) {
		case "skill":
			return `${str(a.name)}${a.amount != null ? ` ${str(a.amount)}` : ""} · ${str(a.object)}${a.target ? ` → ${str(a.target)}` : ""}`;
		case "check":
			return `check “${str(a.question)}”`;
		case "locate":
			return `locate ${str(a.what)}`;
		case "grip":
			return `grip ${str(a.action)}`;
		case "done":
			return `done: ${str(a.summary)}`;
		case "move":
		case "move_to":
			return `${c.name} ${Object.entries(a)
				.map(([k, v]) => `${k.replace(/_(cm|deg)$/, "")} ${str(v)}`)
				.join(", ")}`;
		default:
			return c.name;
	}
}

/** The actor a planner tool call puts to work. */
function callActor(c: { name: string; arguments: unknown }, decider: string): { kind: Kind; who: string; text: string } {
	const a = (c.arguments ?? {}) as Record<string, unknown>;
	if (c.name === "skill") return { kind: "skill", who: str(a.name), text: `running ${callText(c)}` };
	if (c.name === "check") return { kind: "decider", who: decider, text: `asking: ${str(a.question)}` };
	if (c.name === "locate") return { kind: "sam", who: "SAM 3", text: `outlining “${str(a.what)}”` };
	if (c.name === "done") return { kind: "idle", who: "done", text: callText(c) };
	return { kind: "arm", who: "arm", text: callText(c) };
}

const shortModel = (spec: string) => spec.replace(/^agent:/, "").replace(/^[\w-]+\//, "");

/** The run's newest records read for the page: who acts now, the latest decision, the planner's words, SAM's boxes, a feed. */
function happening(run: RunInfo, entries: EntryRecord[], configured: string) {
	const agent = run.decider.startsWith("agent:");
	const planner = shortModel(agent ? run.decider : run.planner);
	// The decision model an agent's checks go to is not on the run: the configured one until its ticks name it.
	let decider = agent ? configured : run.decider;
	let decision: ReturnType<typeof decisionOf> | null = null;
	let llm: { key: string; who: string; text: string; calls: string[] } | null = null;
	let sam: (SamData & { key: string }) | null = null;
	let actor: { key: string; kind: Kind; who: string; text: string } | null = null;
	const feed: FeedItem[] = [];
	let stepN = 0;

	for (const e of entries) {
		const key = String(e.id);
		const d = e.data as Record<string, unknown> | undefined;
		if (e.kind === "valet.tick") {
			const t = d as TickData;
			decider = t.decider;
			decision = decisionOf(key, t);
			const top = decision.questions[0];
			const said = t.error
				? `failed: ${t.error}`
				: t.role === "step"
					? `chose ${str((t.reading as { action?: string } | null)?.action)}${top?.p != null ? ` (p ${r2(top.p)})` : ""}${t.step ? ` · ${t.step}` : ""}`
					: top?.kind === "bool"
						? `${cut(top.text, 90)} → yes ${r2(top.p ?? 0)}`
						: `${cut(top?.text ?? "", 70)} → ${top?.chosen ?? "?"}`;
			feed.push({ key, kind: "decider", who: t.decider, text: said, ...(t.error ? { ok: false } : {}) });
			if (t.role === "step") {
				stepN = t.tick ?? stepN;
				const chosen = str((t.reading as { action?: string } | null)?.action);
				actor = t.error ? { key, kind: "decider", who: t.decider, text: `the decision failed: ${t.error}` } : { key, kind: "skill", who: chosen, text: `running ${t.step ?? chosen}` };
			}
		} else if (e.kind === "valet.turn") {
			const t = d as TurnData;
			llm = { key, who: shortModel(t.model), text: t.thought, calls: t.calls.map(callText) };
			feed.push({ key, kind: "llm", who: shortModel(t.model), text: t.thought || "(no words)", sub: t.calls.map(callText).join(" · ") });
			const first = t.calls[0];
			actor = first ? { key, ...callActor(first, decider) } : { key, kind: "llm", who: planner, text: "thinking" };
		} else if (e.kind === "valet.step") {
			const s = d as StepData;
			if (s.skill.startsWith("agent:")) {
				const line = s.why.split(" | ")[0] ?? s.why;
				if (s.skill !== "agent:look") feed.push({ key, kind: s.skill === "agent:skill" ? "skill" : s.skill === "agent:check" ? "decider" : s.skill === "agent:locate" ? "sam" : "arm", who: s.skill.slice(6), text: line, ok: s.ok });
				actor = { key, kind: "llm", who: planner, text: "looking at the picture and deciding the next step" };
			} else if (s.skill.startsWith("claude:")) {
				feed.push({ key, kind: "llm", who: planner, text: `${s.skill.slice(7)}: ${s.why}`, ok: s.ok });
				actor = { key, kind: "decider", who: decider, text: `choosing step ${s.step + 1}` };
			} else {
				feed.push({ key, kind: "skill", who: s.skill, text: `${s.skill}${s.amount != null ? ` ${s.amount} ${s.unit ?? ""}` : ""}: ${s.why}`, ok: s.ok });
				stepN = s.step;
				actor = run.kind === "do" ? { key, kind: "decider", who: decider, text: `choosing step ${s.step + 1}` } : null;
			}
		} else if (e.kind === "valet.sam") {
			const s = d as SamData;
			sam = { key, ...s };
			feed.push({ key, kind: "sam", who: "SAM 3", text: s.found.length ? `outlined ${s.found.map((f) => `${f.n != null ? `${f.n} ` : ""}${f.prompt} ${r2(f.score)}`).join(", ")}` : `found nothing for ${s.prompts.join(", ")}`, ok: s.found.length > 0 });
		} else if (e.kind === "valet.motion") {
			const m = d as { error?: string | null; task?: string };
			if (m.error) feed.push({ key, kind: "arm", who: "armd", text: m.error, ok: false });
		} else if (e.kind === "pi.user" && !agent) {
			actor = { key, kind: "llm", who: planner, text: `checking step ${stepN} from the pictures` };
		} else if (e.kind === "pi.assistant") {
			const msg = e.model?.[0] as { content?: { type: string; name?: string; text?: string; arguments?: unknown }[] } | undefined;
			const text = (msg?.content ?? []).filter((c) => c.type === "text").map((c) => c.text ?? "").join(" ").trim();
			const calls = (msg?.content ?? []).filter((c) => c.type === "toolCall").map((c) => c.name ?? "");
			if (text || calls.length) {
				llm = { key, who: planner, text, calls };
				feed.push({ key, kind: "llm", who: planner, text: text || "(no words)", sub: calls.join(" · ") });
			}
		}
	}
	if (!run.live) actor = { key: `end${run.id}`, kind: "idle", who: run.status, text: run.summary ?? run.status };
	else if (!actor) actor = agent ? { key: `start${run.id}`, kind: "llm", who: planner, text: "reading the picture and planning" } : { key: `start${run.id}`, kind: "arm", who: "armd", text: "holding the arm and taking the first look" };
	return { actor, decision, llm, sam, feed: feed.slice(-FEED).map((f) => ({ ...f, text: cut(f.text, 400) })) };
}

interface QuestionView {
	id: string;
	kind: "choice" | "bool" | "score";
	text: string;
	/** choice: the likeliest options, most likely first. */
	options?: { name: string; p: number }[];
	chosen?: string;
	/** choice: the chosen option's probability; bool: the probability of yes; score: the score. */
	p?: number;
}

/** A decision as the page draws it: each question, and what the decider answered. */
function decisionOf(key: string, t: TickData) {
	const questions = (t.questions ?? {}) as unknown as Record<string, Question>;
	const answers = (t.answers ?? {}) as unknown as Record<string, Answer>;
	const chosen = (t.reading as { action?: string } | null)?.action;
	// A step asks the skill choice and every offered skill's amount; the chosen one's amount is in t.step.
	const ids = t.role === "step" && questions[CHOICE_ID] ? [CHOICE_ID] : Object.keys(questions);
	const views: QuestionView[] = ids.map((id) => {
		const q = questions[id]!;
		const a = answers[id];
		const text = t.role === "step" && id === CHOICE_ID ? "Which skill next?" : q.instructions;
		if (a?.type === "choice") {
			const options = Object.entries(a.probabilities)
				.sort((x, y) => y[1] - x[1])
				.slice(0, 5)
				.map(([name, p]) => ({ name, p: r2(p) }));
			const pick = chosen && a.probabilities[chosen] !== undefined ? chosen : a.choice;
			return { id, kind: "choice", text, options, chosen: pick, p: r2(a.probabilities[pick] ?? a.confidence) };
		}
		if (a?.type === "bool") return { id, kind: "bool", text, p: r2(a.probability) };
		if (a?.type === "score") return { id, kind: "score", text, p: r2(a.score) };
		return { id, kind: q.type, text };
	});
	return { key, t: t.t, role: t.role, decider: t.decider, ms: t.ms.model, error: t.error, step: t.step, frame: t.frames[0]?.sha256 ?? null, questions: views };
}

// ---- Starting a task ----

interface TaskAsk {
	text?: string;
	/** agent: a vision-language model plans and calls skills (`valet agent`); do: Jev picks every step (`valet do`). */
	mode?: "agent" | "do";
	/** With do: the object, and where to set it. */
	what?: string;
	to?: string;
}

/** The task this page started last, as a child `valet agent` or `valet do`, and what it printed. */
function taskRunner(config: Config) {
	let task: { text: string; mode: string; startedAt: number; child: ChildProcess; out: string[]; exit: { code: number | null; signal: string | null } | null } | null = null;
	return {
		view() {
			if (!task) return null;
			// `valet` exits 1 also when a run ends undone; only a "valet: " line says it could not run.
			const error = task.exit ? ([...task.out].reverse().find((l) => l.startsWith("valet: ")) ?? null) : null;
			return { text: task.text, mode: task.mode, startedAt: task.startedAt, running: !task.exit, exit: task.exit, error, out: task.out.slice(-6) };
		},
		start(t: TaskAsk): [number, unknown] {
			const text = (t.text ?? "").trim();
			if (!text || text.length > 500) return [400, { error: "text: the task, 1 to 500 characters" }];
			if (task && !task.exit) return [409, { error: "the last task is still starting" }];
			const mode = t.mode === "do" ? "do" : "agent";
			const what = (t.what ?? "").trim();
			if (mode === "do" && !what) return [400, { error: "Jev needs the object to pick up" }];
			const args = mode === "agent" ? ["agent", text] : ["do", text, "--what", what, ...(t.to?.trim() ? ["--to", t.to.trim()] : [])];
			args.push(...(config.file ? ["--config", config.file] : []), "--runs", config.runsDir, "--armd", config.armdUrl, "--decider", config.decider.kind, ...(config.decider.kind === "chat" ? ["--chat", config.decider.chat] : []));
			const child = spawn(process.execPath, [CLI, ...args], { cwd: process.cwd(), env: process.env, stdio: ["ignore", "pipe", "pipe"] });
			const mine = { text, mode, startedAt: Date.now(), child, out: [] as string[], exit: null as { code: number | null; signal: string | null } | null };
			for (const s of [child.stdout, child.stderr]) createInterface({ input: s }).on("line", (l) => void (mine.out.push(l), mine.out.length > 200 && mine.out.shift()));
			child.on("exit", (code, signal) => void (mine.exit = { code, signal }));
			child.on("error", (e) => void (mine.out.push(`valet: ${e.message}`), (mine.exit ??= { code: 1, signal: null })));
			task = mine;
			return [200, { started: child.pid }];
		},
		/** Stops the task's process before its run is recorded; true when there was one. */
		stop(): boolean {
			if (!task || task.exit) return false;
			task.child.kill("SIGINT");
			return true;
		},
	};
}

// ---- Voice ----

const VOICE_TIMEOUT_MS = 20_000;

/** Whistle in its own process (voice/whistle.py), started on first use and kept. */
function whistle() {
	const python = `${VOICE}.venv/bin/python`;
	let proc: ChildProcess | null = null;
	let ready: Promise<void> | null = null;
	let up = false;
	let error: string | null = null;
	const log: string[] = [];
	const waiting = new Map<number, (r: { text?: string; ms?: number; error?: string }) => void>();
	let next = 1;

	const start = (): Promise<void> => {
		if (ready) return ready;
		if (!existsSync(python)) {
			error = "no voice venv: run `cd voice && uv sync`";
			return Promise.reject(new Error(error));
		}
		const p = spawn(python, ["-I", `${VOICE}whistle.py`], { stdio: ["pipe", "pipe", "pipe"], env: { ...process.env, CACTUS_TELEMETRY: "0" } });
		proc = p;
		ready = new Promise<void>((resolve, reject) => {
			createInterface({ input: p.stderr! }).on("line", (l) => void (log.push(l), log.length > 20 && log.shift()));
			createInterface({ input: p.stdout! }).on("line", (line) => {
				let m: { ready?: boolean; id?: number | null; text?: string; ms?: number; error?: string };
				try {
					m = JSON.parse(line);
				} catch {
					return;
				}
				if (m.ready) {
					up = true;
					error = null;
					return resolve();
				}
				if (m.id == null) {
					if (m.error) error = m.error;
					return;
				}
				waiting.get(m.id)?.(m);
				waiting.delete(m.id);
			});
			p.on("exit", (code) => {
				error ??= `Whistle exited (${code})${log.length ? `: ${log.at(-1)}` : ""}`;
				up = false;
				proc = null;
				ready = null;
				for (const w of waiting.values()) w({ error: error! });
				waiting.clear();
				reject(new Error(error));
			});
		});
		ready.catch(() => undefined);
		return ready;
	};

	return {
		status: () => ({ ready: up, loading: Boolean(ready) && !up, error: up ? null : error }),
		warm: () => void start().catch(() => undefined),
		async transcribe(pcm: string, language?: string): Promise<{ text: string; ms: number }> {
			await start();
			const id = next++;
			const answer = new Promise<{ text?: string; ms?: number; error?: string }>((resolve) => {
				waiting.set(id, resolve);
				setTimeout(() => waiting.delete(id) && resolve({ error: "Whistle took too long" }), VOICE_TIMEOUT_MS);
			});
			proc!.stdin!.write(JSON.stringify({ id, pcm, ...(language ? { language } : {}) }) + "\n");
			const r = await answer;
			if (r.error !== undefined) throw new Error(r.error);
			return { text: r.text ?? "", ms: r.ms ?? 0 };
		},
	};
}
