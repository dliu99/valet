import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { join } from "node:path";
import type { ConversationId } from "@earendil-works/pi-durable";
<<<<<<< HEAD
import { armClient, type ArmState } from "./arm.ts";
import { DECIDER_KINDS, type Config, type DeciderKind } from "./config.ts";
import { makeDecider, type DecisionModel, type Exchange } from "./decision.ts";
import { ctx, fileSink, recorded, recordedDecisions, Recorder, requestOf, RunDoc, RunIndex, runEntries, type Store } from "./record.ts";
import { GATE } from "./director.ts";
=======
import { armClient, type ArmClient, type ArmState, type Motion } from "./arm.ts";
import { DECIDER_KINDS, type Config, type DeciderKind } from "./config.ts";
import type { ChatModels } from "./models.ts";
import { makeDecider, type DecisionModel, type DecisionRequest, type Exchange, type ImageName } from "./decision.ts";
import { ctx, fileSink, recorded, Recorder, RunDoc, RunIndex, runEntries, TickEntry, type Store, type TickData } from "./record.ts";
import { readCalibration, SKILL_MARGIN, SKILL_SURE } from "./director.ts";
>>>>>>> origin/main
import { CLAIMS, ON_DISAGREE } from "./overseer.ts";
import { CHOICE_TARGET, DEFAULT_CHOICE, readPromptsFile } from "./prompts.ts";
import type { Skill } from "./skills.ts";

const PAGE = new URL("../ui/index.html", import.meta.url);
const SKILLS_FILE = new URL("./skills.ts", import.meta.url);
/** Page loads within this long of the last live frame share it, so several open tabs ask armd for one frame. */
const LIVE_FRAME_REUSE_MS = 250;
const LIVE_MAX_SIDE = 960;

export interface UIOptions {
	store: Store;
	config: Config;
	chat: ChatModels;
	port: number;
}

export async function serveUI(opts: UIOptions): Promise<Server> {
	const { store, config } = opts;
	const frames = new Recorder(store.framesDir, fileSink(join(store.runsDir, "reask.jsonl")));
	const live = liveArm(config.armdUrl);
	const teach = teacher(live.arm, join(store.runsDir, "teach"));
	const library = skillLibrary();
	const deciders = new Map<DeciderKind, Promise<DecisionModel>>();
	const decider = (kind: DeciderKind) => {
		if (!deciders.has(kind)) deciders.set(kind, makeDecider(kind, { config, chat: opts.chat }));
		return deciders.get(kind)!;
	};

	const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "[::1]"]);
	const server = createServer(async (req, res) => {
		const send = (status: number, body: unknown, type = "application/json", cache = "no-store") => {
			res.writeHead(status, { "Content-Type": type, "Cache-Control": cache });
			res.end(type === "application/json" ? JSON.stringify(body) : (body as Buffer));
		};
		try {
			const host = (req.headers.host ?? "").replace(/:\d+$/, "");
			if (!LOOPBACK_HOSTS.has(host)) return send(403, { error: `Host ${JSON.stringify(host)} is not loopback` });
			if (req.method === "POST" && !(req.headers["content-type"] ?? "").startsWith("application/json")) return send(415, { error: "POST bodies are application/json" });
			const url = new URL(req.url ?? "/", "http://localhost");
			const parts = url.pathname.split("/").filter(Boolean);
			if (req.method === "GET" && url.pathname === "/") return send(200, readFileSync(PAGE), "text/html; charset=utf-8");
			if (req.method === "GET" && parts[0] === "frames" && /^[0-9a-f]{64}\.jpg$/.test(parts[1] ?? "")) {
				const file = join(store.framesDir, parts[1]!);
				return existsSync(file) ? send(200, readFileSync(file), "image/jpeg", "max-age=31536000, immutable") : send(404, { error: "no such frame" });
			}
<<<<<<< HEAD
			if (req.method === "GET" && url.pathname === "/api/config") return send(200, { deciders: DECIDER_KINDS, decider: config.decider.kind, armd: config.armdUrl, ...GATE, ...config.decider.gate, locateMin: LOCATE_MIN_CONFIDENCE, claims: CLAIMS, onDisagree: ON_DISAGREE });
=======
			if (req.method === "GET" && url.pathname === "/api/config") return send(200, { deciders: DECIDER_KINDS, decider: config.decider.kind, armd: config.armdUrl, sure: SKILL_SURE, margin: SKILL_MARGIN, calibration: calibrationNow(store.runsDir), claims: CLAIMS, onDisagree: ON_DISAGREE });
>>>>>>> origin/main
			if (req.method === "GET" && url.pathname === "/api/skills") return send(200, { ...(await library()), prompts: promptsNow(store.runsDir), defaults: { [CHOICE_TARGET]: DEFAULT_CHOICE } });
			if (req.method === "GET" && url.pathname === "/api/live") {
				const state = await live.state().catch((e: Error) => e);
				return send(200, state instanceof Error ? { armd: live.url, error: state.message } : { armd: live.url, state });
			}
			if (req.method === "GET" && url.pathname === "/api/live/wrist.jpg") {
				const frame = await live.wrist().catch((e: Error) => e);
				return frame instanceof Error ? send(502, { error: frame.message }) : send(200, frame, "image/jpeg");
			}
			if (req.method === "GET" && url.pathname === "/api/runs") return send(200, await listRuns(store));
			if (req.method === "POST" && url.pathname === "/api/arm") {
				const body = JSON.parse(await readBody(req)) as ArmCommand;
				// Torque off is the page's emergency stop, so it is never refused; anything that moves waits for the run to end.
				const running = body.do === "relax" ? null : await runningRun(store);
				if (running) return send(409, { error: `run #${running.id} is driving the arm: stop it first` });
				return send(200, await command(live.arm, body));
			}
			if (req.method === "POST" && url.pathname === "/api/teleop") {
				// Sent about ten times a second while a move key or button is held: cm/s at the jaw tips, °/s for tilt and joints.
				const v = JSON.parse(await readBody(req)) as Record<string, number>;
				const running = Object.values(v).some(Boolean) ? await runningRun(store) : null;
				if (running) return send(409, { error: `run #${running.id} is driving the arm: stop it first` });
				const out: Record<string, number> = {};
				for (const [k, x] of Object.entries(v)) {
					const n = Number(x) || 0;
					if (TELEOP_TIP.includes(k)) out[`${k}_m_s`] = Math.max(-TELEOP_MAX_CM_S, Math.min(TELEOP_MAX_CM_S, n)) / 100;
					else if (TELEOP_TURN.includes(k)) out[`${k}_deg_s`] = n;
				}
				return send(200, await live.arm.teleop(out));
			}
			if (req.method === "POST" && parts[0] === "api" && parts[1] === "runs" && parts[3] === "stop") {
				const run = (await listRuns(store)).runs.find((r) => r.id === Number(parts[2]));
				if (!run || run.status !== "running" || !alive(run.pid)) return send(409, { error: "that run is not running in a process here" });
				process.kill(run.pid!, "SIGINT");
				return send(200, { stopping: run.id });
			}
			if (req.method === "GET" && url.pathname === "/api/teach") return send(200, teach.status());
			if (req.method === "POST" && url.pathname === "/api/teach") {
				const body = JSON.parse(await readBody(req)) as { do: "start" | "stop" };
				return send(200, body.do === "start" ? teach.start() : teach.stop());
			}
			if (req.method === "GET" && parts[0] === "api" && parts[1] === "runs" && parts[2]) return send(200, await runDetail(store, frames, Number(parts[2]) as ConversationId));
			if (req.method === "POST" && url.pathname === "/api/reask") {
<<<<<<< HEAD
				const body = JSON.parse(await readBody(req)) as { run: number; entry: string; decider: DeciderKind };
				if (!DECIDER_KINDS.includes(body.decider)) return send(400, { error: `decider: one of ${DECIDER_KINDS.join(", ")}` });
				const model = await decider(body.decider);
				const t = (await recordedDecisions(store, body.run as ConversationId)).find((x) => x.entry === String(body.entry));
				if (!t) return send(404, { error: "no such decision" });
				const box = { exchange: undefined as Exchange | undefined };
				const t0 = performance.now();
				const answers = await recorded(model, frames).decide(requestOf(t, frames), { role: "replay", task: t.task ?? "replay", tick: t.tick ?? 0, facts: { arm: t.arm as unknown as ArmState, recent: [] }, exchange: (e) => (box.exchange = e) });
				return send(200, { decider: model.id, answers, ms: Math.round(performance.now() - t0), usage: box.exchange?.usage ?? null, wire: { request: frames.redact(box.exchange?.request), response: frames.redact(box.exchange?.response) } });
=======
				const body = JSON.parse(await readBody(req)) as { run: number; entry: string; state?: DecisionRequest["state"]; questions?: DecisionRequest["questions"]; decider: DeciderKind };
				if (!DECIDER_KINDS.includes(body.decider)) return send(400, { error: `decider: one of ${DECIDER_KINDS.join(", ")}` });
				const tick = await findTick(store, body.run as ConversationId, body.entry);
				if (!tick) return send(404, { error: "no such tick" });
				const images: DecisionRequest["images"] = {};
				for (const f of tick.frames) {
					const frame = frames.loadFrame(f.sha256, f.cam, f);
					if (!frame) return send(404, { error: `frame ${f.sha256} is not in ${store.framesDir}` });
					images[f.cam as ImageName] = frame;
				}
				const request: DecisionRequest = { state: body.state ?? (tick.state as DecisionRequest["state"]), images, questions: body.questions ?? (tick.questions as unknown as DecisionRequest["questions"]) };
				const model = recorded(await decider(body.decider), frames);
				let exchange: Exchange | undefined;
				const answers = await model.decide(request, { role: "replay", task: `reask:${body.run}:${tick.task}`, ...(tick.tick !== null ? { tick: tick.tick } : {}), exchange: (e) => (exchange = e) });
				return send(200, { decider: model.id, answers, questions: request.questions, wire: { request: frames.redact(exchange?.request), response: frames.redact(exchange?.response) } });
>>>>>>> origin/main
			}
			send(404, { error: "not found" });
		} catch (e) {
			send(500, { error: (e as Error).message });
		}
	});
	return new Promise((resolve, reject) => {
		server.once("error", reject);
		server.listen(opts.port, "127.0.0.1", () => resolve(server));
	});
}

type ArmCommand = { do: "hold" | "relax" | "open" | "close" | "park" };

/** Where Park takes the jaws: centred, pulled in and up, clear of anything on the desk. */
const PARK: Motion = { kind: "to", pan_deg: 0, reach_m: 0.16, height_m: 0.14, pitch_deg: 50 };
const TELEOP_MAX_CM_S = 20;
const TELEOP_TIP = ["side", "reach", "height"];
/** Tilt and roll of the jaws, and each joint by name: armd caps them at 90°/s. */
const TELEOP_TURN = ["pitch", "roll", "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"];

/** One button or key on the page that acts once: torque on or off, the jaws, or Park. Moving the jaw tips is /api/teleop. */
async function command(arm: ArmClient, c: ArmCommand): Promise<{ state: ArmState; note?: string }> {
	if (c.do === "hold") return { state: await arm.hold() };
	if (c.do === "relax") return { state: await arm.relax() };
	const act = async (m: Motion) => {
		const r = await arm.act(m);
		if (!r.ok) throw new Error(r.refused ?? r.stopped ?? "the move did not finish");
		return { state: r.after };
	};
	if (c.do === "open" || c.do === "close") return act({ kind: "grip", to: c.do, ...(c.do === "open" ? { pct: 85 } : {}) });
	if (c.do === "park") return act(PARK);
	throw new Error(`unknown arm command ${JSON.stringify(c)}`);
}

const alive = (pid: number | null | undefined): boolean => {
	if (!pid) return false;
	try {
		process.kill(pid, 0);
		return true;
	} catch {
		return false;
	}
};

/** The run whose process is still driving the arm, if any (a run left "running" by a killed process does not count). */
async function runningRun(store: Store) {
	return (await listRuns(store)).runs.find((r) => r.status === "running" && alive(r.pid)) ?? null;
}

const TEACH_STATE_MS = 200;
const TEACH_FRAME_MS = 1000;

/**
 * Records the arm while a person moves it by hand (torque off): its state five times a second to states.jsonl and
 * the upright wrist frame once a second to frames/, under runs/teach/<time>/, to learn poses and pictures from.
 */
function teacher(arm: ArmClient, root: string) {
	let on: { dir: string; since: number; states: number; frames: number; timer: NodeJS.Timeout; lastFrame: number; busy: boolean; error: string | null } | null = null;
	let last: { dir: string; since: number; until: number; states: number; frames: number } | null = null;
	const tick = async () => {
		if (!on || on.busy) return;
		const r = on;
		r.busy = true;
		try {
			const s = await arm.state();
			const row: Record<string, unknown> = { t: s.t, joints: s.joints, pan_deg: s.pan_deg, reach_m: s.reach_m, height_m: s.height_m, pitch_deg: s.pitch_deg, roll_deg: s.roll_deg, gripper_pct: s.gripper_pct, torque: s.torque };
			if (Date.now() - r.lastFrame >= TEACH_FRAME_MS) {
				r.lastFrame = Date.now();
				const f = (await arm.frames(["wrist"])).frames.wrist;
				if (f) {
					const name = `${Math.round(s.t * 1000)}.jpg`;
					writeFileSync(join(r.dir, "frames", name), Buffer.from(f.data_b64, "base64"));
					row.frame = name;
					r.frames++;
				}
			}
			appendFileSync(join(r.dir, "states.jsonl"), JSON.stringify(row) + "\n");
			r.states++;
			r.error = null;
		} catch (e) {
			r.error = (e as Error).message;
		} finally {
			r.busy = false;
		}
	};
	const view = () => (on ? { recording: true, dir: on.dir, since: on.since, states: on.states, frames: on.frames, error: on.error } : { recording: false, last });
	return {
		status: view,
		start() {
			if (on) return view();
			const d = new Date(), two = (n: number) => String(n).padStart(2, "0");
			const stamp = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}`;
			const dir = join(root, stamp);
			mkdirSync(join(dir, "frames"), { recursive: true });
			on = { dir, since: Date.now(), states: 0, frames: 0, lastFrame: 0, busy: false, error: null, timer: setInterval(() => void tick(), TEACH_STATE_MS) };
			return view();
		},
		stop() {
			if (on) {
				clearInterval(on.timer);
				last = { dir: on.dir, since: on.since, until: Date.now(), states: on.states, frames: on.frames };
				on = null;
			}
			return view();
		},
	};
}

/** armd as the page sees it: the arm's state and the newest wrist frame; `arm` for the page's buttons. */
function liveArm(url: string) {
	const arm = armClient(url, 2500);
	let last: { at: number; bytes: Promise<Buffer> } | undefined;
	return {
		url,
		arm: armClient(url, 30_000),
		state: () => arm.state(),
		wrist(): Promise<Buffer> {
			if (!last || Date.now() - last.at > LIVE_FRAME_REUSE_MS) {
				const bytes = arm.frames(["wrist"], LIVE_MAX_SIDE).then((look) => {
					if (!look.frames.wrist) throw new Error(`no wrist frame (${look.missing.wrist ?? "missing"})`);
					return Buffer.from(look.frames.wrist.data_b64, "base64");
				});
				const mine = { at: Date.now(), bytes };
				last = mine;
				bytes.catch(() => {
					if (last === mine) last = undefined;
				});
			}
			return last.bytes;
		},
	};
}

interface LibrarySkill {
	name: string;
	says: string;
	amount: { says: string; unit: string; levels: number[] } | null;
	/** The body of the skill's `ready`, in terms of the facts; null when it is always offered. */
	ready: string | null;
}

/** The skill library as brain/skills.ts has it now, re-read when the file changes, so the page shows cards being edited. */
function skillLibrary() {
	let loaded: { mtime: number; skills: LibrarySkill[]; error: string | null } | undefined;
	return async () => {
		const mtime = statSync(SKILLS_FILE).mtimeMs;
		if (loaded?.mtime !== mtime) {
			try {
				const { SKILLS } = (await import(`${SKILLS_FILE.href}?v=${mtime}`)) as { SKILLS: readonly Skill[] };
				loaded = { mtime, skills: SKILLS.map(describeSkill), error: null };
			} catch (e) {
				loaded = { mtime, skills: loaded?.skills ?? [], error: `brain/skills.ts did not load: ${(e as Error).message}` };
			}
		}
		return { file: "brain/skills.ts", ...loaded };
	};
}

function describeSkill(k: Skill): LibrarySkill {
	return { name: k.name, says: k.says, amount: k.amount ? { says: k.amount.says, unit: k.amount.unit, levels: [...k.amount.levels] } : null, ready: k.ready ? precondition(k.ready) : null };
}

/** `(f) => f.object_held && !f.at_set_down_height` reads as `object_held && !at_set_down_height`. */
function precondition(ready: NonNullable<Skill["ready"]>): string {
	const src = ready.toString();
	const arrow = /^\(?\s*(\w+)\s*\)?\s*=>\s*([\s\S]*)$/.exec(src);
	return arrow ? arrow[2]!.replace(new RegExp(`\\b${arrow[1]}\\.`, "g"), "").trim() : src;
}

/** The words the deciders read (brain/prompts.ts): shared, and per decider id; or why they could not be read. */
function promptsNow(runsDir: string) {
	const file = join(runsDir, "prompts.json");
	try {
		return { file, ...readPromptsFile(runsDir) };
	} catch (e) {
		return { file, texts: {}, history: [], deciders: {}, error: `${file} did not parse: ${(e as Error).message}` };
	}
}

/** Each decider's thresholds (runs/calibration.json); empty when there are none or they do not parse. */
function calibrationNow(runsDir: string) {
	try {
		return readCalibration(runsDir);
	} catch {
		return {};
	}
}

async function listRuns(store: Store) {
	const root = await store.harness.root(ctx).catch(() => undefined);
	const index = root ? await store.harness.snapshot(RunIndex, root.id, ctx) : undefined;
	const runs = [];
	for (const r of [...(index?.runs ?? [])].reverse()) {
		const run = await store.harness.snapshot(RunDoc, r.conversationId as ConversationId, ctx);
		if (run) runs.push({ id: r.conversationId as number, kind: run.kind, goal: run.goal, status: run.status, startedAt: run.startedAt, endedAt: run.endedAt, planner: run.planner, decider: run.decider, summary: run.summary, pid: (run.pid as number | null) ?? null, live: run.status === "running" && alive(run.pid as number | null) });
	}
	return { runs };
}

async function runDetail(store: Store, frames: Recorder, id: ConversationId) {
	const run = await store.harness.snapshot(RunDoc, id, ctx);
	if (!run) return { error: "no such run" };
	const entries = (await runEntries(store, id)).map((e) => ({ id: String(e.id), kind: e.kind, data: e.data, model: e.model ? frames.redact(e.model) : undefined }));
	return { id, run, entries };
}

function readBody(req: IncomingMessage): Promise<string> {
	return new Promise((resolve, reject) => {
		let data = "";
		req.on("data", (c) => (data += c));
		req.on("end", () => resolve(data || "{}"));
		req.on("error", reject);
	});
}
