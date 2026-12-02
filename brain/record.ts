import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ArmState, Frame, Motion } from "./arm.ts";
import type { Answers, DecideCtx, DecisionModel, DecisionRequest, Exchange, ImageName, Json, JsonObject } from "./decision.ts";

export interface FrameRef {
	[key: string]: Json;
	cam: ImageName;
	sha256: string;
	width: number;
	height: number;
}

export interface TickData {
	[key: string]: Json;
	task: string | null;
	tick: number | null;
	role: DecideCtx["role"];
	decider: string;
	t: number;
	arm: Json;
	recent: Json;
	state: Json;
	questions: Json;
	frames: FrameRef[];
	wire: { request: Json; response: Json };
	answers: Json;
	reading: Json;
	motion: Json;
	step: string | null;
	ms: { frames: number | null; model: number };
	usage: Json;
	error: string | null;
}

export interface MotionData {
	[key: string]: Json;
	task: string;
	tick: number;
	motion: Json;
	result: Json;
	error: string | null;
	ms: number;
}

/** One step toward a goal (brain/director.ts): the skill the decider chose, or done, stuck or unsure, and what came of it. */
export interface StepData {
	[key: string]: Json;
	task: string;
	step: number;
	goal: string;
	what: string;
	skill: string;
	amount: number | null;
	unit: string | null;
	/** The decider's probability for the choice; null when a person ran the skill directly. */
	p: number | null;
	ok: boolean;
	why: string;
	result: Json;
	log: string[];
	held: Json;
	ms: number;
}

/** One checkpoint put to the judge (brain/overseer.ts): what it was sent, its exact exchange, and its verdict. */
export interface JudgeData {
	[key: string]: Json;
	checkpoint: string;
	n: number;
	model: string;
	sent: JsonObject;
	frames: string[];
	wire: { request: Json; response: Json };
	usage: Json;
	verdict: Json;
	ms: number;
	error: string | null;
}

export const TickEntry = { kind: "valet.tick" } as const;
export const MotionEntry = { kind: "valet.motion" } as const;
export const StepEntry = { kind: "valet.step" } as const;
export const JudgeEntry = { kind: "valet.judge" } as const;

export type RunId = number;
export type RunKind = "do" | "skill" | "replay";
export type RunStatus = "running" | "done" | "stopped" | "failed";

export interface RunState {
	[key: string]: Json;
	kind: RunKind;
	goal: string;
	startedAt: number;
	endedAt: number | null;
	status: RunStatus;
	summary: string | null;
	/** The judge asked at a `do` run's checkpoints, or "none". */
	overseer: string;
	decider: string;
	/** The judge's verdicts at the checkpoints of a `do` run. */
	checkpoints: Json[];
	/** How sure a `do` choice had to be to run; null on runs from before it was recorded (they used 0.25 and 0.05). */
	gate: { sure: number; margin: number } | null;
}

export interface Entry {
	id: number;
	kind: string;
	t: number;
	data: JsonObject;
}

/** runs/valet.db: a row per run (its RunState as JSON) and a row per entry (a tick, step, motion, judge call, ...). */
export interface Store {
	db: DatabaseSync;
	runsDir: string;
	framesDir: string;
	close(): Promise<void>;
}

const DB_FILE = "valet.db";
/** The store before runs/valet.db, kept by pi-durable; imported once, then left alone. */
const LEGACY_FILE = "valet.sqlite";
/** pi-durable keeps document kinds as JSON strings. */
const LEGACY_RUN_KIND = JSON.stringify("valet.run");

export async function openStore(runsDir: string): Promise<Store> {
	const framesDir = join(runsDir, "frames");
	mkdirSync(framesDir, { recursive: true });
	const file = join(runsDir, DB_FILE);
	const fresh = !existsSync(file);
	const db = new DatabaseSync(file);
	db.exec(`PRAGMA journal_mode = WAL;
		PRAGMA busy_timeout = 5000;
		CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, started_at INTEGER NOT NULL, doc TEXT NOT NULL);
		CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, run INTEGER NOT NULL, kind TEXT NOT NULL, t INTEGER NOT NULL, data TEXT NOT NULL);
		CREATE INDEX IF NOT EXISTS entries_by_run ON entries (run, id);`);
	const legacy = join(runsDir, LEGACY_FILE);
	if (fresh && existsSync(legacy)) console.error(`imported ${importLegacy(db, legacy)} runs from ${legacy} into ${file}`);
	return { db, runsDir, framesDir, close: async () => db.close() };
}

/**
 * Copies each run's RunDoc and its entries, keeping run ids; overseer conversation turns keep their pi.* kinds. A RunDoc
 * kept only its latest revision, always a whole document (history "latest", a checkpoint on every change).
 */
function importLegacy(db: DatabaseSync, file: string): number {
	const old = new DatabaseSync(file, { readOnly: true });
	try {
		const runs = old
			.prepare(
				`SELECT d.owner_id AS id, r.content AS doc FROM documents d JOIN document_revisions r ON r.document_id = d.id
				WHERE d.kind = ? AND r.kind = 'base' AND r.seq = (SELECT max(seq) FROM document_revisions WHERE document_id = d.id) ORDER BY d.owner_id`,
			)
			.all(LEGACY_RUN_KIND) as { id: number; doc: string }[];
		const entries = old.prepare("SELECT record FROM entries WHERE conversation_id = ? ORDER BY id");
		const addRun = db.prepare("INSERT INTO runs (id, started_at, doc) VALUES (?, ?, ?)");
		const addEntry = db.prepare("INSERT INTO entries (run, kind, t, data) VALUES (?, ?, ?, ?)");
		db.exec("BEGIN");
		for (const r of runs) {
			const { planner, tasks: _tasks, programs: _programs, ...doc } = JSON.parse(r.doc);
			addRun.run(r.id, doc.startedAt ?? 0, JSON.stringify({ ...doc, overseer: planner ?? "none", checkpoints: doc.checkpoints ?? [], gate: doc.gate ?? null }));
			let t = doc.startedAt ?? 0;
			for (const e of entries.all(r.id) as { record: string }[]) {
				const rec = JSON.parse(e.record) as { kind: string; data?: JsonObject; model?: Json };
				t = typeof rec.data?.t === "number" ? rec.data.t : t;
				addEntry.run(r.id, rec.kind, t, JSON.stringify(rec.data ?? { model: rec.model ?? null }));
			}
		}
		db.exec("COMMIT");
		return runs.length;
	} catch (e) {
		if (db.isTransaction) db.exec("ROLLBACK");
		throw e;
	} finally {
		old.close();
	}
}

export async function startRun(store: Store, init: Pick<RunState, "kind" | "goal" | "decider"> & Partial<Pick<RunState, "overseer" | "gate">>): Promise<RunId> {
	const startedAt = Date.now();
	const doc: RunState = { kind: init.kind, goal: init.goal, startedAt, endedAt: null, status: "running", summary: null, overseer: init.overseer ?? "none", decider: init.decider, checkpoints: [], gate: init.gate ?? null };
	return Number(store.db.prepare("INSERT INTO runs (started_at, doc) VALUES (?, ?)").run(startedAt, JSON.stringify(doc)).lastInsertRowid);
}

export function getRun(store: Store, id: RunId): RunState | undefined {
	const row = store.db.prepare("SELECT doc FROM runs WHERE id = ?").get(id) as { doc: string } | undefined;
	return row ? (JSON.parse(row.doc) as RunState) : undefined;
}

/** Every run, newest first. */
export function listRuns(store: Store): (RunState & { id: RunId })[] {
	return (store.db.prepare("SELECT id, doc FROM runs ORDER BY id DESC").all() as { id: number; doc: string }[]).map((r) => ({ ...(JSON.parse(r.doc) as RunState), id: r.id }));
}

export async function updateRun(store: Store, id: RunId, change: (run: RunState) => void): Promise<void> {
	store.db.exec("BEGIN IMMEDIATE");
	try {
		const run = getRun(store, id);
		if (!run) throw new Error(`no run ${id}`);
		change(run);
		store.db.prepare("UPDATE runs SET doc = ? WHERE id = ?").run(JSON.stringify(run), id);
		store.db.exec("COMMIT");
	} catch (e) {
		store.db.exec("ROLLBACK");
		throw e;
	}
}

export async function runEntries(store: Store, id: RunId): Promise<Entry[]> {
	const rows = store.db.prepare("SELECT id, kind, t, data FROM entries WHERE run = ? ORDER BY id").all(id) as { id: number; kind: string; t: number; data: string }[];
	return rows.map((r) => ({ id: r.id, kind: r.kind, t: r.t, data: JSON.parse(r.data) as JsonObject }));
}

/** A run's answered decisions, each with its entry id. */
export async function recordedDecisions(store: Store, id: RunId): Promise<(TickData & { entry: string })[]> {
	return (await runEntries(store, id)).flatMap((e) => (e.kind === TickEntry.kind && (e.data as TickData).answers ? [{ ...(e.data as TickData), entry: String(e.id) }] : []));
}

/** A recorded decision's request as it was made: the same state, questions and frames. */
export function requestOf(t: TickData, recorder: Recorder): DecisionRequest {
	const images: DecisionRequest["images"] = {};
	for (const f of t.frames) {
		const frame = recorder.loadFrame(f.sha256, f.cam, f);
		if (!frame) throw new Error(`frame ${f.sha256} is not in ${recorder.framesDir}`);
		images[f.cam] = frame;
	}
	return { state: t.state as JsonObject, images, questions: t.questions as unknown as DecisionRequest["questions"] };
}

export interface Sink {
	append(kind: string, data: JsonObject): Promise<void>;
}

export function runSink(store: Store, run: RunId): Sink {
	const insert = store.db.prepare("INSERT INTO entries (run, kind, t, data) VALUES (?, ?, ?, ?)");
	return {
		async append(kind, data) {
			insert.run(run, kind, Date.now(), JSON.stringify(data));
		},
	};
}

export function fileSink(path: string): Sink {
	mkdirSync(dirname(path), { recursive: true });
	return {
		async append(kind, data) {
			appendFileSync(path, `${JSON.stringify({ kind, data })}\n`);
		},
	};
}

/** What the caller made of the answers, kept with the decision. */
export interface DecisionPlan {
	/** p is after prompts.json's weights when `weighted` (the weighted probabilities) is there; the raw ones are the answers'. */
	reading: { action: string; p: number; weighted?: Record<string, number> };
	motion: Motion | null;
	step: string | null;
}

export interface TickFacts {
	arm: ArmState;
	recent: readonly object[];
	framesMs?: number;
}

export interface RecordCtx {
	plan?: (answers: Answers) => DecisionPlan;
	facts?: TickFacts;
}

export class Recorder {
	readonly framesDir: string;
	readonly sink: Sink;

	constructor(framesDir: string, sink: Sink) {
		this.framesDir = framesDir;
		this.sink = sink;
		mkdirSync(framesDir, { recursive: true });
	}

	saveBytes(bytes: Buffer): string {
		const sha = createHash("sha256").update(bytes).digest("hex");
		const file = join(this.framesDir, `${sha}.jpg`);
		if (!existsSync(file)) writeFileSync(file, bytes);
		return sha;
	}

	saveFrame(frame: Frame): FrameRef {
		return { cam: frame.cam, sha256: this.saveBytes(Buffer.from(frame.data_b64, "base64")), width: frame.width, height: frame.height };
	}

	loadFrame(sha: string, cam: Frame["cam"], size: { width: number; height: number }): Frame | undefined {
		const file = join(this.framesDir, `${sha}.jpg`);
		if (!existsSync(file)) return undefined;
		const bytes = readFileSync(file);
		return { cam, t_capture: 0, age_ms: 0, sha256: sha, ...size, mime: "image/jpeg", data_b64: bytes.toString("base64"), upright: true };
	}

	redact(value: unknown): Json {
		if (typeof value === "string") {
			const image = imageBytes(value);
			return image ? this.saveBytes(image) : value;
		}
		if (Array.isArray(value)) return value.map((v) => this.redact(v));
		if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, this.redact(v)]));
		return (value ?? null) as Json;
	}

	tick(data: TickData): Promise<void> {
		return this.sink.append(TickEntry.kind, data);
	}

	motion(data: MotionData): Promise<void> {
		return this.sink.append(MotionEntry.kind, data);
	}

	step(data: StepData): Promise<void> {
		return this.sink.append(StepEntry.kind, data);
	}

	judge(data: JudgeData): Promise<void> {
		return this.sink.append(JudgeEntry.kind, data);
	}
}

export interface RecordedModel extends DecisionModel {
	decide(req: DecisionRequest, c: DecideCtx & RecordCtx): Promise<Answers>;
}

export function recorded(model: DecisionModel, recorder: Recorder): RecordedModel {
	return {
		id: model.id,
		caps: model.caps,
		async decide(req, c) {
			const frames = Object.entries(req.images).flatMap(([name, f]) => (f ? [{ ...recorder.saveFrame(f), cam: name as ImageName }] : []));
			let exchange: Exchange | null = null;
			const t = Date.now();
			const t0 = performance.now();
			const entry = (outcome: Pick<TickData, "answers" | "reading" | "motion" | "step" | "error">): TickData => ({
				task: c.task ?? null,
				tick: c.tick ?? null,
				role: c.role,
				decider: model.id,
				t,
				arm: (c.facts?.arm ?? null) as Json,
				recent: (c.facts?.recent ?? []) as unknown as Json,
				state: req.state,
				questions: req.questions as unknown as Json,
				frames,
				wire: { request: recorder.redact(exchange?.request ?? null), response: recorder.redact(exchange?.response ?? null) },
				ms: { frames: c.facts?.framesMs ?? null, model: Math.round(performance.now() - t0) },
				usage: (exchange?.usage ?? null) as Json,
				...outcome,
			});
			let answers: Answers;
			try {
				answers = await model.decide(req, {
					role: c.role,
					task: c.task,
					tick: c.tick,
					exchange: (e) => {
						exchange = e;
						c.exchange?.(e);
					},
				});
			} catch (e) {
				await recorder.tick(entry({ answers: null, reading: null, motion: null, step: null, error: (e as Error).message }));
				throw e;
			}
			const plan = c.plan?.(answers);
			await recorder.tick(
				entry({
					answers: answers as unknown as Json,
					reading: (plan?.reading ?? null) as unknown as Json,
					motion: (plan?.motion ?? null) as Json,
					step: plan?.step ?? null,
					error: null,
				}),
			);
			return answers;
		},
	};
}

function imageBytes(s: string): Buffer | undefined {
	if (s.length < 256) return undefined;
	const data = s.startsWith("data:image/") ? s.slice(s.indexOf(",") + 1) : s;
	if (!/^[A-Za-z0-9+/]+={0,2}$/.test(data.slice(0, 4096))) return undefined;
	const bytes = Buffer.from(data, "base64");
	const jpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
	const png = bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47;
	return jpeg || png ? bytes : undefined;
}
