import { createContext, Script } from "node:vm";
import { ArmError, CAMS, type ArmClient, type ArmState, type Frame, type Frames, type Located, type Motion, type Ray, type Segment } from "./arm.ts";
import { topChoice, yesProbability, type DecisionRequest } from "./decision.ts";
import type { RecordedModel, Recorder } from "./record.ts";
import { bindSkills, type Scratch } from "./skills.ts";
import { WRIST_CONVENTION } from "./words.ts";

export interface ProgramDeps {
	arm: ArmClient;
	model: RecordedModel;
	recorder: Recorder;
	view: string;
}

export interface ProgramResult {
	ok: boolean;
	error: string | null;
	log: string[];
	arm: ArmState | null;
	frames: Frames;
	ms: number;
}

/** The wrist camera's picture lags the arm: a frame taken sooner than this after a move can still show the old view. */
export const SETTLE_MS = 700;
export const settle = () => new Promise((resolve) => setTimeout(resolve, SETTLE_MS));
export const OPEN_GAP_CM = 7.5;
export const JAW_CLEARANCE_CM = 0.5;

export function jawsAt(t: { pan_deg: number; reach_cm: number; height_cm: number }, o: { width_cm?: number; gap_cm?: number; pitch_deg: number; depth_cm?: number }) {
	const r = (v: number) => Math.round(v * 10) / 10;
	const side = Math.max((o.gap_cm ?? OPEN_GAP_CM) / 2, (o.width_cm ?? 0) / 2 + JAW_CLEARANCE_CM);
	const depth = o.depth_cm ?? 2;
	const pitch = (o.pitch_deg * Math.PI) / 180;
	return {
		pan_deg: r(t.pan_deg - (side / t.reach_cm) * (180 / Math.PI)),
		reach_cm: r(t.reach_cm + depth * Math.cos(pitch)),
		height_cm: r(t.height_cm - depth * Math.sin(pitch)),
		pitch_deg: o.pitch_deg,
	};
}

interface Pose {
	pan_deg?: number;
	reach_cm?: number;
	height_cm?: number;
	pitch_deg?: number;
	roll_deg?: number;
}

export function armSummary(arm: ArmState) {
	const r = (v: number) => Math.round(v * 10) / 10;
	return {
		pan_deg: r(arm.pan_deg),
		reach_cm: r(arm.reach_m * 100),
		height_cm: r(arm.height_m * 100),
		pitch_deg: r(arm.pitch_deg),
		roll_deg: r(arm.roll_deg),
		gripper_pct: r(arm.gripper_pct),
		grip: arm.grip,
	};
}

/**
 * What to ask SAM 3 for: the object's full name, then its head noun ("white supplement bottle" -> "bottle"). On real
 * frames SAM found the full name in 48 of 144 views and "bottle" in 108; one backbone pass serves both prompts.
 */
export function samPrompts(what: string): string[] {
	const head = what.split(/\s+(?:with|that|which|on|in)\s+|,/i)[0]!.trim().split(/\s+/).at(-1)!;
	return head && head !== what ? [what, head] : [what];
}

export type Robot = ReturnType<typeof makeRobot>;

const cm = (m: number) => Math.round(m * 1000) / 10;
type Locate = (u: number, v: number, aspect: number, heightM: number) => Promise<Located>;
export type Placed = { pan_deg: number; reach_cm: number; height_cm: number } | null;

/**
 * Where a SAM mask's points lie around the arm: its centroid, leftmost and rightmost points on a plane `heightCm`
 * above the table, and its bottom-centre on the table; `planes` has its topmost point on the table and 10 cm up, and
 * its leftmost and rightmost points `heightCm` and 10 cm up. `locate` is armd's /locate, live or at recorded joints.
 */
export async function placeMask(r: Segment | undefined, frame: { width: number; height: number }, heightCm: number, locate: Locate) {
	if (!r?.found) return { found: false as const, score: r?.score ?? 0 };
	const aspect = frame.width / frame.height;
	const on = async (p: { u: number; v: number }, h: number) => {
		const hit = await locate(p.u, p.v, aspect, h / 100);
		return { at: (hit.hit ? { pan_deg: hit.pan_deg, reach_cm: cm(hit.reach_m), height_cm: h } : null) as Placed, ray: hit.ray };
	};
	const [centre, foot, left, right] = await Promise.all([on(r.centroid, heightCm), on(r.bottom, 0), on(r.left, heightCm), on(r.right, heightCm)]);
	// The topmost, leftmost and rightmost points on two more planes, so a caller can place them at a height it works out.
	// A second batch: armd's server queues 5 connections and resets the rest.
	const [top0, top10, left10, right10] = await Promise.all([on(r.top, 0), on(r.top, 10), on(r.left, 10), on(r.right, 10)]);
	const planes = { top: [top0.at, top10.at], left: [left.at, left10.at], right: [right.at, right10.at] };
	return { ...r, centre: centre.at, foot: foot.at, leftmost: left.at, rightmost: right.at, planes, ray: centre.ray, rays: { centre: centre.ray, bottom: foot.ray, top: top0.ray } };
}

/** The arm API programs and skills use: distances in cm, angles in degrees. */
export function makeRobot(id: string, deps: ProgramDeps, stop: AbortSignal, log: string[]) {
	let calls = 0;
	let movedAt = 0;
	const settled = async () => {
		const wait = movedAt + SETTLE_MS - performance.now();
		if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
	};
	const live = () => {
		if (stop.aborted) throw stop.reason;
		calls++;
	};
	const wrist = async (): Promise<Frame> => {
		await settled();
		const look = await deps.arm.frames(["wrist"], deps.model.caps.maxSide);
		if (!look.frames.wrist) throw new Error(`no wrist frame (${look.missing.wrist ?? "missing"})`);
		return look.frames.wrist;
	};
	/** The decider's answers about the live wrist frame, or about `image` (such as SAM's numbered outlines of it). */
	const ask = async (questions: DecisionRequest["questions"], image?: Frame) => {
		const [arm, frame] = await Promise.all([deps.arm.state(), image ?? wrist()]);
		const request: DecisionRequest = { state: { camera: `${deps.view}. ${WRIST_CONVENTION}`, arm: armSummary(arm) }, images: { wrist: frame }, questions };
		return { frame, answers: await deps.model.decide(request, { role: "ask", task: id, tick: calls, facts: { arm, recent: [] } }) };
	};
	const motion = async (m: Motion) => {
		const t0 = performance.now();
		try {
			const r = await deps.arm.act(m).finally(() => void (movedAt = performance.now()));
			await deps.recorder.motion({ task: id, tick: calls, motion: m, result: r as never, error: null, ms: Math.round(performance.now() - t0) });
			if (!r.ok && !r.stopped) throw Object.assign(new Error(`refused: ${r.refused}`), r.floor ? { floor: r.floor } : {});
			return { result: r.ok ? "moved" : `stopped: ${r.stopped}`, arm: armSummary(r.after) };
		} catch (e) {
			const error = e instanceof ArmError ? `${e.kind}: ${e.message}` : (e as Error).message;
			await deps.recorder.motion({ task: id, tick: calls, motion: m, result: null, error, ms: Math.round(performance.now() - t0) });
			if (e instanceof ArmError && e.refusal) throw new Error(`refused: ${error}`);
			throw e;
		}
	};
	const metres = (p: Pose) => ({
		...(p.pan_deg !== undefined ? { pan_deg: p.pan_deg } : {}),
		...(p.reach_cm !== undefined ? { reach_m: p.reach_cm / 100 } : {}),
		...(p.height_cm !== undefined ? { height_m: p.height_cm / 100 } : {}),
		...(p.pitch_deg !== undefined ? { pitch_deg: p.pitch_deg } : {}),
		...(p.roll_deg !== undefined ? { roll_deg: p.roll_deg } : {}),
	});

	return {
		log: (...args: unknown[]) => void log.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")),
		sleep: async (ms: number) => {
			live();
			await new Promise((resolve) => setTimeout(resolve, Math.min(ms, 10_000)));
			live();
		},
		arm: async () => (live(), armSummary(await deps.arm.state())),
		// Skills' moves stop where the arm presses on something (lower finds a target's top that way); the debug UI's do not.
		moveTo: async (p: Pose, o: { speed_dps?: number; contact_deg?: number } = {}) => (live(), motion({ kind: "to", ...metres(p), stop_on_contact: true, ...o })),
		move: async (p: Pose, o: { speed_dps?: number; contact_deg?: number } = {}) => (live(), motion({ kind: "delta", ...metres(p), stop_on_contact: true, ...o })),
		pose: async (name: string) => (live(), motion({ kind: "pose", name })),
		grip: async (to: "open" | "close", pct?: number) => {
			live();
			const r = await motion({ kind: "grip", to, ...(to === "open" && pct !== undefined ? { pct } : {}) });
			return { ...r, grip: r.arm.grip };
		},
		check: async (question: string) => {
			live();
			const { answers } = await ask({ check: { type: "bool", instructions: question, criteria: { true: "Yes.", false: "No, or the image does not show it." } } });
			return Math.round((yesProbability(answers.check) ?? 0) * 100) / 100;
		},
		/** The decider's pick among `options` (id -> what it means) about the live wrist frame, and how sure it is. */
		choose: async (question: string, options: Record<string, string>) => {
			live();
			const { answers } = await ask({ which: { type: "choice", instructions: question, criteria: options } });
			const top = topChoice(answers.which);
			return { choice: top?.choice ?? "", p: Math.round((top?.p ?? 0) * 100) / 100 };
		},
		/**
		 * SAM 3's mask of `what` in the wrist frame: its stats in u, v of the upright frame, and where its centroid and its
		 * leftmost and rightmost points (on a plane height_cm above the table) and its bottom-centre (on the table) lie.
		 * Not found below score 0.5.
		 */
		segment: async (what: string, opts: { height_cm?: number } = {}) => {
			live();
			await settled();
			const prompts = samPrompts(what);
			const s = await deps.arm.segment(prompts);
			await deps.recorder.sam({ task: id, t: Date.now(), prompts, found: prompts.flatMap((p) => { const r = s.results[p]; return r?.found ? [{ prompt: p, n: null, score: r.score, box: r.box }] : []; }), outlined: null, ms: s.ms });
			// The head noun stands in only when it names one thing in view: among look-alikes it may be the wrong one.
			const hit = prompts.find((p, i) => s.results[p]?.found && (i === 0 || s.results[p]!.count === 1)) ?? what;
			return { ...(await placeMask(s.results[hit], s.frame, opts.height_cm ?? 0, (u, v, aspect, h) => deps.arm.locate(u, v, aspect, h))), frame: s.frame.sha256, ms: s.ms, prompt: hit };
		},
		/**
		 * Every whole object SAM 3 finds in the wrist frame under `what`'s name, its head noun or "object", placed as
		 * segment() places one, with the frame outlined and numbered for the decider to choose among. A prompt is only
		 * a way to propose outlines: which one is `what` is the decider's call (choose()).
		 */
		candidates: async (what: string | readonly string[], opts: { height_cm?: number } = {}) => {
			live();
			await settled();
			const prompts = [...new Set([...(typeof what === "string" ? samPrompts(what) : what), "object"])];
			const s = await deps.arm.segment(prompts, { candidates: true });
			await deps.recorder.sam({ task: id, t: Date.now(), prompts, found: (s.candidates ?? []).map((c) => ({ prompt: c.prompt, n: c.n, score: c.score, box: c.box })), outlined: s.outlined ? deps.recorder.saveFrame(s.outlined).sha256 : null, ms: s.ms });
			// One candidate at a time: armd's server queues 5 connections, and placing one mask takes 5 at once.
			const placed = [];
			for (const c of s.candidates ?? []) placed.push({ n: c.n, prompt: c.prompt, ...(await placeMask(c, s.frame, opts.height_cm ?? 0, (u, v, aspect, h) => deps.arm.locate(u, v, aspect, h))) });
			return { frame: s.frame.sha256, outlined: s.outlined, ms: s.ms, candidates: placed.filter((c) => c.found) as Extract<(typeof placed)[number], { found: true }>[] };
		},
		/** The decider's answers to `questions` about `image` instead of the live frame. */
		askAbout: async (image: Frame, questions: DecisionRequest["questions"]) => {
			live();
			return (await ask(questions, image)).answers;
		},
		jawsAt: (t: { pan_deg: number; reach_cm: number; height_cm: number }, o: { width_cm?: number; gap_cm?: number; pitch_deg: number; depth_cm?: number }) => jawsAt(t, o),
		/** Where both jaws' ends would be with the tips at `p` (cm, degrees) and the gripper at `pct`. */
		jaws: async (p: Pose, pct: number) => {
			live();
			const j = await deps.arm.jaws({ pose: metres(p), pct });
			const at = (x: { pan_deg: number; reach_m: number; height_m: number }) => ({ pan_deg: x.pan_deg, reach_cm: cm(x.reach_m), height_cm: cm(x.height_m) });
			return { fixed: at(j.fixed), moving: at(j.moving), gap_cm: cm(j.gap_m), lowest_cm: cm(j.lowest.height_m), face_deg: j.face_deg };
		},
		triangulate: async (a: { ray?: Ray }, b: { ray?: Ray }) => {
			live();
			if (!a?.ray || !b?.ray) return { ok: false as const, why: "one of the two segment() results found nothing" };
			const t = await deps.arm.triangulate(a.ray, b.ray);
			return t.ok ? { ok: true as const, pan_deg: t.pan_deg, reach_cm: cm(t.reach_m), height_cm: cm(t.height_m), gap_cm: cm(t.gap_m), angle_deg: t.angle_deg } : t;
		},
	};
}

export async function runProgram(id: string, code: string, deps: ProgramDeps, signal: AbortSignal, seconds: number, scratch: Scratch = {}): Promise<ProgramResult> {
	const started = performance.now();
	const log: string[] = [];
	const stop = new AbortController();
	const onAbort = () => stop.abort(new Error("stopped from outside"));
	signal.addEventListener("abort", onAbort, { once: true });
	const deadline = setTimeout(() => stop.abort(new Error(`the program ran past its ${seconds} s`)), seconds * 1000);
	const robot = makeRobot(id, deps, stop.signal, log);
	const api = { ...robot, ...bindSkills(robot, scratch) };

	let error: string | null = null;
	try {
		await deps.arm.hold();
		const script = new Script(`(async () => {\n${code}\n})()`, { filename: `program-${id}.js` });
		const run = script.runInContext(createContext(Object.freeze({ ...api })), { timeout: 1000 }) as Promise<unknown>;
		const aborted = new Promise<never>((_, reject) => stop.signal.addEventListener("abort", () => reject(stop.signal.reason), { once: true }));
		aborted.catch(() => undefined);
		await Promise.race([run, aborted]);
	} catch (e) {
		error = (e as Error)?.message ?? String(e);
		if (stop.signal.aborted) await deps.arm.hold().catch(() => undefined);
	} finally {
		clearTimeout(deadline);
		signal.removeEventListener("abort", onAbort);
		stop.abort(new Error("the program ended"));
	}
	const [arm, look] = await Promise.all([deps.arm.state().catch(() => null), deps.arm.frames(CAMS).catch(() => ({ frames: {} as Frames }))]);
	return { ok: error === null, error, log, arm, frames: look.frames, ms: Math.round(performance.now() - started) };
}
