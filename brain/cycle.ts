import { appendFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { closeIn, pick, place, tracer, type Grip, type Spot } from "./hands.ts";
import { makeRobot, type ProgramDeps } from "./program.ts";
import type { Recorder } from "./record.ts";

/**
 * The measure the hands are tuned against: a thing carried back and forth between two stations, each leg timed and
 * scored by the gripper (did a grip hold through the lift; was it still held when let go). After a cycle the desk is
 * as it began, so cycles repeat without a person. One line per leg goes to `log` (runs/bench.jsonl).
 */

export interface Station {
	name: string;
	/** Where the spoon tips go to set the thing down here. */
	spot: Spot;
	/** Where the thing is now, when that is not `spot`: where the last grip here was taken, or where a person says it lies. */
	at?: Spot;
	/** What it lies in, when its walls limit the spoons. */
	container?: string;
	/** As low as the spoons go here (what the thing lies on), and where a carried thing is let go. */
	floor_cm: number;
	release_cm: number;
	/** Which way, and how far, the spoons move aside to see whether a slice came up with them: toward clear desk. */
	aside_cm: number;
	/** Set once the spoons have put the thing down here: the opening they hover with to pick it up again without closing in. */
	open_pct?: number;
	/** The spoons' tilt for a pick here: close in and low the arm only reaches steeper tilts. */
	pitch_deg: number;
}

export interface CycleOptions {
	what: string;
	a: Station;
	b: Station;
	cycles: number;
	/** The pose and opening the spoons hover with before coming down. */
	hover_cm: number;
	roll_deg: number;
	open_pct: number;
	label: string;
	log: string;
	deps: ProgramDeps;
	recorder: Recorder;
	signal: AbortSignal;
	say: (line: string) => void;
}

export interface CycleReport {
	legs: { cycle: number; leg: string; ok: boolean; why: string; s: number }[];
	done: number;
	summary: string;
}

export async function runCycles(o: CycleOptions): Promise<CycleReport> {
	const log: string[] = [];
	const r = makeRobot("cycle", o.deps, o.signal, log);
	const legs: CycleReport["legs"] = [];
	let step = 0;
	mkdirSync(dirname(o.log), { recursive: true });
	const note = async (cycle: number, leg: string, ok: boolean, why: string, ms: number, lines: string[], extra: Record<string, unknown>) => {
		legs.push({ cycle, leg, ok, why, s: Math.round(ms / 100) / 10 });
		o.say(`  cycle ${cycle} ${leg}: ${ok ? "ok" : "FAILED"} in ${(ms / 1000).toFixed(1)} s: ${why}`);
		appendFileSync(o.log, `${JSON.stringify({ t: new Date().toISOString(), label: o.label, cycle, leg, ok, s: Math.round(ms / 100) / 10, why, ...extra })}\n`);
		const frame = (await o.deps.arm.frames(["wrist"], 768)).frames.wrist;
		await o.recorder.step({ task: "cycle", step: ++step, goal: `${o.what}: ${o.a.name} <-> ${o.b.name}`, what: o.what, skill: `agent:${leg.split(" ")[0]}`, amount: null, unit: null, p: null, ok, why: `cycle ${cycle} ${leg}: ${why}`, result: extra as never, log: log.splice(0), held: null, ms: Math.round(ms), frame: frame ? o.recorder.saveFrame(frame).sha256 : null, output: lines.join("\n") });
	};
	/** A picture kept in the run as a step of its own, so the export shows what the hands saw between the lines. */
	const snap = async (label: string) => {
		const frame = (await o.deps.arm.frames(["wrist"], 768)).frames.wrist;
		if (frame) await o.recorder.step({ task: "cycle", step: ++step, goal: o.what, what: o.what, skill: "agent:look", amount: null, unit: null, p: null, ok: true, why: label, result: {}, log: [], held: null, ms: 0, frame: o.recorder.saveFrame(frame).sha256, output: label });
	};
	const hover = async (s: Station) => {
		const now = await r.arm();
		if (now.height_cm < o.hover_cm - 0.5) await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
		await r.grip("open", s.open_pct ?? o.open_pct);
		const over = s.at ?? s.spot;
		await r.moveTo({ pan_deg: over.pan_deg, reach_cm: over.reach_cm, height_cm: o.hover_cm, pitch_deg: s.pitch_deg, roll_deg: o.roll_deg }, { speed_dps: 40 });
	};
	/** One leg: the thing from `from` to `to`. False when it could not be picked up or was lost on the way. */
	const carry = async (cycle: number, from: Station, to: Station): Promise<boolean> => {
		const t = tracer(snap);
		const t0 = performance.now();
		await hover(from);
		const got = await pick(r, { what: o.what, hover_cm: o.hover_cm, floor_cm: from.floor_cm, aside_cm: from.aside_cm, centred: from.open_pct !== undefined }, t).catch((e: Error) => ({ ok: false, why: `failed: ${e.message}`, ms: Math.round(performance.now() - t0), phases: {} }) as Awaited<ReturnType<typeof pick>>);
		await note(cycle, `pick at ${from.name}`, got.ok, got.why, performance.now() - t0, t.lines, { grip: got.grip ?? null, phases: got.phases });
		if (!got.ok || !got.grip) return false;
		// The grip was taken where the corrections ended, which is where the thing is: the next visit starts there.
		// A thing put back here goes where this one was taken from, at the height the spoons held it.
		if (from.container) {
			from.spot = got.grip.spot;
			from.release_cm = got.grip.height_cm + 0.6;
		}
		from.at = undefined;
		const t1 = performance.now();
		const t2 = tracer(snap);
		const put = await place(r, { to: to.spot, carry_cm: o.hover_cm, down_cm: to.release_cm, pitch_deg: to.pitch_deg, grip: got.grip as Grip }, t2).catch((e: Error) => ({ ok: false, why: `failed: ${e.message}`, ms: 0 }));
		await note(cycle, `place at ${to.name}`, put.ok, put.why, performance.now() - t1, t2.lines, {});
		// The spoons set it down between them: the next pick here starts with the opening that had room around it.
		if (put.ok) to.open_pct = got.grip.open_pct;
		return put.ok;
	};
	// A thing carried to a place that already holds one goes on top of it, so the spoons first find where that one
	// lies: set down a few centimetres off it, the two could not be straddled together and the next pick there failed.
	if (o.b.container) {
		const t = tracer(snap);
		const t0 = performance.now();
		await hover(o.b);
		const found = await closeIn(r, o.what, t).catch((e: Error) => ({ ok: false, why: e.message }));
		if (found.ok) {
			const at = await r.arm();
			o.b.spot = { pan_deg: at.pan_deg, reach_cm: o.b.spot.reach_cm };
		}
		await note(0, `look at ${o.b.name}`, found.ok, found.ok ? `the ${o.what} there is at pan ${o.b.spot.pan_deg}°` : `nothing found there (${found.why}); keeping the spot as given`, performance.now() - t0, t.lines, {});
		await r.moveTo({ height_cm: o.hover_cm }, { speed_dps: 30 });
	}
	let done = 0;
	for (let c = 1; c <= o.cycles; c++) {
		if (o.signal.aborted) break;
		if (!(await carry(c, o.a, o.b))) break;
		if (!(await carry(c, o.b, o.a))) break;
		done++;
	}
	const ok = legs.filter((l) => l.ok);
	const picks = legs.filter((l) => l.leg.startsWith("pick"));
	const mean = (xs: number[]) => (xs.length ? (xs.reduce((a, b) => a + b, 0) / xs.length).toFixed(1) : "-");
	const summary = `${done} of ${o.cycles} cycles; ${ok.length} of ${legs.length} legs ok; picks ${picks.filter((l) => l.ok).length}/${picks.length} at ${mean(picks.filter((l) => l.ok).map((l) => l.s))} s, places at ${mean(legs.filter((l) => l.ok && l.leg.startsWith("place")).map((l) => l.s))} s`;
	return { legs, done, summary };
}
