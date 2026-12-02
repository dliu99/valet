#!/usr/bin/env node
/**
 * Grasp geometry against the sim's ground truth, with no decision model: per seed, reset the scene, find the box
 * (SAM's find_object, or the true axis), approach, descend to a set height, close and lift, reading from /sim/truth
 * where each part of the hand touches the box. Prints one line per seed and a summary; lines go to --out.
 *
 *   node tools/grasp.ts [--seeds 0-19] [--find sam|truth] [--depth 3] [--grip 4 | --grip h0.5] [--pitch 55]
 *                       [--clearance 1.5] [--radius 3.2] [--label name] [--out runs/grasp/sweep.jsonl]
 *
 * --set key=value sets any number in GRASP, e.g. --set step_past_cm=0.5 --set top_in_jaws_cm=2.
 * --frames saves the wrist and side pictures after closing to runs/grasp/seed<n>.<cam>.jpg.
 * --radius w uses the box's true half-extent across the arm's line to it, as a measured width would.
 * Without --grip, the descend skill picks the height from --amount (the chooser's answer, default GRASP.grip_cm).
 * --grip h0.5 puts the jaw tips at half the box's true height; --grip t2 puts them 2 cm below its top. Needs `valet-armd serve --sim --allow-motion`.
 */
import { appendFileSync, mkdirSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { armClient } from "../brain/arm.ts";
import { loadConfig } from "../brain/config.ts";
import { makeRobot } from "../brain/program.ts";
import { fileSink, Recorder, recorded } from "../brain/record.ts";
import { GRASP, skillNamed, type Scratch } from "../brain/skills.ts";

interface Contact {
	body: string;
	geom: string;
	up_cm: number;
	dx_cm: number;
	dy_cm: number;
	n: number;
}
interface Obj {
	name: string;
	x: number;
	y: number;
	z: number;
	pan_deg: number;
	reach_m: number;
	w: number;
	h: number;
	tilt_deg: number;
	/** The box's yaw from the line from the base to it, folded into -45..45. */
	yaw_to_arm_deg: number;
	held: boolean;
	grasped: boolean;
	lifted_m: number;
	contacts: Contact[];
}
interface Tip {
	x: number;
	y: number;
	z: number;
	pan_deg: number;
	reach_m: number;
}
/** A tip's place from the box's axis: `side_cm` toward the arm's right, `out_cm` away from the base, `up_cm` over the table. */
const fromAxis = (t: Tip, b: Obj) => ({ side_cm: r1(((t.pan_deg - b.pan_deg) / DEG) * b.reach_m * 100), out_cm: r1((t.reach_m - b.reach_m) * 100), up_cm: r1(t.z * 100) });
interface Truth {
	what: string;
	objects: Obj[];
	tips: Record<"fixed" | "moving", Tip> | Tip;
	score: { grasped: boolean; lifted: boolean };
}

const { values } = parseArgs({
	options: {
		seeds: { type: "string", default: "0-19" },
		category: { type: "string", default: "generalization" },
		find: { type: "string", default: "truth" },
		depth: { type: "string" },
		grip: { type: "string" },
		amount: { type: "string" },
		pitch: { type: "string" },
		clearance: { type: "string" },
		radius: { type: "string" },
		label: { type: "string" },
		out: { type: "string", default: "runs/grasp/sweep.jsonl" },
		frames: { type: "boolean" },
		set: { type: "string", multiple: true },
	},
});
const seeds = values.seeds!.includes("-") ? (([a, b]) => Array.from({ length: b! - a! + 1 }, (_, i) => a! + i))(values.seeds!.split("-").map(Number)) : values.seeds!.split(",").map(Number);
if (values.depth) GRASP.depth_cm = Number(values.depth);
if (values.pitch) GRASP.approach_pitches = [Number(values.pitch)];
if (values.clearance) GRASP.clearance_cm = Number(values.clearance);
if (values.radius && values.radius !== "w") GRASP.radius_cm = Number(values.radius);
for (const kv of values.set ?? []) {
	const [k, v] = kv.split("=");
	if (!(k! in GRASP) || typeof (GRASP as Record<string, unknown>)[k!] !== "number") throw new Error(`--set: GRASP has no number ${k}`);
	(GRASP as Record<string, unknown>)[k!] = Number(v);
}
// The descend skill itself, at the chooser's amount, unless --grip sets the tips' height here. It asks no question.
GRASP.keep_off = [];
const grip = values.grip ?? `descend ${values.amount ?? GRASP.grip_cm}`;
const label = values.label ?? `find=${values.find} depth=${GRASP.depth_cm} grip=${grip} pitch=${values.pitch ?? "auto"} clear=${GRASP.clearance_cm} radius=${GRASP.radius_cm}`;

const config = loadConfig();
const url = config.armdUrl;
const arm = armClient(url);
const sim = async <T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T> => {
	const res = await fetch(url + path, { method, headers: { "Content-Type": "application/json" }, body: method === "POST" ? JSON.stringify(body ?? {}) : undefined });
	const data = (await res.json()) as T & { error?: string };
	if (!res.ok) throw new Error(`armd ${path}: ${data.error ?? res.status}`);
	return data;
};
const state = (await arm.state()) as { kind: string };
if (state.kind !== "sim") throw new Error(`armd at ${url} is ${state.kind}, not the sim`);

mkdirSync("runs/grasp", { recursive: true });
const recorder = new Recorder("runs/grasp/frames", fileSink("runs/grasp/motions.jsonl"));
const model = recorded({ id: "none", caps: { maxSide: 640 }, decide: () => Promise.reject(new Error("tools/grasp.ts asks no decision model")) }, recorder);
const r1 = (v: number) => Math.round(v * 10) / 10;
const DEG = 180 / Math.PI;
/** A box's contacts, one short token each: body (F fixed jaw, M moving jaw, C camera mount), geom, height on the box. */
const touch = (o: Obj) => o.contacts.map((c) => `${c.body === "gripper" ? "F" : c.body === "camera_mount" ? "C" : "M"}:${c.geom.replace(/_?jaw_?|so101_?/g, "")}@${c.up_cm}`);
const bodies = (o: Obj) => new Set(o.contacts.map((c) => c.body));

const rows: Record<string, unknown>[] = [];
for (const seed of seeds) {
	const start = await sim<Truth>("POST", "/sim/reset", { category: values.category, seed });
	const box = start.objects[0]!;
	const log: string[] = [];
	const robot = makeRobot(`grasp.${seed}`, { arm, model, recorder, view: config.viewpoints.wrist }, new AbortController().signal, log);
	const s: Scratch = {};
	const row: Record<string, unknown> = { label, seed, h_cm: r1(box.h * 100), w_cm: r1(box.w * 100), reach_cm: r1(box.reach_m * 100), pan_deg: r1(box.pan_deg) };
	const truthAxis = { pan_deg: box.pan_deg, reach_cm: box.reach_m * 100, height_cm: 0 };
	// --radius w: the box's true half-extent across the line from the base, as a measured width would give it.
	if (values.radius === "w") {
		const yaw = (box.yaw_to_arm_deg * Math.PI) / 180;
		GRASP.radius_cm = r1((box.w * 100 * (Math.abs(Math.cos(yaw)) + Math.abs(Math.sin(yaw)))) / 2);
		row.radius_cm = GRASP.radius_cm;
	}
	try {
		if (values.find === "sam") {
			const f = await skillNamed("find_object").run(robot, { what: start.what }, s);
			if (!f.ok || !s.target) throw new Error(`find: ${f.why}`);
		} else s.target = s.found = truthAxis;
		const t = s.target!;
		row.find_err_cm = r1(Math.hypot(t.reach_cm - truthAxis.reach_cm, ((t.pan_deg - truthAxis.pan_deg) / DEG) * t.reach_cm));
		row.find_out_cm = r1(t.reach_cm - truthAxis.reach_cm);
		row.find_side_cm = r1(((truthAxis.pan_deg - t.pan_deg) / DEG) * t.reach_cm);
		const ap = await skillNamed("approach").run(robot, { what: start.what }, s);
		if (!ap.ok) throw new Error(`approach: ${ap.why}`);
		row.pitch = s.pitch_deg;
		if (s.size) row.size = { ...s.size, h_err_cm: r1(s.size.height_cm - box.h * 100) };
		if (values.grip) {
			const height_cm = grip.startsWith("h") ? r1(Number(grip.slice(1)) * box.h * 100) : grip.startsWith("t") ? r1(box.h * 100 - Number(grip.slice(1))) : Number(grip);
			const down = await robot.moveTo({ height_cm }).catch((e) => ({ result: `refused: ${(e as Error).message.slice(0, 80)}`, arm: null }));
			row.descend = down.result;
		} else row.descend = (await skillNamed("descend").run(robot, { what: start.what, amount: Number(values.amount ?? GRASP.grip_cm) }, s)).why;
		const low = await sim<Truth>("GET", "/sim/truth");
		const lb = low.objects[0]!;
		row.pushed_cm = r1(Math.hypot(lb.x - box.x, lb.y - box.y) * 100);
		if ("fixed" in low.tips) {
			row.fixed_tip = fromAxis(low.tips.fixed, lb);
			row.moving_tip = fromAxis(low.tips.moving, lb);
		}
		row.touch_down = touch(lb).join(" ");
		const c = await skillNamed("close").run(robot, { what: start.what }, s);
		row.close = c.ok ? "holding" : c.why.slice(0, 40);
		const shut = await sim<Truth>("GET", "/sim/truth");
		const sb = shut.objects[0]!;
		row.touch_closed = touch(sb).join(" ");
		row.slid_cm = r1(Math.hypot(sb.x - lb.x, sb.y - lb.y) * 100);
		if (values.frames) {
			const look = await arm.frames(["wrist", "side"]);
			for (const [cam, f] of Object.entries(look.frames)) if (f) writeFileSync(`runs/grasp/seed${seed}.${cam}.jpg`, Buffer.from(f.data_b64, "base64"));
		}
		row.both = bodies(sb).has("gripper") && bodies(sb).has("moving_jaw_so101_v1");
		row.tilt_closed = sb.tilt_deg;
		await robot.move({ reach_cm: -GRASP.lift_pull_in_cm, height_cm: GRASP.lift_cm }).catch((e) => log.push(String(e)));
		await new Promise((res) => setTimeout(res, 800));
		const up = await sim<Truth>("GET", "/sim/truth");
		const ub = up.objects[0]!;
		row.touch_lifted = touch(ub).join(" ");
		row.held = ub.held;
		row.grasped = up.score.grasped;
		row.lifted = up.score.lifted;
	} catch (e) {
		row.error = (e as Error).message.slice(0, 160);
		const t = await sim<Truth>("GET", "/sim/truth");
		row.grasped = t.score.grasped;
		row.lifted = t.score.lifted;
	}
	rows.push(row);
	appendFileSync(values.out!, JSON.stringify(row) + "\n");
	console.log(JSON.stringify(row));
}
const n = rows.length;
const k = (f: (x: Record<string, unknown>) => boolean) => rows.filter(f).length;
console.log(`\n${label}: grasped ${k((x) => Boolean(x.grasped))}/${n}, lifted ${k((x) => Boolean(x.lifted))}/${n}, both jaws after close ${k((x) => Boolean(x.both))}/${n}, errors ${k((x) => Boolean(x.error))}`);
