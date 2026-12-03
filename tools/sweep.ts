#!/usr/bin/env node
/**
 * How the decision model's answers change as the arm moves along one axis: the response curve a step-toward-the-best
 * search would climb. Sweeps the spoon tips (or the spoons' opening) from the pose the arm is in, saves the wrist
 * frame at each stop, and asks every question in a questions file about it.
 *
 *   node tools/sweep.ts --axis side|reach|height|open --from=-4 --to 4 --step 1 [--questions tools/sweep-questions.json]
 *                       [--sides 320,640] [--out runs/sweeps/<name>]
 *   node tools/sweep.ts --reask runs/sweeps/<name> [--questions file] [--sides 320]
 *
 * side, reach and height are cm from the starting pose (side: toward the arm's right); open is percent of the gripper's
 * travel from the starting opening. --reask asks the saved frames again, so words can be tried without the arm.
 * Needs armd with allow_motion, and the decider of valet.toml.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { armClient, type Frame } from "../brain/arm.ts";
import { loadConfig, loadEnv } from "../brain/config.ts";
import { makeDecider, type Answer, type Question } from "../brain/decision.ts";
import { chatModels } from "../brain/models.ts";
import { SETTLE_MS } from "../brain/program.ts";

const { values: a } = parseArgs({
	options: { axis: { type: "string" }, from: { type: "string" }, to: { type: "string" }, step: { type: "string" }, questions: { type: "string" }, sides: { type: "string" }, out: { type: "string" }, reask: { type: "string" }, config: { type: "string" } },
});
loadEnv();
const config = loadConfig(a.config);
const decider = await makeDecider(config.decider.kind, { config, chat: chatModels(config) });
const questions = JSON.parse(readFileSync(a.questions ?? new URL("./sweep-questions.json", import.meta.url), "utf8")) as Record<string, Question>;
const sides = (a.sides ?? String(decider.caps.maxSide)).split(",").map(Number);
const r2 = (v: number) => Math.round(v * 100) / 100;

/** One answer as numbers: yes for a bool, each option for a choice, the score for a score. */
const numbers = (x: Answer): Record<string, number> => (x.type === "bool" ? { yes: r2(x.probability) } : x.type === "choice" ? Object.fromEntries(Object.entries(x.probabilities).map(([k, p]) => [k, r2(p)])) : { score: r2(x.score) });

async function ask(frame: Frame): Promise<Record<string, Record<string, number>>> {
	// One question a call: h2o reads each question in its own pass anyway, and answers must not lean on each other.
	const out: Record<string, Record<string, number>> = {};
	for (const [id, q] of Object.entries(questions)) {
		const got = await decider.decide({ state: { camera: config.viewpoints.wrist }, images: { wrist: frame }, questions: { [id]: q } }, { role: "ask" });
		out[id] = numbers(got[id]!);
	}
	return out;
}

const show = (at: number, side: number, answers: Record<string, Record<string, number>>) =>
	console.log(`${String(at).padStart(6)} @${side}px  ${Object.entries(answers).map(([id, n]) => `${id}: ${Object.entries(n).map(([k, v]) => (k === "yes" || k === "score" ? v : `${k} ${v}`)).join(" ")}`).join(" | ")}`);

if (a.reask) {
	const rows = readFileSync(join(a.reask, "rows.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l) as { at: number; frames: Record<string, string> });
	for (const row of rows)
		for (const side of sides) {
			const file = row.frames[String(side)];
			if (!file) continue;
			const data_b64 = readFileSync(join(a.reask, file)).toString("base64");
			show(row.at, side, await ask({ cam: "wrist", t_capture: 0, age_ms: 0, sha256: file, width: side, height: side, mime: "image/jpeg", data_b64, upright: true }));
		}
	process.exit(0);
}

const axis = a.axis as "side" | "reach" | "height" | "open";
if (!["side", "reach", "height", "open"].includes(axis) || !a.from || !a.to || !a.step) throw new Error("--axis side|reach|height|open --from <n> --to <n> --step <n>");
const [from, to, step] = [Number(a.from), Number(a.to), Math.abs(Number(a.step))];
const out = a.out ?? join(config.runsDir, "sweeps", `${axis}-${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}`);
mkdirSync(out, { recursive: true });
const arm = armClient(config.armdUrl);
const start = await arm.state();
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const go = async (at: number) => {
	if (axis === "open") return arm.act({ kind: "grip", to: "open", pct: start.gripper_pct + at });
	return arm.act({
		kind: "to",
		pan_deg: start.pan_deg + (axis === "side" ? (at / (start.reach_m * 100)) * (180 / Math.PI) : 0),
		reach_m: start.reach_m + (axis === "reach" ? at / 100 : 0),
		height_m: start.height_m + (axis === "height" ? at / 100 : 0),
		pitch_deg: start.pitch_deg,
		roll_deg: start.roll_deg,
		speed_dps: 15,
	});
};
console.log(`sweep ${axis} ${from}..${to} by ${step} from pan ${start.pan_deg}°, reach ${r2(start.reach_m * 100)} cm, height ${r2(start.height_m * 100)} cm, opening ${start.gripper_pct}%; ${decider.id}; frames in ${out}`);
writeFileSync(join(out, "start.json"), JSON.stringify({ axis, start, questions }, null, 1));
try {
	for (let at = from; (to >= from ? at <= to + 1e-9 : at >= to - 1e-9); at += to >= from ? step : -step) {
		const moved = await go(r2(at));
		if (!moved.ok) console.log(`${r2(at)}: ${moved.refused ?? moved.stopped}`);
		await sleep(SETTLE_MS + 200);
		const frames: Record<string, string> = {};
		for (const side of [...new Set([...sides, 768])]) {
			const f = (await arm.frames(["wrist"], side)).frames.wrist;
			if (!f) throw new Error("no wrist frame");
			frames[String(side)] = `${axis}${r2(at)}_${side}.jpg`;
			writeFileSync(join(out, frames[String(side)]!), Buffer.from(f.data_b64, "base64"));
			if (!sides.includes(side)) continue;
			const answers = await ask(f);
			show(r2(at), side, answers);
			writeFileSync(join(out, "rows.jsonl"), `${JSON.stringify({ at: r2(at), side, frames, answers })}\n`, { flag: "a" });
		}
		if (!existsSync(join(out, "rows.jsonl"))) writeFileSync(join(out, "rows.jsonl"), "");
	}
} finally {
	// Back to where it started, so sweeps along other axes begin from the same pose.
	await go(0);
}
