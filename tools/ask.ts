#!/usr/bin/env node
/**
 * Asks the decision model a file of questions about saved pictures, to try words on frames whose truth is known.
 *
 *   node tools/ask.ts <questions.json> <picture.jpg>...
 */
import { readFileSync } from "node:fs";
import { loadConfig, loadEnv } from "../brain/config.ts";
import { makeDecider, type Question } from "../brain/decision.ts";
import { chatModels } from "../brain/models.ts";

const [file, ...pictures] = process.argv.slice(2);
if (!file || !pictures.length) throw new Error("node tools/ask.ts <questions.json> <picture.jpg>...");
loadEnv();
const config = loadConfig();
const decider = await makeDecider(config.decider.kind, { config, chat: chatModels(config) });
const questions = JSON.parse(readFileSync(file, "utf8")) as Record<string, Question>;
const r2 = (v: number) => Math.round(v * 100) / 100;
for (const p of pictures) {
	const data_b64 = readFileSync(p).toString("base64");
	const out: string[] = [];
	for (const [id, q] of Object.entries(questions)) {
		const a = (await decider.decide({ state: { camera: config.viewpoints.wrist }, images: { wrist: { cam: "wrist", t_capture: 0, age_ms: 0, sha256: p, width: 0, height: 0, mime: "image/jpeg", data_b64, upright: true } }, questions: { [id]: q } }, { role: "ask" }))[id]!;
		out.push(`${id}: ${a.type === "bool" ? r2(a.probability) : a.type === "choice" ? Object.entries(a.probabilities).map(([k, v]) => `${k} ${r2(v)}`).join(" ") : r2(a.score)}`);
	}
	console.log(`${p.split("/").slice(-1)[0]}  ${out.join(" | ")}`);
}
