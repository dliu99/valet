#!/usr/bin/env node
/**
 * SAM 3 on every frame of the labelled eval set, through a running armd (`valet-armd serve --fake`), cached per frame
 * under runs/sam/<sha>.json. Writes three copies of the set for `npm run eval -- --set <file>`:
 *   steps.sam-facts.jsonl    the mask's facts (brain/skills.ts maskFacts) added to each step's facts;
 *   steps.sam-overlay.jsonl  the frame swapped for one with the mask outlined (the outlined JPEG goes in runs/frames);
 *   steps.sam-both.jsonl     both.
 * The mask is placed with the step's recorded joints (armd /locate with `joints`), as the live run places it.
 *
 *   node tools/samfacts.ts [--set runs/eval/steps.jsonl] [--prompt "<what SAM looks for>" --tag <name>]
 * --prompt replaces each step's object name; --tag names the sets steps.sam-<tag>-facts.jsonl and so on.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import type { Located, Segment } from "../brain/arm.ts";
import { loadConfig } from "../brain/config.ts";
import { readLabelled, type Labelled } from "../brain/eval.ts";
import { placeMask } from "../brain/program.ts";
import { GRASP, maskFacts } from "../brain/skills.ts";

const { values } = parseArgs({ options: { set: { type: "string" }, config: { type: "string" }, prompt: { type: "string" }, tag: { type: "string" } } });
const config = loadConfig(values.config);
const runs = config.runsDir;
const set = values.set ?? join(runs, "eval", "steps.jsonl");
const cacheDir = join(runs, "sam");
mkdirSync(cacheDir, { recursive: true });

const post = async <T>(path: string, body: unknown): Promise<T> => {
	const res = await fetch(config.armdUrl + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
	const data = (await res.json()) as T & { error?: string };
	if (!res.ok) throw new Error(`armd ${path}: ${data.error ?? res.status}`);
	return data;
};

interface Cached {
	results: Record<string, Segment>;
	overlay: Record<string, string | null>;
	ms: Record<string, number>;
}

/** SAM's answer for one frame and prompt, from the cache or from armd. */
async function sam(item: Labelled, what: string): Promise<{ seg: Segment; overlay: string | null; ms: number }> {
	const sha = item.frame.sha256;
	const file = join(cacheDir, `${sha}.json`);
	const cached: Cached = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : { results: {}, overlay: {}, ms: {} };
	if (!(what in cached.results)) {
		const image = readFileSync(join(runs, "frames", `${sha}.jpg`)).toString("base64");
		const r = await post<{ results: Record<string, Segment>; ms: number; overlay?: { sha256: string; data_b64: string } }>("/segment", {
			prompts: [what],
			image,
			wrist_roll_deg: item.state.arm.joints.wrist_roll,
			overlay: true,
		});
		cached.results[what] = r.results[what]!;
		cached.ms[what] = r.ms;
		cached.overlay[what] = r.overlay?.sha256 ?? null;
		if (r.overlay) writeFileSync(join(runs, "frames", `${r.overlay.sha256}.jpg`), Buffer.from(r.overlay.data_b64, "base64"));
		writeFileSync(file, JSON.stringify(cached));
	}
	return { seg: cached.results[what]!, overlay: cached.overlay[what] ?? null, ms: cached.ms[what] ?? 0 };
}

const items = readLabelled(set);
const facts: Labelled[] = [];
const overlay: Labelled[] = [];
const both: Labelled[] = [];
let found = 0;
let whole = 0;
const ms: number[] = [];
for (const item of items) {
	const s = item.state;
	const { seg, overlay: ov, ms: t } = await sam(item, values.prompt ?? s.what);
	ms.push(t);
	if (seg.found) found++;
	if (seg.found && seg.whole) whole++;
	const joints = s.arm.joints;
	const locate = (u: number, v: number, aspect: number, height_m: number) => post<Located>("/locate", { u, v, aspect, height_m, joints });
	const placed = await placeMask(seg, item.frame, GRASP.mid_height_cm, locate);
	const withFacts = s.facts.object_held ? s.facts : { ...s.facts, object_mask: maskFacts(placed, s.arm) };
	const outlined = ov ? { ...item.frame, sha256: ov } : item.frame;
	facts.push({ ...item, state: { ...s, facts: withFacts } });
	overlay.push({ ...item, frame: outlined });
	both.push({ ...item, frame: outlined, state: { ...s, facts: withFacts } });
	console.log(`${item.id}\t${seg.found ? `score ${seg.score} ${seg.whole ? "whole" : `cut ${seg.touches.join("+")}`}` : `not found (${seg.score})`}\t${JSON.stringify(withFacts.object_mask ?? "held")}`);
}
const out = (name: string, rows: Labelled[]) => writeFileSync(join(runs, "eval", values.tag ? name.replace("sam-", `sam-${values.tag}-`) : name), rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
out("steps.sam-facts.jsonl", facts);
out("steps.sam-overlay.jsonl", overlay);
out("steps.sam-both.jsonl", both);
ms.sort((a, b) => a - b);
console.log(`\n${items.length} steps: mask found on ${found}, whole on ${whole}; SAM ${ms[Math.floor(ms.length / 2)]} ms median, ${ms[Math.floor(ms.length * 0.9)]} ms p90 per frame (504 px)`);
