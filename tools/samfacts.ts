#!/usr/bin/env node
/**
 * SAM 3 on every frame of the labelled eval set, through a running armd (`valet-armd serve --fake`), cached per frame
 * under runs/sam/<sha>.json, and a copy of the set with plain facts from the mask added to each step's facts
 * (`object_mask`: where the object sits around the fixed jaw, in cm), for `npm run eval -- --set <file>`. The mask is
 * placed with the step's recorded joints (armd /locate with `joints`), as a live run would place it.
 *
 * Measured 2026-11-29 (Jev, --repeat 3, 144 steps): top-1 71.3% without the facts, 71.1% with them (goal's name as
 * the prompt), 71.3% ("bottle"), 68-70% for variants; the mask outlined on the frame scored 63.9%. So live runs do
 * not use them. Rerun this when the deciders, the camera fit or the labels change.
 *
 *   node tools/samfacts.ts [--set runs/eval/steps.jsonl] [--prompt "<what SAM looks for>"] [--out steps.sam-facts.jsonl]
 * --prompt replaces each step's object name.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { armClient, type Segment } from "../brain/arm.ts";
import { loadConfig } from "../brain/config.ts";
import { readLabelled, type Labelled } from "../brain/eval.ts";
import { OPEN_GAP_CM, placeMask, type Placed } from "../brain/program.ts";
import { GRASP } from "../brain/skills.ts";

const DEG = 180 / Math.PI;

const { values } = parseArgs({ options: { set: { type: "string" }, config: { type: "string" }, prompt: { type: "string" }, out: { type: "string" } } });
const config = loadConfig(values.config);
const runs = config.runsDir;
const set = values.set ?? join(runs, "eval", "steps.jsonl");
const cacheDir = join(runs, "sam");
mkdirSync(cacheDir, { recursive: true });

const arm = armClient(config.armdUrl);

/** Plain facts from SAM 3's mask of the object, in cm around the fixed jaw's tip (the arm's grasp point). */
type MaskFacts = {
	object_in_picture: boolean;
	/** The picture edges the mask runs into: the object goes on past them. */
	object_cut_off_by: string;
	/** Sideways, at the object's middle height: positive is to the jaw's right, toward the opening. */
	object_left_side_right_of_fixed_jaw_cm?: number;
	object_middle_right_of_fixed_jaw_cm?: number;
	/** Along the jaws' reach: positive means the jaw tips reach past the object's middle, away from the base. */
	jaw_tips_past_object_middle_cm?: number;
	/** The object's middle is in the opening right of the fixed jaw, and the tips reach past it. */
	object_in_jaw_opening?: boolean;
};

/** What placeMask gives for one mask: the stats facts are read from. */
interface SeenMask {
	found: boolean;
	whole?: boolean;
	touches?: readonly string[];
	centre?: Placed;
	leftmost?: Placed;
	rightmost?: Placed;
}

/**
 * The mask's facts around the fixed jaw's tip at `arm`. A side the mask cuts off at the picture's edge is not the
 * object's side, so it is left out.
 */
function maskFacts(m: SeenMask, arm: { pan_deg: number; reach_m: number }): MaskFacts {
	if (!m.found) return { object_in_picture: false, object_cut_off_by: "nothing" };
	const touches = m.touches ?? [];
	const tip = { pan_deg: arm.pan_deg, reach_cm: arm.reach_m * 100 };
	const around = (p: Placed) => {
		if (!p) return null;
		const a = (p.pan_deg - tip.pan_deg) / DEG;
		return { right: p.reach_cm * Math.sin(a), out: p.reach_cm * Math.cos(a) - tip.reach_cm };
	};
	const left = touches.includes("left") ? null : around(m.leftmost ?? null);
	const right = touches.includes("right") ? null : around(m.rightmost ?? null);
	const centre = around(m.centre ?? null);
	const middle = left && right ? (left.right + right.right) / 2 : centre?.right;
	const past = centre ? -centre.out : undefined;
	const half = (v: number) => Math.round(v * 2) / 2;
	return {
		object_in_picture: true,
		object_cut_off_by: touches.length ? touches.map((t) => `the ${t} edge`).join(" and ") : "nothing",
		...(left ? { object_left_side_right_of_fixed_jaw_cm: half(left.right) } : {}),
		...(middle !== undefined ? { object_middle_right_of_fixed_jaw_cm: half(middle) } : {}),
		...(past !== undefined ? { jaw_tips_past_object_middle_cm: half(past) } : {}),
		...(middle !== undefined && past !== undefined ? { object_in_jaw_opening: middle > 1 && middle < OPEN_GAP_CM - 1 && past >= -1 && past < 6 } : {}),
	};
}

interface Cached {
	results: Record<string, Segment>;
	ms: Record<string, number>;
}

/** SAM's answer for one frame and prompt, from the cache or from armd. */
async function sam(item: Labelled, what: string): Promise<{ seg: Segment; ms: number }> {
	const sha = item.frame.sha256;
	const file = join(cacheDir, `${sha}.json`);
	const cached: Cached = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : { results: {}, ms: {} };
	if (!(what in cached.results)) {
		const image = readFileSync(join(runs, "frames", `${sha}.jpg`)).toString("base64");
		const r = await arm.segment([what], { image, wrist_roll_deg: item.state.arm.joints.wrist_roll });
		cached.results[what] = r.results[what]!;
		cached.ms[what] = r.ms;
		writeFileSync(file, JSON.stringify(cached));
	}
	return { seg: cached.results[what]!, ms: cached.ms[what] ?? 0 };
}

const items = readLabelled(set);
const rows: string[] = [];
let found = 0;
let whole = 0;
const ms: number[] = [];
for (const item of items) {
	const s = item.state;
	const { seg, ms: t } = await sam(item, values.prompt ?? s.what);
	ms.push(t);
	if (seg.found) found++;
	if (seg.found && seg.whole) whole++;
	const placed = await placeMask(seg, item.frame, GRASP.mid_height_cm, (u, v, aspect, h) => arm.locate(u, v, aspect, h, s.arm.joints));
	const mask = s.facts.object_held ? null : maskFacts(placed, s.arm);
	rows.push(JSON.stringify(mask ? { ...item, state: { ...s, facts: { ...s.facts, object_mask: mask } } } : item));
	console.log(`${item.id}\t${seg.found ? `score ${seg.score} ${seg.whole ? "whole" : `cut ${seg.touches.join("+")}`}` : `not found (${seg.score})`}\t${JSON.stringify(mask ?? "held")}`);
}
const file = join(runs, "eval", values.out ?? "steps.sam-facts.jsonl");
writeFileSync(file, `${rows.join("\n")}\n`);
ms.sort((a, b) => a - b);
console.log(`\n${items.length} steps: mask found on ${found}, whole on ${whole}; SAM ${ms[Math.floor(ms.length / 2)]} ms median, ${ms[Math.floor(ms.length * 0.9)]} ms p90 per frame; wrote ${file}`);
