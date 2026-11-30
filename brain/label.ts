#!/usr/bin/env node
/**
 * Turns recorded `valet do` runs into labelled eval steps (brain/eval.ts), with hindsight. For every step decision Jev
 * made, a judge model sees the picture Jev chose on, the facts, the skills that are ready on those facts today, and what
 * came next: the skill's result, Claude's checkpoint verdicts, the following steps and the pictures after. It names the
 * choices a careful operator would accept, whether the step is ambiguous, and why.
 *
 *   npm run label -- --runs <dir> [--frames <dir>] [--since <run id>] [--judge provider/model] [--effort <level>]
 *                    [--validate] [--only <id,id>] [--limit N] [--width N] [--dry]
 *
 * --runs is a runs directory (valet.sqlite and frames/), opened read-only. New items are appended to
 * runs/eval/auto.jsonl, skipping ids already there or in the hand-labelled runs/eval/steps.jsonl, and the decision
 * frames they need are copied into runs/frames. --validate judges the hand-labelled steps instead and reports how far
 * the judge agrees with the hand labels; nothing is written to auto.jsonl then.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";
import type { Api, Context, Model, ThinkingLevel } from "@earendil-works/pi-ai";
import type { Models } from "@earendil-works/pi-ai/models";
import { builtinModels } from "@earendil-works/pi-ai/providers/all";
import type { EntryRecord } from "@earendil-works/pi-durable";
import type { ArmState } from "./arm.ts";
import { loadConfig, loadEnv } from "./config.ts";
import type { JsonObject } from "./decision.ts";
import { CHOICE_ID, readySkills, type GoalStep } from "./director.ts";
import { pool, readLabelled, type Labelled } from "./eval.ts";
import { CLAIMS } from "./overseer.ts";
import { applyPrompts, readPrompts, type Prompts } from "./prompts.ts";
import { fileSink, listRuns, openStore, readRun, Recorder, StepEntry, TickEntry, type FrameRef, type RunState, type StepData, type TickData } from "./record.ts";
import { SKILLS, type Facts, type Skill } from "./skills.ts";
import { armFacts, WRIST_CONVENTION } from "./words.ts";

export const DEFAULT_JUDGE = "anthropic/claude-haiku-5-5";

/** A step labelled by a judge rather than by hand: who labelled it, when, from which runs. */
export interface AutoLabelled extends Labelled {
	provenance: { judge: string; at: string; runs: string; cost_usd: number };
}

interface Picture {
	label: string;
	sha256: string;
	width: number;
	height: number;
}

/** One recorded step decision, with everything the judge sees about it. */
export interface Decision {
	item: Omit<Labelled, "accepted" | "ambiguous" | "reason">;
	/** Today's skills that are ready on the recorded facts, worded as runs/prompts.json says. */
	offered: Skill[];
	pictures: Picture[];
	hindsight: JsonObject;
}

const ENDS: Record<string, string> = {
	done: "The goal is accomplished.",
	stuck: "The goal cannot be accomplished with these skills from here.",
};

/** How many steps after the decision the judge is told about. */
const LATER = 3;

const later = (s: StepData): JsonObject => ({ step: s.step, skill: s.skill, ...(s.amount !== null ? { amount: `${s.amount} ${s.unit ?? ""}`.trim() } : {}), ok: s.ok, result: s.why });

/** Every step decision in one run, in order. Steps where only one skill was ready never asked Jev and are left out. */
export function decisionsOf(runId: number, run: RunState, entries: readonly EntryRecord[], skills: readonly Skill[], prompts: Prompts): Decision[] {
	const ticks = entries.filter((e) => e.kind === TickEntry.kind).map((e) => e.data as TickData);
	const steps = entries.filter((e) => e.kind === StepEntry.kind).map((e) => e.data as StepData);
	const checkpoints = (run.checkpoints ?? []) as { kind: string; why: string; frames?: string[] }[];
	const decisions = ticks.filter((t) => t.role === "step" && !t.error && t.answers && t.tick !== null);
	return decisions.flatMap((t): Decision[] => {
		const state = t.state as JsonObject;
		const recorded = state.facts as unknown as Facts | undefined;
		/** Runs from before lift checked grips by sight have no grip_failed_check. */
		const facts = recorded && { ...recorded, grip_failed_check: recorded.grip_failed_check ?? false };
		const frame = (t.frames as FrameRef[]).find((f) => f.cam === "wrist") ?? (t.frames as FrameRef[])[0];
		if (!facts || !frame || typeof state.goal !== "string") return [];
		const task = t.task ?? "do";
		const n = t.tick!;
		const id = task === "do" ? `${runId}.${n}` : `${runId}.${task}.${n}`;
		const mine = steps.filter((s) => s.task === task);
		const outcome = mine.filter((s) => s.step === n);
		const after = mine.filter((s) => s.step > n && s.step <= n + LATER);
		const next = decisions.find((d) => (d.task ?? "do") === task && d.tick! > n);
		const pictures: Picture[] = [{ label: "A: the picture this decision was made on", sha256: frame.sha256, width: frame.width, height: frame.height }];
		const prev = decisions.findLast((d) => (d.task ?? "do") === task && d.tick! < n);
		const prevFrame = prev && (prev.frames as FrameRef[]).find((f) => f.cam === "wrist");
		if (prevFrame) pictures.push({ label: "P: the picture at the previous decision, before the last step ran (if A looks the same after a move, A is stale)", sha256: prevFrame.sha256, width: prevFrame.width, height: prevFrame.height });
		const verdict = outcome
			.filter((s) => s.skill.startsWith("claude:"))
			.map((s) => checkpoints.find((c) => s.why.endsWith(c.why)))
			.findLast((c) => c?.frames?.length);
		if (verdict) pictures.push({ label: `C: the picture Claude judged at its ${verdict.kind} checkpoint, after this step`, sha256: verdict.frames!.at(-1)!, width: frame.width, height: frame.height });
		const nextFrame = next && (next.frames as FrameRef[]).find((f) => f.cam === "wrist");
		if (nextFrame) pictures.push({ label: "B: the picture at the next decision, after this step ran", sha256: nextFrame.sha256, width: nextFrame.width, height: nextFrame.height });
		const criteria = ((t.questions as JsonObject)?.[CHOICE_ID] as JsonObject | undefined)?.criteria as JsonObject | undefined;
		const reading = t.reading as { action: string; p: number } | null;
		const held = typeof state.held === "string" && state.held !== "nothing" ? state.held : null;
		return [
			{
				item: {
					id,
					run: runId,
					tick: n,
					frame: { sha256: frame.sha256, width: frame.width, height: frame.height },
					state: { goal: state.goal, what: String(state.object ?? ""), held, arm: t.arm as unknown as ArmState, facts, recent: (t.recent ?? []) as unknown as GoalStep[] },
					offered_then: Object.keys(criteria ?? {}),
					jev_then: { choice: reading?.action ?? null, p: reading?.p ?? null },
				},
				offered: applyPrompts(readySkills(skills, facts), prompts),
				pictures,
				hindsight: {
					jev_chose: reading ? `${reading.action}${t.step ? ` (${t.step})` : ""} at p ${reading.p.toFixed(2)}` : "nothing readable",
					what_happened: outcome.map(later),
					steps_after: after.map(later),
					...(next ? {} : { run_ended: `${run.status}: ${run.summary ?? ""}` }),
				},
			},
		];
	});
}

const SYSTEM = `You label recorded steps of a small robot arm, an SO-101 with a two-jaw gripper and a camera on the wrist, \
for an offline eval of Jev, a fast vision model that picks each next step from a fixed set of code skills. For one \
recorded decision you get the picture Jev chose on, the facts code knew then, the skills that were ready, and, in \
hindsight, what Jev chose, what came of it and the pictures after. Say which choices a careful operator, looking at \
picture A with those facts, would accept as the next step.

How to judge:
- Judge the situation at decision time, and use hindsight to learn what picture A really showed. When the step taken \
went wrong (a descend refused for clutter or landing on another item, a close on nothing, a grip lift found was not \
the object, a picture that did not change after a move), that choice was wrong, and so is any other choice built on \
the same misreading. Do not approve whatever Jev picked: its choice is often wrong.
- Accept every choice a careful operator would be content to see next; usually there are several. Accept nothing \
that wastes or undoes progress or risks harm.
- What careful operators accept, by situation:
  - Not located: find_object (and open, if the jaws are shut from before).
  - Located, the jaws not yet above it: approach (and open, if the jaws are shut).
  - High above it, the object just right of and below the fixed jaw's tip with clear desk under the jaw: descend; a \
nudge toward that spot is fine too when the object is a little off it.
  - High above it, the fixed jaw over another item, or the object cut off at the picture's edge or far from the \
spot: the nudge that brings it to the spot (nudge_in when the bottom edge cuts it off), and find_object. Never descend.
  - Down low, the object not in the opening (beyond the jaw tips, under or left of the fixed jaw, out of view): \
raise, approach, find_object and line_up; a nudge only when it plainly brings the object into the opening. Never close.
  - Down low, the object in the opening as the aligned rule below says: close (line_up is fine too when it is borderline).
  - The jaws shut on nothing, or a close missed: open, raise, approach and find_object.
  - Gripper holding with the object visibly between the jaws: lift. Never open or re-find then.
  - Holding the object: carry it toward the goal's spot, lower it there, open to let go once it stands on the desk.
  - Set down where the goal says, jaws open: done (retreat is fine too).
  - find_object is fine when the located spot is shown to be stale or wrong (the object moved or fell, a close missed, \
the object is not where the jaws went); not merely because it never hurts. stuck is fine when the same step keeps \
failing the same way and nothing else on offer would help.
- Choose only from the names listed in skills, plus done and stuck.

ambiguous is rare, about one step in six: true only when picture A and the facts leave a careful operator in real \
doubt, because picture A is stale (unchanged after a move), the facts contradict the picture, or two choices that \
would not both be fine are a close call. A missed step in hindsight does not by itself make a step ambiguous.

Camera: ${WRIST_CONVENTION} High above the object after approach, an object in place to descend on shows just right \
of and below the fixed jaw's tip, with clear desk between. Down at gripping height: ${CLAIMS.aligned}

Reply with one JSON object and nothing else:
{"accepted": ["<choice>", ...], "ambiguous": true|false, "reason": "<one sentence: what picture A shows that settles it>"}`;

export interface Judgement {
	accepted: string[];
	ambiguous: boolean;
	reason: string;
	cost_usd: number;
}

export interface Judge {
	id: string;
	judge(d: Decision, frames: Recorder, log: Recorder): Promise<Judgement>;
}

export function makeJudge(models: Models, spec: string, effort?: ThinkingLevel): Judge {
	const i = spec.indexOf("/");
	const model = i > 0 ? (models.getModel(spec.slice(0, i), spec.slice(i + 1)) as Model<Api> | undefined) : undefined;
	if (!model) throw new Error(`no pi-ai chat model ${spec} (expected provider/model)`);
	if (!model.input.includes("image")) throw new Error(`${spec} does not take images`);
	return {
		id: effort ? `${spec}@${effort}` : spec,
		async judge(d, frames, log) {
			const s = d.item.state;
			const names = [...d.offered.map((k) => k.name), ...Object.keys(ENDS)];
			const text = JSON.stringify(
				{
					goal: s.goal,
					object: s.what,
					held: s.held ?? "nothing",
					...armFacts(s.arm),
					facts: s.facts,
					recent_steps: s.recent.map((r) => ({ skill: r.skill, ...(r.amount !== undefined ? { amount: r.amount } : {}), ok: r.ok, result: r.why })),
					skills: { ...Object.fromEntries(d.offered.map((k) => [k.name, k.amount ? `${k.says} (${k.amount.says})` : k.says])), ...ENDS },
					hindsight: d.hindsight,
					pictures: d.pictures.map((p) => p.label),
				},
				null,
				1,
			);
			const content: Extract<Context["messages"][number], { role: "user" }>["content"] = [{ type: "text", text }];
			for (const p of d.pictures) {
				const f = frames.loadFrame(p.sha256, "wrist", p);
				if (!f) continue;
				content.push({ type: "text", text: p.label });
				content.push({ type: "image", data: f.data_b64, mimeType: f.mime });
			}
			let request: unknown = null;
			const reply = await models.complete(model, { systemPrompt: SYSTEM, messages: [{ role: "user", content, timestamp: Date.now() }] }, {
				...(effort ? { reasoning: effort } : {}),
				onPayload: (payload: unknown) => {
					request = payload;
					return undefined;
				},
			} as never);
			const out = reply.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
			const cost_usd = reply.usage?.cost?.total ?? 0;
			await log.sink.append("valet.label", { id: d.item.id, judge: this.id, request: log.redact(request), response: log.redact(reply), cost_usd });
			if (reply.stopReason === "error" || reply.stopReason === "aborted") throw new Error(`${d.item.id}: ${spec}: ${reply.errorMessage ?? reply.stopReason}`);
			let raw: { accepted?: unknown; ambiguous?: unknown; reason?: unknown };
			try {
				raw = JSON.parse(out.slice(out.indexOf("{"), out.lastIndexOf("}") + 1));
			} catch {
				throw new Error(`${d.item.id}: the judge's reply is not JSON: ${out.slice(0, 200)}`);
			}
			const accepted = Array.isArray(raw.accepted) ? [...new Set(raw.accepted.filter((c): c is string => typeof c === "string" && names.includes(c)))] : [];
			if (!accepted.length) throw new Error(`${d.item.id}: the judge accepted nothing on offer: ${out.slice(0, 200)}`);
			return { accepted, ambiguous: raw.ambiguous === true, reason: String(raw.reason ?? ""), cost_usd };
		},
	};
}

/** How far a judge agrees with the hand labels, on the choices that are on offer today (the ones the eval scores). */
export interface Agreement {
	n: number;
	/** Same accepted set. */
	exact: number;
	/** Mean of |hand ∩ judge| / |hand ∪ judge|. */
	jaccard: number;
	/** Of the choices the judge accepted, the share the hand labels accept too; extra accepts flatter Jev. */
	precision: number;
	/** Of the choices the hand labels accept, the share the judge accepts too. */
	recall: number;
	/** Jev's recorded choice is scored the same way under both labels. */
	jevScoredSame: number;
	ambiguousSame: number;
	/** hand/judge ambiguous: both, hand only, judge only. */
	ambiguous: { both: number; handOnly: number; judgeOnly: number };
	cost_usd: number;
}

export interface Compared {
	id: string;
	hand: string[];
	judge: string[];
	handAmbiguous: boolean;
	judgeAmbiguous: boolean;
	jev: string | null;
	handReason: string;
	judgeReason: string;
	cost_usd: number;
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;

export function agreement(rows: readonly Compared[]): Agreement {
	let exact = 0, jaccard = 0, both = 0, judged = 0, handed = 0, jev = 0, amb = 0, cost = 0;
	const ambiguous = { both: 0, handOnly: 0, judgeOnly: 0 };
	for (const r of rows) {
		const h = new Set(r.hand);
		const j = new Set(r.judge);
		const common = r.judge.filter((c) => h.has(c)).length;
		const union = new Set([...h, ...j]).size;
		if (common === h.size && common === j.size) exact++;
		jaccard += union ? common / union : 1;
		both += common;
		judged += j.size;
		handed += h.size;
		if (r.jev === null || h.has(r.jev) === j.has(r.jev)) jev++;
		if (r.handAmbiguous === r.judgeAmbiguous) amb++;
		if (r.handAmbiguous && r.judgeAmbiguous) ambiguous.both++;
		else if (r.handAmbiguous) ambiguous.handOnly++;
		else if (r.judgeAmbiguous) ambiguous.judgeOnly++;
		cost += r.cost_usd;
	}
	const n = rows.length || 1;
	return {
		n: rows.length,
		exact: r3(exact / n),
		jaccard: r3(jaccard / n),
		precision: r3(both / (judged || 1)),
		recall: r3(both / (handed || 1)),
		jevScoredSame: r3(jev / n),
		ambiguousSame: r3(amb / n),
		ambiguous,
		cost_usd: Math.round(cost * 10000) / 10000,
	};
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function agreementText(name: string, a: Agreement): string {
	return `${name.padEnd(10)} n ${String(a.n).padStart(3)}  exact ${pct(a.exact)}  jaccard ${a.jaccard.toFixed(2)}  precision ${pct(a.precision)}  recall ${pct(a.recall)}  jev scored same ${pct(a.jevScoredSame)}  ambiguous same ${pct(a.ambiguousSame)} (both ${a.ambiguous.both}, hand only ${a.ambiguous.handOnly}, judge only ${a.ambiguous.judgeOnly})  $${(a.cost_usd / (a.n || 1)).toFixed(4)}/label`;
}

/** Runs the judge prompt was written against; the hand labels from later runs are held out. */
const TUNED_BEFORE = 2400;

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			runs: { type: "string" },
			frames: { type: "string" },
			since: { type: "string" },
			judge: { type: "string" },
			effort: { type: "string" },
			validate: { type: "boolean" },
			only: { type: "string" },
			limit: { type: "string" },
			width: { type: "string" },
			dry: { type: "boolean" },
			config: { type: "string" },
			out: { type: "string" },
		},
	});
	loadEnv();
	const config = loadConfig(values.config);
	const here = config.runsDir;
	const source = values.runs ?? here;
	const sourceFrames = new Recorder(values.frames ?? join(source, "frames"), { append: async () => {} });
	const since = Number(values.since ?? 0);
	const hand = existsSync(join(here, "eval", "steps.jsonl")) ? readLabelled(join(here, "eval", "steps.jsonl")) : [];
	const handIds = new Map(hand.map((h) => [h.id, h]));
	const outFile = values.out ?? join(here, "eval", "auto.jsonl");
	const done = new Set(existsSync(outFile) ? readLabelled(outFile).map((i) => i.id) : []);

	const prompts = readPrompts(here);
	const store = await openStore(source, { readOnly: true });
	const decisions: Decision[] = [];
	try {
		for (const r of await listRuns(store)) {
			if (r.kind !== "do" || r.conversationId < since) continue;
			const { run, entries } = await readRun(store, r.conversationId);
			decisions.push(...decisionsOf(r.conversationId, run, entries, SKILLS, prompts));
		}
	} finally {
		await store.close();
	}
	const objects = new Map<string, number>();
	for (const d of decisions) objects.set(d.item.state.what, (objects.get(d.item.state.what) ?? 0) + 1);
	console.log(`${decisions.length} step decisions in ${new Set(decisions.map((d) => d.item.run)).size} runs from ${source}: ${[...objects].map(([w, n]) => `${n} ${w}`).join(", ")}`);

	let todo = values.validate ? decisions.filter((d) => handIds.has(d.item.id)) : decisions.filter((d) => !handIds.has(d.item.id) && !done.has(d.item.id));
	if (values.only) todo = todo.filter((d) => values.only!.split(",").includes(d.item.id));
	todo = todo.filter((d) => sourceFrames.loadFrame(d.item.frame.sha256, "wrist", d.item.frame) !== undefined);
	if (values.limit) todo = todo.slice(0, Number(values.limit));
	console.log(values.validate ? `${todo.length} of them are hand-labelled` : `${todo.length} not yet labelled (${handIds.size} by hand, ${done.size} in ${outFile})`);
	if (values.dry || !todo.length) return 0;

	const judge = makeJudge(builtinModels(), values.judge ?? DEFAULT_JUDGE, values.effort as ThinkingLevel | undefined);
	const stamp = new Date().toISOString().replace(/[:.]/g, "-");
	const log = new Recorder(join(here, "frames"), fileSink(join(here, "eval", "log", `label-${stamp}.jsonl`)));
	const failed: string[] = [];
	const t0 = performance.now();
	const at = new Date().toISOString();
	mkdirSync(dirname(outFile), { recursive: true });
	const judged = await pool(todo, Number(values.width ?? 6), async (d) => {
		try {
			const j = await judge.judge(d, sourceFrames, log);
			if (!values.validate) {
				/** Appended as each comes in, so an interrupted run keeps what it paid for; the eval needs only frame A. */
				log.saveBytes(readFileSync(join(sourceFrames.framesDir, `${d.item.frame.sha256}.jpg`)));
				const item: AutoLabelled = { ...d.item, accepted: j.accepted, ambiguous: j.ambiguous, reason: j.reason, provenance: { judge: judge.id, at, runs: source, cost_usd: j.cost_usd } };
				appendFileSync(outFile, `${JSON.stringify(item)}\n`);
			}
			return { d, j };
		} catch (e) {
			failed.push((e as Error).message);
			return null;
		}
	});
	const ok = judged.filter((x): x is NonNullable<typeof x> => x !== null);
	console.log(`${ok.length} judged by ${judge.id} in ${((performance.now() - t0) / 1000).toFixed(0)} s${failed.length ? `; ${failed.length} failed:\n  ${failed.join("\n  ")}` : ""}`);

	if (values.validate) {
		const rows: Compared[] = ok.flatMap(({ d, j }) => {
			const h = handIds.get(d.item.id)!;
			const allowed = new Set([...d.offered.map((k) => k.name), ...Object.keys(ENDS)]);
			const handNow = h.accepted.filter((c) => allowed.has(c));
			if (!handNow.length) return [];
			return [{ id: d.item.id, hand: handNow, judge: j.accepted, handAmbiguous: h.ambiguous, judgeAmbiguous: j.ambiguous, jev: d.item.jev_then.choice && allowed.has(d.item.jev_then.choice) ? d.item.jev_then.choice : null, handReason: h.reason, judgeReason: j.reason, cost_usd: j.cost_usd }];
		});
		const tuned = rows.filter((r) => Number(r.id.split(".")[0]) < TUNED_BEFORE);
		const held = rows.filter((r) => Number(r.id.split(".")[0]) >= TUNED_BEFORE);
		const result = { judge: judge.id, at: stamp, all: agreement(rows), tuned: agreement(tuned), heldOut: agreement(held), rows };
		console.log(`agreement with the hand labels, on the choices on offer today (${ok.length - rows.length} with no hand-accepted choice on offer left out):`);
		console.log(agreementText("all", result.all));
		console.log(agreementText(`runs<${TUNED_BEFORE}`, result.tuned));
		console.log(agreementText("held out", result.heldOut));
		const file = join(here, "eval", `judge-${judge.id.replace(/[/@]/g, "_")}-${stamp}.json`);
		writeFileSync(file, `${JSON.stringify(result, null, 1)}\n`);
		console.log(`rows in ${file}`);
		return failed.length ? 1 : 0;
	}

	console.log(`appended ${ok.length} to ${outFile}`);
	return failed.length ? 1 : 0;
}

if (import.meta.main)
	main().then(
		(code) => process.stdout.write("", () => process.exit(code)),
		(e) => {
			console.error(`label: ${(e as Error).message}`);
			process.exit(1);
		},
	);
