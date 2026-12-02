import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Skill } from "./skills.ts";

/**
 * The words the decider reads, frozen for a run. A target is `choice` (the question asking for the next skill), a
 * skill's name (what it says it does), or `<skill>.amount` (its how-far question). runs/prompts.json overrides the
 * defaults; a person or the offline optimizer writes it, never a run. The judge's rewordings go to runs/proposals.jsonl.
 */
export const CHOICE_TARGET = "choice";
export const DEFAULT_CHOICE =
	"Which one skill should the robot arm run next toward `goal`? Judge from `images.wrist` together with `facts` (what the arm's own sensors and earlier looks established) and `recent_steps`.";

/** A rewrite in prompts.json's history: who made it, and the text it replaced. */
export interface PromptEdit {
	target: string;
	text: string;
	reason: string;
	at: number;
	run?: number;
	checkpoint?: string;
	was?: string;
}

export interface Prompts {
	texts: Record<string, string>;
	history: PromptEdit[];
	/** Multipliers on one decider's choice probabilities (`model` is its DecisionModel id), fitted offline. */
	weights?: { model: string; skills: Record<string, number> };
}

export interface EditProposal {
	target: string;
	text: string;
	reason: string;
}

const FILE = "prompts.json";
const PROPOSALS = "proposals.jsonl";
const MAX_TEXT = 400;

export function readPrompts(runsDir: string): Prompts {
	const file = join(runsDir, FILE);
	if (!existsSync(file)) return { texts: {}, history: [] };
	const p = JSON.parse(readFileSync(file, "utf8")) as Partial<Prompts>;
	return { texts: p.texts ?? {}, history: p.history ?? [], ...(p.weights ? { weights: p.weights } : {}) };
}

/** Every target and the text the decider reads for it now. */
export function currentTexts(skills: readonly Skill[], p: Prompts): Record<string, string> {
	const out: Record<string, string> = { [CHOICE_TARGET]: p.texts[CHOICE_TARGET] ?? DEFAULT_CHOICE };
	for (const k of skills) {
		out[k.name] = p.texts[k.name] ?? k.says;
		if (k.amount) out[`${k.name}.amount`] = p.texts[`${k.name}.amount`] ?? k.amount.says;
	}
	return out;
}

/** The skills as the decider reads them, with prompts.json's texts in place. */
export function applyPrompts(skills: readonly Skill[], p: Prompts): Skill[] {
	return skills.map((k) => ({
		...k,
		says: p.texts[k.name] ?? k.says,
		...(k.amount ? { amount: { ...k.amount, says: p.texts[`${k.name}.amount`] ?? k.amount.says } } : {}),
	}));
}

/** Offline only (brain/eval.ts, a person): applies edits to known targets and saves prompts.json; returns why each refused one was. */
export function savePromptEdits(runsDir: string, skills: readonly Skill[], edits: readonly Omit<PromptEdit, "at" | "was">[]): string[] {
	const p = readPrompts(runsDir);
	const now = currentTexts(skills, p);
	const refused: string[] = [];
	for (const e of edits) {
		const text = e.text?.trim() ?? "";
		if (!(e.target in now)) refused.push(`${e.target}: no such target (targets: ${Object.keys(now).join(", ")})`);
		else if (!text || text.length > MAX_TEXT) refused.push(`${e.target}: the text must be 1 to ${MAX_TEXT} characters`);
		else {
			p.history.push({ ...e, text, at: Date.now(), was: now[e.target] });
			p.texts[e.target] = text;
			now[e.target] = text;
		}
	}
	writeFileSync(join(runsDir, FILE), `${JSON.stringify(p, null, 1)}\n`);
	return refused;
}

/**
 * Appends a judge's rewordings of known targets to runs/proposals.jsonl, one line each, for the offline optimizer to
 * test on recorded runs. `now` is every target's text as the run reads it. Returns the targets logged, and why each
 * other one was refused.
 */
export function proposeEdits(runsDir: string, now: Record<string, string>, edits: readonly EditProposal[], from: { run: number; checkpoint: string; n: number; judge: string }): { proposed: string[]; refused: string[] } {
	if (!edits.length) return { proposed: [], refused: [] };
	const proposed: string[] = [];
	const refused: string[] = [];
	let lines = "";
	for (const e of edits) {
		const text = e.text.trim();
		if (!(e.target in now)) refused.push(`${e.target}: no such target (targets: ${Object.keys(now).join(", ")})`);
		else if (!text || text.length > MAX_TEXT) refused.push(`${e.target}: the text must be 1 to ${MAX_TEXT} characters`);
		else {
			lines += `${JSON.stringify({ at: Date.now(), run: from.run, checkpoint: from.checkpoint, n: from.n, target: e.target, text, reason: e.reason, was: now[e.target], judge: from.judge })}\n`;
			proposed.push(e.target);
		}
	}
	if (lines) appendFileSync(join(runsDir, PROPOSALS), lines);
	return { proposed, refused };
}
