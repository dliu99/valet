import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Skill } from "./skills.ts";

/**
 * The words a decider reads, tuned offline (`npm run eval -- --save`). A target is `choice` (the question asking for the
 * next skill), a skill's name (what it says it does), or `<skill>.amount` (its how-far question). runs/prompts.json holds
 * shared `texts` and, under `deciders.<decider id>.texts`, words tuned for one decider that override the shared ones for
 * it alone, since deciders are calibrated differently.
 */
export const CHOICE_TARGET = "choice";
export const DEFAULT_CHOICE =
	"Which one skill should the robot arm run next toward `goal`? Judge from `images.wrist` together with `facts` (what the arm's own sensors and earlier looks established) and `recent_steps`.";

export interface PromptEdit {
	target: string;
	/** Set when the edit went to one decider's own words. */
	decider?: string;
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
}

/** runs/prompts.json as stored. */
export interface PromptsFile extends Prompts {
	deciders: Record<string, { texts: Record<string, string> }>;
}

const FILE = "prompts.json";
const MAX_TEXT = 400;

export function readPromptsFile(runsDir: string): PromptsFile {
	const file = join(runsDir, FILE);
	if (!existsSync(file)) return { texts: {}, history: [], deciders: {} };
	const p = JSON.parse(readFileSync(file, "utf8")) as Partial<PromptsFile>;
	return { texts: p.texts ?? {}, history: p.history ?? [], deciders: p.deciders ?? {} };
}

/** The words `decider` reads: the shared texts with its own in place. */
export function readPrompts(runsDir: string, decider?: string): Prompts {
	const p = readPromptsFile(runsDir);
	return { texts: { ...p.texts, ...(decider ? p.deciders[decider]?.texts : {}) }, history: p.history };
}

/** Every target and the text Jev reads for it now. */
export function currentTexts(skills: readonly Skill[], p: Prompts): Record<string, string> {
	const out: Record<string, string> = { [CHOICE_TARGET]: p.texts[CHOICE_TARGET] ?? DEFAULT_CHOICE };
	for (const k of skills) {
		out[k.name] = p.texts[k.name] ?? k.says;
		if (k.amount) out[`${k.name}.amount`] = p.texts[`${k.name}.amount`] ?? k.amount.says;
	}
	return out;
}

/** The skills as Jev reads them, with Claude's rewrites in place. */
export function applyPrompts(skills: readonly Skill[], p: Prompts): Skill[] {
	return skills.map((k) => ({
		...k,
		says: p.texts[k.name] ?? k.says,
		...(k.amount ? { amount: { ...k.amount, says: p.texts[`${k.name}.amount`] ?? k.amount.says } } : {}),
	}));
}

/**
 * Applies edits to known targets and saves them, to `decider`'s own words when given, else to the shared ones; returns
 * why each one that was not applied was refused.
 */
export function savePromptEdits(runsDir: string, skills: readonly Skill[], edits: readonly Omit<PromptEdit, "at" | "was" | "decider">[], decider?: string): string[] {
	const p = readPromptsFile(runsDir);
	const now = currentTexts(skills, readPrompts(runsDir, decider));
	const texts = decider ? (p.deciders[decider] ??= { texts: {} }).texts : p.texts;
	const refused: string[] = [];
	for (const e of edits) {
		const text = e.text?.trim() ?? "";
		if (!(e.target in now)) refused.push(`${e.target}: no such target (targets: ${Object.keys(now).join(", ")})`);
		else if (!text || text.length > MAX_TEXT) refused.push(`${e.target}: the text must be 1 to ${MAX_TEXT} characters`);
		else {
			p.history.push({ ...e, ...(decider ? { decider } : {}), text, at: Date.now(), was: now[e.target] });
			texts[e.target] = text;
			now[e.target] = text;
		}
	}
	const { deciders, ...rest } = p;
	writeFileSync(join(runsDir, FILE), `${JSON.stringify(Object.keys(deciders).length ? p : rest, null, 1)}\n`);
	return refused;
}
