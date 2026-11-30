import type { ArmState, Frame } from "./arm.ts";
import { topChoice, type Answers, type DecisionRequest, type JsonObject, type Question } from "./decision.ts";
import { makeRobot, type ProgramDeps } from "./program.ts";
import type { DecisionPlan } from "./record.ts";
import type { CheckpointKind, Overseer } from "./overseer.ts";
import { applyPrompts, currentTexts, DEFAULT_CHOICE, type Prompts } from "./prompts.ts";
import { factsOf, SKILLS, type Facts, type Scratch, type Skill, type SkillArgs, type SkillResult } from "./skills.ts";
import { armFacts, levelValue, RECENT, UNSURE_HANDBACK, WRIST_CONVENTION, type Level } from "./task.ts";

/** A goal for the decider to reach by choosing skills. `what` is the object the skills act on. */
export interface Goal {
	text: string;
	what: string;
	/** At most this many decisions (default DEFAULT_STEPS). */
	steps?: number;
	/** Names this goal's records; default "do". */
	id?: string;
}

export type Exit = "done" | "stuck" | "unsure" | "failed" | "budget" | "interrupted";

export interface GoalStep {
	/** The skill run, or done, stuck, or (when unsure) the choice the decider leaned to. */
	skill: string;
	amount?: number;
	p: number;
	ok: boolean;
	why: string;
	ms: number;
}

export interface GoalReport {
	exit: Exit;
	reason: string;
	steps: GoalStep[];
}

export const DEFAULT_STEPS = 24;
/** With about ten skills on offer, a top choice this likely, and this far ahead of the next, is acted on (set for Jev's spread). */
export const SKILL_SURE = 0.25;
export const SKILL_MARGIN = 0.05;
/** A top choice runs only when at least `sure` likely and `margin` ahead of the next; otherwise nothing runs. */
export interface Gate {
	sure: number;
	margin: number;
}
export const GATE: Gate = { sure: SKILL_SURE, margin: SKILL_MARGIN };
/** prompts.json's weights scale an option's probability by at most this much either way, so they tilt choices without forcing them. */
export const WEIGHT_RANGE = [0.5, 2] as const;
/** A skill that fails the same way this many times in a row ends the goal: choosing it again will not help. */
export const REPEATS = 3;
/** How many times a goal may go on at the judge's say-so after the decider stops. */
export const MAX_REPLANS = 3;
export const CHOICE_ID = "skill";
export const amountId = (skill: string) => `amount_${skill}`;

const ENDS = {
	done: "`goal` is accomplished.",
	stuck: "Stop for good: something no skill can fix keeps `goal` from going on, such as the object being gone.",
} as const;
/** Without this, deciders read the offered skills as the whole toolset and choose stuck before the next skill is ready. */
const READY_ONLY = "Only the skills that can run now are listed; the others come once these have run.";
type End = keyof typeof ENDS;
const isEnd = (choice: string): choice is End => choice in ENDS;

const UNIT_WORD = { cm: "cm", deg: "degrees" } as const;
const levels = (skill: Skill): Level[] => (skill.amount?.levels ?? []).map((value) => ({ value, label: `About ${value} ${UNIT_WORD[skill.amount!.unit]}.` }));
const amountText = (skill: Skill | undefined, amount: number | undefined) => (skill?.amount && amount !== undefined ? `${amount} ${skill.amount.unit === "cm" ? "cm" : "°"}` : null);

export interface Situation {
	arm: ArmState;
	frame: Frame;
	held: Scratch["held"];
	facts: Facts;
	recent: readonly GoalStep[];
	view: string;
}

/** The skills whose preconditions hold on these facts: the only ones the chooser is offered. */
export const readySkills = (skills: readonly Skill[], f: Facts) => skills.filter((k) => !k.ready || k.ready(f));

/** One request to the decider: which skill next toward the goal (or done, or stuck), and for each skill with an amount, how much. */
export function compileGoal(goal: Goal, skills: readonly Skill[], s: Situation, choice = DEFAULT_CHOICE): DecisionRequest {
	const state: JsonObject = {
		goal: goal.text,
		object: goal.what,
		held: s.held ? s.held.what : "nothing",
		...armFacts(s.arm),
		facts: { ...s.facts },
		recent_steps: s.recent.slice(-RECENT).map((step): JsonObject => {
			const amount = amountText(skills.find((k) => k.name === step.skill), step.amount);
			return { skill: step.skill, ...(amount ? { amount } : {}), ok: step.ok, result: step.why };
		}),
		camera: `${s.view}. ${WRIST_CONVENTION}`,
	};
	const questions: Record<string, Question> = {
		[CHOICE_ID]: {
			type: "choice",
			instructions: `${choice} ${READY_ONLY}`,
			criteria: { ...Object.fromEntries(skills.map((k) => [k.name, k.says])), ...ENDS },
		},
	};
	for (const k of skills)
		if (k.amount) questions[amountId(k.name)] = { type: "score", instructions: `If the next skill is "${k.says}": ${k.amount.says}`, criteria: levels(k).map((l) => l.label) };
	return { state, images: { wrist: s.frame }, questions };
}

export interface GoalReading {
	choice: string;
	p: number;
	/** How far the top choice is ahead of the next one. */
	margin: number;
	skill?: Skill;
	amount?: number;
}

/** Each option's probability times its weight (clamped to WEIGHT_RANGE; 1 when it has none), renormalised. */
export function weighted(probabilities: Record<string, number>, weights: Record<string, number> | undefined): Record<string, number> {
	if (!weights) return probabilities;
	const w = (k: string) => (Number.isFinite(weights[k]) ? Math.min(WEIGHT_RANGE[1], Math.max(WEIGHT_RANGE[0], weights[k]!)) : 1);
	const scaled = Object.entries(probabilities).map(([k, p]) => [k, p * w(k)] as const);
	const total = scaled.reduce((s, [, p]) => s + p, 0);
	return total > 0 ? Object.fromEntries(scaled.map(([k, p]) => [k, p / total])) : probabilities;
}

/** The top choice (after any weights), and the amount the decider scored for it, between the skill's levels. */
export function readGoal(answers: Answers, skills: readonly Skill[], weights?: Record<string, number>): GoalReading {
	const choice = answers[CHOICE_ID];
	const probabilities = choice?.type === "choice" ? weighted(choice.probabilities ?? {}, weights) : {};
	const ranked = Object.entries(probabilities).sort((x, y) => y[1] - x[1]);
	const pick = weights && ranked.length ? { choice: ranked[0]![0], p: ranked[0]![1] } : topChoice(choice);
	const top = pick && { ...pick, margin: ranked.length > 1 ? ranked[0]![1] - ranked[1]![1] : 1 };
	if (top && isEnd(top.choice)) return top;
	const skill = top && skills.find((k) => k.name === top.choice);
	if (!top || !skill) throw new Error(`the ${CHOICE_ID} answer named no skill: ${JSON.stringify(answers[CHOICE_ID])}`);
	if (!skill.amount) return { ...top, skill };
	const a = answers[amountId(skill.name)];
	const amount = Math.round(levelValue(levels(skill), a?.type === "score" ? a.score : 0) * 10) / 10;
	return { ...top, skill, amount };
}

export interface GatedReading extends GoalReading {
	/** Whether the gate lets the top choice run. */
	acts: boolean;
	/** The choice probabilities after prompts.json's weights; null when none apply. The raw ones stay in the answers. */
	weighted: Record<string, number> | null;
}

/**
 * The one choice gate, called by runGoal and by brain/eval.ts: prompts.json's weights (only when `weights.model` is
 * `model`, the decider's DecisionModel id), renormalised, then the top choice runs if at least `gate.sure` likely and
 * `gate.margin` ahead of the next.
 */
export function gatedChoice(answers: Answers, skills: readonly Skill[], prompts: Pick<Prompts, "weights">, model: string, gate: Gate = GATE): GatedReading {
	const weights = prompts.weights?.model === model ? prompts.weights.skills : undefined;
	const reading = readGoal(answers, skills, weights);
	const choice = answers[CHOICE_ID];
	return { ...reading, acts: reading.p >= gate.sure && reading.margin >= gate.margin, weighted: weights && choice?.type === "choice" ? weighted(choice.probabilities ?? {}, weights) : null };
}

export interface SkillRun {
	result: SkillResult;
	log: string[];
	ms: number;
}

/** Runs one skill on a fresh robot; a skill that throws is a failed result with the error as `why`. */
export async function runSkill(skill: Skill, args: SkillArgs, scratch: Scratch, deps: ProgramDeps, signal: AbortSignal, id: string): Promise<SkillRun> {
	const log: string[] = [];
	const t0 = performance.now();
	let result: SkillResult;
	try {
		result = await skill.run(makeRobot(id, deps, signal, log), args, scratch);
	} catch (e) {
		result = { ok: false, why: (e as Error)?.message ?? String(e) };
	}
	scratch.last = { skill: skill.name, ok: result.ok, why: result.why };
	return { result, log, ms: Math.round(performance.now() - t0) };
}

/** The decider picks a skill (and how much) from the wrist picture each step; code runs it and shows the result next step. */
export interface Helpers {
	/** The judge, asked at checkpoints: after a skill with a checkpoint succeeds, when the decider says done, and at a handback. */
	overseer?: Overseer;
	/** The words the decider reads (runs/prompts.json), read once: they stay the same for the whole run. */
	prompts?: () => Prompts;
	/** How sure a choice must be to run (default GATE); { sure: 0, margin: 0 } acts on the top choice. */
	gate?: Gate;
}

export async function runGoal(goal: Goal, deps: ProgramDeps, signal: AbortSignal, skills: readonly Skill[] = SKILLS, scratch: Scratch = {}, more: Helpers = {}): Promise<GoalReport> {
	const words = more.prompts?.() ?? { texts: {}, history: [] };
	const gate = more.gate ?? GATE;
	const names = skills.map((k) => k.name);
	const clash = names.find((n, i) => isEnd(n) || names.indexOf(n) !== i);
	if (clash) throw new Error(`skill name ${clash} is taken (skills: ${names.join(", ")}; done and stuck are reserved)`);
	const id = goal.id ?? "do";
	const max = goal.steps ?? DEFAULT_STEPS;
	const steps: GoalStep[] = [];
	const ran: GoalStep[] = [];
	let unsure = 0;

	let n = 0;
	let decided: Frame | undefined;
	/** Asks the judge about a checkpoint; its verdict joins the recent steps the decider sees. Null when there is no judge or it failed. */
	const oversee = async (kind: CheckpointKind, reason?: string) => {
		if (!more.overseer) return null;
		try {
			const [arm, now] = await Promise.all([deps.arm.state(), deps.arm.frames(["wrist"])]);
			const frames = [...(decided ? [{ label: "the picture the decider chose its last step on", frame: decided }] : []), ...(now.frames.wrist ? [{ label: "the picture now", frame: now.frames.wrist }] : [])];
			const recent = ran.slice(-RECENT).map((r) => ({ skill: r.skill, ...(r.amount !== undefined ? { amount: r.amount } : {}), ok: r.ok, result: r.why }));
			const facts = factsOf(arm, scratch);
			const ready = readySkills(skills, facts).map((k) => k.name);
			const v = await more.overseer.look({ kind, goal: goal.text, what: goal.what, ...(reason ? { reason } : {}), facts, recent, texts: currentTexts(skills, words), ready, frames });
			const note: GoalStep = { skill: `judge:${kind}`, p: 1, ok: v.agree, why: `The judge ${v.agree ? "agrees" : "disagrees"}: ${v.why}${v.proposed.length ? ` (proposed rewording ${v.proposed.join(", ")})` : ""}`, ms: 0 };
			ran.push(note);
			await record(n, note);
			return v;
		} catch (e) {
			await record(n, { skill: `judge:${kind}`, p: 0, ok: false, why: `The judge could not be asked: ${(e as Error).message}`, ms: 0 });
			return null;
		}
	};
	const end = async (exit: Exit, reason: string): Promise<GoalReport> => {
		if (exit === "interrupted") await deps.arm.hold().catch(() => undefined);
		return { exit, reason, steps };
	};
	let replans = 0;
	/** Runs a skill, records it, and asks the judge at its checkpoint; returns a report when the goal ends on it. */
	const runStep = async (skill: Skill, how: { amount?: number }, p: number, note: string): Promise<GoalReport | null> => {
		const run = await runSkill(skill, { what: goal.what, ...how, ...(more.overseer ? { oversee: (kind: "aligned" | "gripped") => oversee(kind) } : {}) }, scratch, deps, signal, `${id}.${n}`);
		const same = run.result.ok ? 0 : ran.slice(-(REPEATS - 1)).filter((r) => r.skill === skill.name && !r.ok && r.why.startsWith(run.result.why)).length;
		const step: GoalStep = { skill: skill.name, ...how, p, ok: run.result.ok, why: `${run.result.why}${note}`, ms: run.ms };
		ran.push(step);
		await record(n, step, run);
		if (same >= REPEATS - 1) return handback("stuck", `${skill.name} failed the same way ${REPEATS} times in a row: ${run.result.why}`);
		if (run.result.ok && skill.checkpoint && !run.result.claude_checked) {
			const v = await oversee(skill.checkpoint.kind);
			if (v && !v.agree) skill.checkpoint.refute(scratch);
		}
		return null;
	};
	/**
	 * The decider stopped short of the goal: the judge looks, and may name the step to take instead of stopping. Code runs
	 * that step if its precondition holds, at most MAX_REPLANS times a goal.
	 */
	const handback = async (exit: Exit, reason: string): Promise<GoalReport | null> => {
		const v = await oversee("handback", reason);
		if (!v?.next || replans >= MAX_REPLANS || signal.aborted) return end(exit, reason);
		const skill = applyPrompts(skills, words).find((k) => k.name === v.next!.skill);
		const ready = skill && (!skill.ready || skill.ready(factsOf(await deps.arm.state(), scratch)));
		if (!skill || !ready) {
			await record(n, { skill: `judge:next`, p: 0, ok: false, why: `The judge named ${v.next.skill}, which ${skill ? "cannot run now" : "is no skill"}`, ms: 0 });
			return end(exit, reason);
		}
		replans++;
		unsure = 0;
		const how = skill.amount && v.next.amount !== undefined ? { amount: v.next.amount } : {};
		return runStep(skill, how, 1, " (the judge's choice after the decider stopped)");
	};
	const record = async (n: number, step: GoalStep, run?: SkillRun) => {
		steps.push(step);
		const skill = skills.find((k) => k.name === step.skill);
		await deps.recorder.step({
			task: id,
			step: n,
			goal: goal.text,
			what: goal.what,
			skill: step.skill,
			amount: step.amount ?? null,
			unit: (step.amount !== undefined && skill?.amount?.unit) || null,
			p: step.p,
			ok: step.ok,
			why: step.why,
			result: deps.recorder.redact(run?.result ?? null),
			log: run?.log ?? [],
			held: deps.recorder.redact(scratch.held ?? null),
			ms: step.ms,
		});
	};

	try {
		await deps.arm.hold();
	} catch (e) {
		return end("failed", `armd would not hold: ${(e as Error).message}`);
	}
	for (n = 1; n <= max; n++) {
		if (signal.aborted) return end("interrupted", "stopped from outside");
		let reading: GatedReading | undefined;
		let only = false;
		try {
			const t0 = performance.now();
			const [arm, look] = await Promise.all([deps.arm.state(), deps.arm.frames(["wrist"], deps.model.caps.maxSide)]);
			const framesMs = Math.round(performance.now() - t0);
			if (!look.frames.wrist) return end("failed", `no wrist frame (${look.missing.wrist ?? "missing"})`);
			const recent = ran.slice(-RECENT);
			const facts = factsOf(arm, scratch);
			const offered = applyPrompts(readySkills(skills, facts), words);
			decided = look.frames.wrist;
			if (offered.length === 1 && !offered[0]!.amount) {
				reading = { choice: offered[0]!.name, p: 1, margin: 1, skill: offered[0]!, acts: true, weighted: null };
				only = true;
			} else await deps.model.decide(compileGoal(goal, offered, { arm, frame: look.frames.wrist, held: scratch.held, facts, recent, view: deps.view }, currentTexts(skills, words).choice), {
				role: "step",
				task: id,
				tick: n,
				facts: { arm, recent, framesMs },
				plan: (a): DecisionPlan => {
					reading = gatedChoice(a, offered, words, deps.model.id, gate);
					return { reading: { action: reading.choice, p: reading.p, ...(reading.weighted ? { weighted: reading.weighted } : {}) }, motion: null, step: amountText(reading.skill, reading.amount) };
				},
			});
		} catch (e) {
			return end("failed", `step ${n}: ${(e as Error).message}`);
		}
		const { choice, p, skill, amount } = reading!;
		const how = amount !== undefined ? { amount } : {};

		if (!reading!.acts) {
			await record(n, { skill: choice, ...how, p, ok: false, why: "unsure; ran nothing", ms: 0 });
			if (++unsure >= UNSURE_HANDBACK) {
				const r = await handback("unsure", `the decider was unsure ${unsure} steps in a row (last: ${choice} at p ${p.toFixed(2)})`);
				if (r) return r;
			}
			continue;
		}
		unsure = 0;
		if (!skill) {
			await record(n, { skill: choice, p, ok: choice === "done", why: choice === "done" ? "the decider judged the goal accomplished" : "the decider judged the goal blocked for good", ms: 0 });
			if (choice === "done") {
				const v = await oversee("done");
				if (v && !v.agree) continue;
				return end("done", `the decider chose done (p ${p.toFixed(2)})${v ? "; the judge agreed" : ""}`);
			}
			const r = await handback("stuck", `the decider chose stuck (p ${p.toFixed(2)})`);
			if (r) return r;
			continue;
		}
		const r = await runStep(skill, how, p, only ? " (the only skill whose preconditions held; the decider was not asked)" : "");
		if (r) return r;
	}
	await oversee("handback", `${max} steps taken`);
	return end("budget", `${max} steps taken`);
}
