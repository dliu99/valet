import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { ArmState, Frame } from "./arm.ts";
import { topChoice, type Answer, type Answers, type DecisionRequest, type JsonObject, type Question } from "./decision.ts";
import { makeRobot, SETTLE_MS, type ProgramDeps } from "./program.ts";
import type { DecisionPlan } from "./record.ts";
import type { CheckpointKind, Overseer, Verdict } from "./overseer.ts";
import { applyPrompts, currentTexts, DEFAULT_CHOICE, type Prompts } from "./prompts.ts";
import { factsOf, GRASP, SKILLS, type Facts, type Scratch, type Skill, type SkillArgs, type SkillResult } from "./skills.ts";
import { armFacts, levelValue, RECENT, UNSURE_HANDBACK, WRIST_CONVENTION, type Level } from "./words.ts";

/** A goal for Jev to reach by choosing skills. `what` is the object the skills act on. */
export interface Goal {
	text: string;
	what: string;
	/** The spot to set the object on, found by sight (find_target); without it the goal says where in words. */
	to?: string;
	/** At most this many decisions (default DEFAULT_STEPS). */
	steps?: number;
	/** Names this goal's records; default "do". */
	id?: string;
}

export type Exit = "done" | "stuck" | "unsure" | "failed" | "budget" | "interrupted";

export interface GoalStep {
	/** The skill run, or done, stuck, or (when unsure) the choice Jev leaned to. */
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
/** With about ten skills on offer, a top choice this likely, and this far ahead of the next, is acted on. */
export const SKILL_SURE = 0.25;
export const SKILL_MARGIN = 0.05;

/** When a decider's answer is acted on. Each decider has its own, fitted offline by `npm run calibrate`. */
export interface Thresholds {
	/** The top choice is acted on when its probability is at least `sure` and `margin` ahead of the runner-up. */
	sure: number;
	margin: number;
	/** Unsure this many steps in a row hands back to Claude. */
	unsure_handback: number;
	/** Multiplies each option's probability before the top choice is read (then renormalised); 1 when absent. */
	weights?: Record<string, number>;
}

export const DEFAULT_THRESHOLDS: Thresholds = { sure: SKILL_SURE, margin: SKILL_MARGIN, unsure_handback: UNSURE_HANDBACK };
export const CALIBRATION_FILE = "calibration.json";

/** runs/calibration.json: per decider id, its thresholds and how they were fitted. */
export type Calibration = Record<string, Partial<Thresholds> & { fitted?: unknown }>;

export function readCalibration(runsDir: string): Calibration {
	const file = join(runsDir, CALIBRATION_FILE);
	return existsSync(file) ? (JSON.parse(readFileSync(file, "utf8")) as Calibration) : {};
}

/** `decider`'s thresholds from runs/calibration.json, today's constants for any it does not set. */
export function thresholdsFor(runsDir: string, decider: string): Thresholds {
	const c = readCalibration(runsDir)[decider] ?? {};
	return { sure: c.sure ?? SKILL_SURE, margin: c.margin ?? SKILL_MARGIN, unsure_handback: c.unsure_handback ?? UNSURE_HANDBACK, ...(c.weights ? { weights: c.weights } : {}) };
}

/** The choice probabilities with `weights` applied and renormalised. */
export function weigh(probabilities: Record<string, number>, weights?: Record<string, number>): Record<string, number> {
	if (!weights) return probabilities;
	const w = Object.fromEntries(Object.entries(probabilities).map(([k, p]) => [k, p * (weights[k] ?? 1)]));
	const sum = Object.values(w).reduce((a, b) => a + b, 0);
	return sum > 0 ? Object.fromEntries(Object.entries(w).map(([k, p]) => [k, p / sum])) : probabilities;
}

/** The top choice, its probability and its lead over the runner-up, with `weights` applied. */
export function topOf(answer: Answer | undefined, weights?: Record<string, number>): { choice: string; p: number; margin: number } | undefined {
	if (answer?.type !== "choice") return undefined;
	const probs = answer.probabilities ?? {};
	if (!weights || !Object.keys(probs).length) {
		const ranked = Object.values(probs).sort((x, y) => y - x);
		return { ...topChoice(answer)!, margin: ranked.length > 1 ? ranked[0]! - ranked[1]! : 1 };
	}
	const ranked = Object.entries(weigh(probs, weights)).sort((x, y) => y[1] - x[1]);
	return { choice: ranked[0]![0], p: ranked[0]![1], margin: ranked.length > 1 ? ranked[0]![1] - ranked[1]![1] : 1 };
}

/** The director acts on an answer this sure. */
export const acts = (r: { p: number; margin: number }, t: Thresholds) => r.p >= t.sure && r.margin >= t.margin;
/** A skill that fails the same way this many times in a row ends the goal: choosing it again will not help. */
export const REPEATS = 3;
/** How many times a goal may go on at Claude's say-so after Jev stops. */
export const MAX_REPLANS = 3;
export const CHOICE_ID = "skill";
export const amountId = (skill: string) => `amount_${skill}`;

const ENDS = {
	done: "`goal` is accomplished.",
	stuck: "`goal` cannot be accomplished with these skills from here.",
} as const;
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
	/** The planner's steps for this goal, when it gave a plan. */
	plan?: string;
}

/**
 * The skills whose preconditions hold on these facts: the only ones the chooser is offered. Special-purpose skills
 * (`planned`) are offered only when the planner's plan names them.
 */
export const readySkills = (skills: readonly Skill[], f: Facts, plan?: Scratch["plan"]) =>
	skills.filter((k) => (!k.ready || k.ready(f)) && (!k.planned || Boolean(plan?.skills.includes(k.name))));

/** The yes/no question the decider answers first at a checkpoint; Claude is asked only when the answer is unsure. */
const CHECK_FIRST: Partial<Record<CheckpointKind, (g: Goal) => string>> = {
	found: (g) => `Is there a ${g.what} in the picture?`,
	gripped: (g) => `Is the ${g.what} held between the gripper's jaws, off the desk?`,
	done: (g) => `Does the picture show this done: "${g.text}"?`,
};

/** One request to Jev: which skill next toward the goal (or done, or stuck), and for each skill with an amount, how much. */
export function compileGoal(goal: Goal, skills: readonly Skill[], s: Situation, choice = DEFAULT_CHOICE): DecisionRequest {
	const state: JsonObject = {
		goal: goal.text,
		object: goal.what,
		...(goal.to ? { target: goal.to } : {}),
		held: s.held ? s.held.what : "nothing",
		...armFacts(s.arm),
		...(s.plan ? { plan: s.plan } : {}),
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
			instructions: choice,
			criteria: { ...Object.fromEntries(skills.map((k) => [k.name, k.says])), ...ENDS },
		},
	};
	for (const k of skills)
		if (k.amount) questions[amountId(k.name)] = { type: "score", instructions: `If the next skill is ${k.name}: ${k.amount.says}`, criteria: levels(k).map((l) => l.label) };
	return { state, images: { wrist: s.frame }, questions };
}

/** A goal request cut down to the skill choice alone, or to one skill's amount (null when it has none). */
export const choiceOnly = (req: DecisionRequest): DecisionRequest => ({ ...req, questions: { [CHOICE_ID]: req.questions[CHOICE_ID]! } });
export const amountOnly = (req: DecisionRequest, skill: string): DecisionRequest | null => {
	const q = req.questions[amountId(skill)];
	return q ? { ...req, questions: { [amountId(skill)]: q } } : null;
};

export interface GoalReading {
	choice: string;
	p: number;
	/** How far the top choice is ahead of the next one. */
	margin: number;
	skill?: Skill;
	amount?: number;
}

/** The top choice (with the decider's weights applied), and the amount Jev scored for it, between the skill's levels. */
export function readGoal(answers: Answers, skills: readonly Skill[], weights?: Record<string, number>): GoalReading {
	const top = topOf(answers[CHOICE_ID], weights);
	if (top && isEnd(top.choice)) return top;
	const skill = top && skills.find((k) => k.name === top.choice);
	if (!top || !skill) throw new Error(`the ${CHOICE_ID} answer named no skill: ${JSON.stringify(answers[CHOICE_ID])}`);
	if (!skill.amount) return { ...top, skill };
	const a = answers[amountId(skill.name)];
	const amount = Math.round(levelValue(levels(skill), a?.type === "score" ? a.score : 0) * 10) / 10;
	return { ...top, skill, amount };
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

/** Jev picks a skill (and how much) from the wrist picture each step; code runs it and shows Jev the result next step. */
export interface Helpers {
	/** Claude, asked at checkpoints: after a skill with a checkpoint succeeds, when Jev says done, and at a handback. */
	overseer?: Overseer;
	/** The words the decider reads (runs/prompts.json, tuned offline by `npm run eval`). */
	prompts?: () => Prompts;
	/** When to act on the decider's answer (runs/calibration.json); today's constants when absent. */
	thresholds?: Thresholds;
}

export async function runGoal(goal: Goal, deps: ProgramDeps, signal: AbortSignal, all: readonly Skill[] = SKILLS, scratch: Scratch = {}, more: Helpers = {}): Promise<GoalReport> {
	const skills = more.overseer ? all : all.filter((k) => !k.needsOverseer);
	const prompts = more.prompts ?? (() => ({ texts: {}, history: [] }));
	const t = more.thresholds ?? DEFAULT_THRESHOLDS;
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
	/** When a skill last ran: the wrist camera lags the arm, so a frame is taken no sooner than SETTLE_MS after. */
	let movedAt = -Infinity;
	const settled = async () => {
		const wait = movedAt + SETTLE_MS - performance.now();
		if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
	};
	/** Asks Claude about a checkpoint; its verdict joins the recent steps Jev sees. Null when there is no overseer or it failed. */
	const oversee = async (kind: CheckpointKind, reason?: string) => {
		if (!more.overseer) return null;
		try {
			await settled();
			const [arm, now] = await Promise.all([deps.arm.state(), deps.arm.frames(["wrist"])]);
			const frames = [...(decided ? [{ label: "the picture Jev chose its last step on", frame: decided }] : []), ...(now.frames.wrist ? [{ label: "the picture now", frame: now.frames.wrist }] : [])];
			const recent = ran.slice(-RECENT).map((r) => ({ skill: r.skill, ...(r.amount !== undefined ? { amount: r.amount } : {}), ok: r.ok, result: r.why }));
			const facts = factsOf(arm, scratch, goal.to);
			const ready = readySkills(skills, facts, scratch.plan).map((k) => k.name);
			const v = await more.overseer.look({ kind, goal: goal.text, what: goal.what, ...(reason ? { reason } : {}), facts, recent, ready, frames });
			if (!v) {
				await record(n, { skill: `claude:${kind}`, p: 0, ok: false, why: "Claude gave no verdict, so the check did not run", ms: 0 });
				return null;
			}
			const note: GoalStep = { skill: `claude:${kind}`, p: 1, ok: v.agree, why: `Claude ${v.agree ? "agrees" : "disagrees"}: ${v.why}`, ms: 0 };
			ran.push(note);
			await record(n, note);
			return v;
		} catch (e) {
			await record(n, { skill: `claude:${kind}`, p: 0, ok: false, why: `Claude could not be asked: ${(e as Error).message}`, ms: 0 });
			return null;
		}
	};
	/**
	 * A checkpoint, decider first: its yes at GRASP.jev_sure_yes or more passes, its no at jev_sure_no or less refutes;
	 * only between does Claude look. Without an overseer an unsure answer lets the step stand.
	 */
	const check = async (kind: CheckpointKind): Promise<Verdict | null> => {
		const ask = CHECK_FIRST[kind];
		if (!ask) return oversee(kind);
		await settled();
		const question = ask(goal);
		const p = await makeRobot(`${id}.${n}.${kind}`, deps, signal, []).check(question);
		if (p >= GRASP.jev_sure_yes || p <= GRASP.jev_sure_no) {
			const agree = p >= GRASP.jev_sure_yes;
			const note: GoalStep = { skill: `check:${kind}`, p, ok: agree, why: `the decision model answers ${agree ? "yes" : "no"} (p ${p}) to "${question}"`, ms: 0 };
			ran.push(note);
			await record(n, note);
			return { agree, why: note.why };
		}
		return oversee(kind);
	};
	const end = async (exit: Exit, reason: string): Promise<GoalReport> => {
		if (exit === "interrupted") await deps.arm.hold().catch(() => undefined);
		return { exit, reason, steps };
	};
	let replans = 0;
	/** Runs a skill, records it, and asks Claude at its checkpoint; returns a report when the goal ends on it. */
	const runStep = async (skill: Skill, how: { amount?: number }, p: number, note: string): Promise<GoalReport | null> => {
		// Claude's line-up is asked straight (the skill asks the decider first itself); a grip check goes decider-first.
		const ask = (kind: "aligned" | "gripped") => (kind === "aligned" ? oversee(kind) : check(kind));
		const run = await runSkill(skill, { what: goal.what, ...(goal.to ? { to: goal.to } : {}), ...how, ...(more.overseer ? { oversee: ask } : {}) }, scratch, deps, signal, `${id}.${n}`);
		movedAt = performance.now();
		const same = run.result.ok ? 0 : ran.slice(-(REPEATS - 1)).filter((r) => r.skill === skill.name && !r.ok && r.why.startsWith(run.result.why)).length;
		const step: GoalStep = { skill: skill.name, ...how, p, ok: run.result.ok, why: `${run.result.why}${note}`, ms: run.ms };
		ran.push(step);
		await record(n, step, run);
		if (same >= REPEATS - 1) return handback("stuck", `${skill.name} failed the same way ${REPEATS} times in a row: ${run.result.why}`);
		if (run.result.ok && skill.checkpoint && !run.result.claude_checked) {
			const v = await check(skill.checkpoint.kind);
			if (v && !v.agree) skill.checkpoint.refute(scratch);
		}
		// Once the object is let go and the jaws are clear, the goal may be done: Jev did not choose done after a put-down
		// and went on to grip the placed bottle again (run #990).
		if (run.result.ok && scratch.set_down && !scratch.held && skill.name === "retreat") {
			const v = await check("done");
			if (v?.agree) return end("done", `the goal looks done after ${skill.name}: ${v.why}`);
		}
		return null;
	};
	/**
	 * Jev stopped short of the goal: Claude looks and may name the step to take instead of
	 * stopping. Code runs that step if its precondition holds, at most MAX_REPLANS times a goal.
	 */
	const handback = async (exit: Exit, reason: string): Promise<GoalReport | null> => {
		const v = await oversee("handback", reason);
		if (!v?.next || replans >= MAX_REPLANS || signal.aborted) return end(exit, reason);
		const skill = applyPrompts(skills, prompts()).find((k) => k.name === v.next!.skill);
		const ready = skill && (!skill.ready || skill.ready(factsOf(await deps.arm.state(), scratch, goal.to)));
		// A special-purpose skill Claude names joins the plan, so the decider may choose it again.
		if (skill?.planned && scratch.plan && !scratch.plan.skills.includes(skill.name)) scratch.plan.skills.push(skill.name);
		if (!skill || !ready) {
			await record(n, { skill: `claude:next`, p: 0, ok: false, why: `Claude named ${v.next.skill}, which ${skill ? "cannot run now" : "is no skill"}`, ms: 0 });
			return end(exit, reason);
		}
		replans++;
		unsure = 0;
		const how = skill.amount && v.next.amount !== undefined ? { amount: v.next.amount } : {};
		return runStep(skill, how, 1, " (Claude's choice after Jev stopped)");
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
	/**
	 * One slow call, once the object is found and measured: Claude plans the grasp from where it stands (top or side
	 * depends on how far out it is) and names the special-purpose skills the goal needs.
	 */
	let planTried = false;
	const planNow = async () => {
		if (!more.overseer || scratch.plan || !scratch.target || planTried) return;
		planTried = true;
		try {
			await settled();
			const look = await deps.arm.frames(["wrist"]);
			const scene = { object: scratch.target, ...(scratch.size ? { size_cm: scratch.size } : {}), others: scratch.others ?? [] };
			const plan = look.frames.wrist && (await more.overseer.plan({ goal: goal.text, what: goal.what, ...(goal.to ? { to: goal.to } : {}), frame: look.frames.wrist, scene, skills: skills.map((k) => ({ name: k.name, says: k.says, planned: Boolean(k.planned) })) }));
			if (plan) {
				scratch.plan = { grasp: plan.grasp, skills: plan.skills.filter((name) => skills.some((k) => k.name === name && k.planned)), steps: plan.steps };
				const note: GoalStep = { skill: "claude:plan", p: 1, ok: true, why: `grasp ${plan.grasp}; skills ${scratch.plan.skills.join(", ") || "none extra"}; ${plan.steps}`, ms: 0 };
				ran.push(note);
				await record(n, note);
			}
		} catch (e) {
			await record(n, { skill: "claude:plan", p: 0, ok: false, why: `Claude could not plan: ${(e as Error).message}`, ms: 0 });
		}
	};
	for (n = 1; n <= max; n++) {
		await planNow();
		if (signal.aborted) return end("interrupted", "stopped from outside");
		let reading: GoalReading | undefined;
		let only = false;
		try {
			await settled();
			const t0 = performance.now();
			const [arm, look] = await Promise.all([deps.arm.state(), deps.arm.frames(["wrist"], deps.model.caps.maxSide)]);
			const framesMs = Math.round(performance.now() - t0);
			if (!look.frames.wrist) return end("failed", `no wrist frame (${look.missing.wrist ?? "missing"})`);
			const recent = ran.slice(-RECENT);
			const facts = factsOf(arm, scratch, goal.to);
			const words = prompts();
			const offered = applyPrompts(readySkills(skills, facts, scratch.plan), words);
			decided = look.frames.wrist;
			if (offered.length === 1 && !offered[0]!.amount) {
				reading = { choice: offered[0]!.name, p: 1, margin: 1, skill: offered[0]! };
				only = true;
			} else {
				const req = compileGoal(goal, offered, { arm, frame: look.frames.wrist, held: scratch.held, facts, recent, view: deps.view, ...(scratch.plan ? { plan: scratch.plan.steps } : {}) }, currentTexts(skills, words).choice);
				const ctx = { role: "step" as const, task: id, tick: n, facts: { arm, recent, framesMs } };
				const split = deps.model.caps.askAmountAfterChoice;
				let first: Answers = {};
				const plan = (a: Answers): DecisionPlan => {
					const r = readGoal({ ...first, ...a }, offered, t.weights);
					reading = split && r.skill?.amount && !first[CHOICE_ID] ? { ...r, amount: undefined } : r;
					return { reading: { action: r.choice, p: r.p }, motion: null, step: amountText(reading.skill, reading.amount) };
				};
				first = await deps.model.decide(split ? choiceOnly(req) : req, { ...ctx, plan });
				const r = reading as GoalReading | undefined;
				const follow = split && r?.skill?.amount && acts(r, t) ? amountOnly(req, r.skill.name) : null;
				if (follow) await deps.model.decide(follow, { ...ctx, plan });
			}
		} catch (e) {
			return end("failed", `step ${n}: ${(e as Error).message}`);
		}
		const { choice, p, skill, amount } = reading!;
		const how = amount !== undefined ? { amount } : {};

		if (!acts(reading!, t)) {
			await record(n, { skill: choice, ...how, p, ok: false, why: "unsure; ran nothing", ms: 0 });
			if (++unsure >= t.unsure_handback) {
				const r = await handback("unsure", `Jev was unsure ${unsure} steps in a row (last: ${choice} at p ${p.toFixed(2)})`);
				if (r) return r;
			}
			continue;
		}
		unsure = 0;
		if (!skill) {
			await record(n, { skill: choice, p, ok: choice === "done", why: choice === "done" ? "Jev judged the goal accomplished" : "Jev judged the goal out of reach of these skills", ms: 0 });
			if (choice === "done") {
				// Not check() when Claude is there: the decider would grade its own call on the same picture.
				const v = more.overseer ? await oversee("done") : await check("done");
				if (v && !v.agree) continue;
				return end("done", `Jev chose done (p ${p.toFixed(2)})${v ? "; Claude agreed" : ""}`);
			}
			const r = await handback("stuck", `Jev chose stuck (p ${p.toFixed(2)})`);
			if (r) return r;
			continue;
		}
		const r = await runStep(skill, how, p, only ? " (the only skill whose preconditions held; Jev was not asked)" : "");
		if (r) return r;
	}
	await oversee("handback", `${max} steps taken`);
	return end("budget", `${max} steps taken`);
}
