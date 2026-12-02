import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import { defineExtension, defineTool, GenerationTask, hook, section, type ConversationId, type Extension } from "@earendil-works/pi-durable";
import type { Frame } from "./arm.ts";
import { conversationSink, ctx, Recorder, RunDoc, updateRun, type RunState, type Store } from "./record.ts";
import { readFileSync } from "node:fs";
import { WRIST_CONVENTION } from "./words.ts";

/** What the planner needs to know about the arm's body (also the agent's): reach by tilt, the jaws, the camera, grips. */
const ARM_MANUAL = readFileSync(new URL("./arm-manual.md", import.meta.url), "utf8");

/** States where code stops and asks Claude, whatever Jev chose: the claims a wrong step would build on. */
export type CheckpointKind = "found" | "aligned" | "gripped" | "done" | "handback";

export const CLAIMS: Record<CheckpointKind, string> = {
	found: "find_object says it has located the object, and the arm is about to move above it. Is the object in the pictures, and is it the object named?",
	aligned:
		"The open jaws are down at gripping height, the camera almost straight above the jaw tips. Closing grips only if the object stands alongside the fixed jaw, not at or past its tip: the centre of its top must be clearly below the fixed jaw's tip in the picture (toward the bottom edge by at least a third of the top's width; cut off by the bottom edge is fine), with the jaw's inner edge running beside the object below the tip. A gap up to the top's width between jaw and object is fine; the moving jaw sweeps it in. If the top's centre is level with or above the tip, or the object touches the jaw only at its tip, it is not aligned: move the jaws out by at least half the top's width. Too far out is much less harmful than too little.",
	gripped: "The jaws closed on something and lift says the object rides in the jaws. Is the object held between the two jaws, off the desk?",
	done: "Jev says the goal is accomplished. Is it, from the pictures?",
	handback: "Jev stopped before the goal was met. What went wrong, and which skill would get it moving again?",
};

/** What code does when Claude disagrees, so Claude knows what its answer sets off. */
export const ON_DISAGREE: Record<CheckpointKind, string> = {
	found: "the object counts as not found, so Jev will look again",
	aligned: "code moves the jaws by your move (sideways moves rise above the object first, so the jaws don't shove it) and asks you again",
	gripped: "the grip counts as missed, so the jaws open and Jev tries again",
	done: "the goal counts as not done, so Jev keeps going",
	handback: "the goal stops here unless you name next_skill, which code then runs (a few times a goal at most)",
};

export interface Look {
	kind: CheckpointKind;
	goal: string;
	what: string;
	/** Why Jev stopped, for a handback. */
	reason?: string;
	facts: object;
	recent: readonly object[];
	/** The skills whose preconditions hold now: the ones Jev could be offered, or code could run as next_skill. */
	ready?: string[];
	frames: { label: string; frame: Frame }[];
}

export interface Verdict {
	agree: boolean;
	why: string;
	/** At a handback: the skill code should run next instead of stopping. */
	next?: { skill: string; amount?: number };
	/** At an aligned check: how far the jaws should move to bring the object into their opening. */
	move?: { right_cm: number; out_cm: number };
}

export interface Plan {
	/** How to grip: from above, from the side, or a flat thing slid under. */
	grasp: "top" | "side" | "flat" | "none";
	/** The special-purpose skills the goal needs (they are offered to the decider only when named here). */
	skills: string[];
	/** The steps in order, in a sentence or two, for the decider to read. */
	steps: string;
}

export interface Overseer {
	/** Claude's verdict on a checkpoint; null when it gave none (the check did not run, which is not agreement). */
	look(l: Look): Promise<Verdict | null>;
	/** One call before the goal starts: the grasp and the optional skills, from the first picture and the arm manual. */
	plan(p: { goal: string; what: string; to?: string; frame: Frame; scene: unknown; skills: { name: string; says: string; planned: boolean }[] }): Promise<Plan | null>;
}

export interface OverseerServices {
	store: Store;
}

const pending = new Map<ConversationId, { kind: CheckpointKind; n: number; frames: string[] }>();

export function overseerExtension(svc: OverseerServices): Extension {
	const recorderFor = (id: ConversationId) => new Recorder(svc.store.framesDir, conversationSink(svc.store, id));
	return defineExtension({
		name: "valet-overseer",
		sections: [section("preamble", () => PREAMBLE, { tag: false })],
		hooks: [
			hook(GenerationTask, {
				beforeProviderRequest: async ({ model, payload }, api) => {
					await recorderFor(api.conversationId).llmRequest(model, payload);
					return undefined;
				},
			}),
		],
		tools: [
			defineTool({
				name: "plan",
				description: "Your plan for the goal, before it starts. Call it once, when asked for a plan.",
				parameters: {
					type: "object",
					properties: {
						grasp: { type: "string", enum: ["top", "side", "flat", "none"], description: "how to grip: from above, from the side with level jaws, a flat thing slid under, or no grip" },
						skills: { type: "array", items: { type: "string" }, description: "the special-purpose skills (planned: true) the goal needs; the others are always offered" },
						steps: { type: "string", description: "the steps in order, in a sentence or two" },
					},
					required: ["grasp", "skills", "steps"],
					additionalProperties: false,
				},
				execute: async (args, api) => {
					const plan = args as { grasp: string; skills: string[]; steps: string };
					await updateRun(svc.store, api.conversationId, (run) => Object.assign(run, { plan }));
					return { output: [{ type: "text", text: "Recorded." } as TextContent], control: { terminate: true } };
				},
			}),
			defineTool({
				name: "verdict",
				description: "Your judgement of this checkpoint's claim. Call it once per checkpoint.",
				parameters: {
					type: "object",
					properties: {
						agree: { type: "boolean", description: "whether the pictures bear the claim out" },
						why: { type: "string", description: "one or two sentences on what the pictures show" },
						move: {
							type: "object",
							description: "at an aligned check you disagree with: how far to move the jaws, in cm, to bring the object into their opening",
							properties: {
								right_cm: { type: "number", description: "toward the arm's right (image right); negative for left" },
								out_cm: { type: "number", description: "away from the base (image up); negative toward the base" },
							},
							required: ["right_cm", "out_cm"],
							additionalProperties: false,
						},
						next_skill: { type: "string", description: "at a handback only: the skill to run next instead of stopping, when the pictures show what would get the goal moving again; leave out to stop" },
						next_amount: { type: "number", description: "the amount for next_skill, in its unit, when it has one" },
					},
					required: ["agree", "why"],
					additionalProperties: false,
				},
				execute: async (args, api) => {
					const { agree, why, next_skill, next_amount, move } = args as { agree: boolean; why: string; move?: { right_cm: number; out_cm: number }; next_skill?: string; next_amount?: number };
					const at = pending.get(api.conversationId);
					await updateRun(svc.store, api.conversationId, (run) => {
						(run.checkpoints ??= []).push({ n: at?.n ?? 0, kind: at?.kind ?? "unknown", agree, why, ...(move ? { move } : {}), ...(next_skill ? { next: { skill: next_skill, ...(next_amount !== undefined ? { amount: next_amount } : {}) } } : {}), frames: at?.frames ?? [], at: Date.now() });
					});
					return { output: [{ type: "text", text: "Recorded." } as TextContent], control: { terminate: true } };
				},
			}),
		],
	});
}

export async function startOverseer(store: Store, id: ConversationId, model: { provider: string; modelId: string }, recorder: Recorder): Promise<Overseer> {
	const conv = (await store.harness.conversation(id, ctx))!;
	await conv.configure({ model, maxTurns: 3 }, ctx);
	let n = 0;
	return {
		async look(l) {
			n++;
			const frames = l.frames.map((f) => recorder.saveFrame(f.frame).sha256);
			pending.set(id, { kind: l.kind, n, frames });
			const text = JSON.stringify(
				{
					checkpoint: l.kind,
					claim: CLAIMS[l.kind],
					if_you_disagree: ON_DISAGREE[l.kind],
					...(l.reason ? { why_jev_stopped: l.reason } : {}),
					goal: l.goal,
					object: l.what,
					facts: l.facts,
					recent_steps: l.recent,
					...(l.ready ? { skills_ready_now: l.ready } : {}),
					pictures: l.frames.map((f) => f.label),
					camera: WRIST_CONVENTION,
				},
				null,
				1,
			);
			const images: ImageContent[] = l.frames.map((f) => ({ type: "image", data: f.frame.data_b64, mimeType: f.frame.mime }));
			const sub = await conv.submit({ type: "input", content: [{ type: "text", text }, ...images], requestId: `checkpoint-${n}` }, ctx);
			await sub.wait(ctx);
			const run = (await store.harness.snapshot(RunDoc, id, ctx)) as RunState;
			const mine = ((run.checkpoints ?? []) as { n: number; agree: boolean; why: string; next?: { skill: string; amount?: number }; move?: { right_cm: number; out_cm: number } }[]).filter((c) => c.n === n).at(-1);
			pending.delete(id);
			return mine ? { agree: mine.agree, why: mine.why, ...(mine.next ? { next: mine.next } : {}), ...(mine.move ? { move: mine.move } : {}) } : null;
		},
		async plan(p) {
			const text = JSON.stringify(
				{
					request: "plan",
					goal: p.goal,
					object: p.what,
					...(p.to ? { target: p.to } : {}),
					measured: p.scene,
					how_to_answer: "Call plan once. Choose how to grip from the picture, the measured scene (where the object stands, how far out, its size, what else is on the desk) and the arm manual, name the special-purpose skills (planned: true) the goal needs, and give the steps in order in a sentence or two. The fast decision model then picks every step from the skills, reading your steps.",
					skills: p.skills,
					camera: WRIST_CONVENTION,
					arm_manual: ARM_MANUAL,
				},
				null,
				1,
			);
			recorder.saveFrame(p.frame);
			const sub = await conv.submit({ type: "input", content: [{ type: "text", text }, { type: "image", data: p.frame.data_b64, mimeType: p.frame.mime }], requestId: "plan" }, ctx);
			await sub.wait(ctx);
			const run = (await store.harness.snapshot(RunDoc, id, ctx)) as RunState;
			return (run.plan as unknown as Plan | undefined) ?? null;
		},
	};
}

const PREAMBLE = `You oversee a small robot arm, an SO-101 with a two-jaw gripper and a camera on the wrist. Jev, a fast vision \
model, picks each step from a fixed set of code skills by reading short texts and the wrist picture; code carries the \
step out. At checkpoints code stops and shows you pictures and a claim; judge the claim from the pictures and call \
verdict once. Disagree only when the pictures show the claim is wrong: code acts on your answer as the checkpoint says. \
At a handback, when one of skills_ready_now would get the goal moving again, name it in next_skill (with next_amount \
for a skill with an amount): code runs it and Jev carries on from there. Before a goal starts, code asks you for a \
plan: call plan once, from the picture and the arm manual.`;
