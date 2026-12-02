import type { Frame } from "./arm.ts";
import type { Exchange, Json, JsonObject } from "./decision.ts";
import type { Judge } from "./judge.ts";
import { proposeEdits, type EditProposal } from "./prompts.ts";
import { updateRun, type Recorder, type RunId, type Store } from "./record.ts";
import type { Skill } from "./skills.ts";
import { WRIST_CONVENTION } from "./task.ts";

/** States where code stops and asks the judge, whatever the decider chose: the claims a wrong step would build on. */
export type CheckpointKind = "found" | "aligned" | "gripped" | "done" | "handback";

export const CLAIMS: Record<CheckpointKind, string> = {
	found: "find_object says it has located the object, and the arm is about to move above it. Is the object in the pictures, and is it the object named?",
	aligned:
		"The open jaws are down at gripping height, the camera almost straight above the jaw tips. Closing grips only if the object stands alongside the fixed jaw, not at or past its tip: the centre of its top must be clearly below the fixed jaw's tip in the picture (toward the bottom edge by at least a third of the top's width; cut off by the bottom edge is fine), with the jaw's inner edge running beside the object below the tip. A gap up to the top's width between jaw and object is fine; the moving jaw sweeps it in. If the top's centre is level with or above the tip, or the object touches the jaw only at its tip, it is not aligned: move the jaws out by at least half the top's width. Too far out is much less harmful than too little.",
	gripped: "The jaws closed on something and lift says the object rides in the jaws. Is the object held between the two jaws, off the desk?",
	done: "The decider says the goal is accomplished. Is it, from the pictures?",
	handback: "The decider stopped before the goal was met. What went wrong, which skill would get it moving again, and would clearer words for the decider have helped?",
};

/** What code does when the judge disagrees, so the judge knows what its answer sets off. */
export const ON_DISAGREE: Record<CheckpointKind, string> = {
	found: "the object counts as not found, so the decider will look again",
	aligned: "code moves the jaws by your move (sideways moves rise above the object first, so the jaws don't shove it) and asks you again",
	gripped: "the grip counts as missed, so the jaws open and the decider tries again",
	done: "the goal counts as not done, so the decider keeps going",
	handback: "the goal stops here unless you name next_skill, which code then runs (a few times a goal at most)",
};

export interface Look {
	kind: CheckpointKind;
	goal: string;
	what: string;
	/** Why the decider stopped, for a handback. */
	reason?: string;
	facts: object;
	recent: readonly object[];
	texts: Record<string, string>;
	/** The skills whose preconditions hold now: the ones the decider could be offered, or code could run as next_skill. */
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
	/** Targets whose rewording went to runs/proposals.jsonl; nothing the decider reads changes during a run. */
	proposed: string[];
	refused: string[];
}

export interface Overseer {
	look(l: Look): Promise<Verdict>;
}

const VERDICT = {
	name: "verdict",
	description: "Your judgement of this checkpoint's claim, and any rewording you propose for the words the decider reads.",
	schema: {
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
			edits: {
				type: "array",
				description: "proposed rewording of the words the decider reads, only where a picture shows the decider misjudging something clearer words would fix",
				items: {
					type: "object",
					properties: { target: { type: "string" }, text: { type: "string" }, reason: { type: "string" } },
					required: ["target", "text", "reason"],
					additionalProperties: false,
				},
			},
		},
		required: ["agree", "why"],
		additionalProperties: false,
	},
} satisfies { name: string; description: string; schema: JsonObject };

/** The judge at a run's checkpoints: one request each, recorded as a valet.judge entry and on the run's checkpoints. */
export function makeOverseer(o: { store: Store; run: RunId; recorder: Recorder; judge: Judge }): Overseer {
	let n = 0;
	return {
		async look(l) {
			n++;
			const frames = l.frames.map((f) => o.recorder.saveFrame(f.frame).sha256);
			const sent: JsonObject = {
				checkpoint: l.kind,
				claim: CLAIMS[l.kind],
				if_you_disagree: ON_DISAGREE[l.kind],
				...(l.reason ? { why_the_decider_stopped: l.reason } : {}),
				goal: l.goal,
				object: l.what,
				facts: l.facts as Json,
				recent_steps: l.recent as Json,
				words_the_decider_reads: l.texts,
				...(l.ready ? { skills_ready_now: l.ready } : {}),
				pictures: l.frames.map((f) => f.label),
				camera: WRIST_CONVENTION,
			};
			const seen: { exchange?: Exchange } = {};
			const t0 = performance.now();
			let answer: Record<string, unknown> | null = null;
			let error: string | null = null;
			try {
				const pictures = l.frames.map((f) => ({ label: f.label, mime: f.frame.mime, data_b64: f.frame.data_b64 }));
				answer = await o.judge.ask({ system: PREAMBLE, pictures, text: JSON.stringify(sent, null, 1), answer: VERDICT }, (e) => (seen.exchange = e));
			} catch (e) {
				error = (e as Error).message;
			}
			const v = answer ? readVerdict(answer) : null;
			const edits = answer && v ? readEdits(answer.edits) : [];
			const { proposed, refused } = proposeEdits(o.store.runsDir, l.texts, edits, { run: o.run, checkpoint: l.kind, n, judge: o.judge.id });
			const verdict: Verdict | null = v && { ...v, proposed, refused };
			error ??= verdict ? null : `${o.judge.id} answered with no verdict`;
			await o.recorder.judge({
				checkpoint: l.kind,
				n,
				model: o.judge.id,
				sent,
				frames,
				wire: { request: o.recorder.redact(seen.exchange?.request ?? null), response: o.recorder.redact(seen.exchange?.response ?? null) },
				usage: (seen.exchange?.usage ?? null) as Json,
				verdict: verdict as Json,
				ms: Math.round(performance.now() - t0),
				error,
			});
			if (!verdict) throw new Error(error!);
			await updateRun(o.store, o.run, (run) => {
				const { agree, why, move, next } = verdict;
				run.checkpoints.push({ n, kind: l.kind, agree, why, ...(move ? { move } : {}), ...(next ? { next } : {}), edits: edits as unknown as Json, proposed, refused, frames, at: Date.now() });
			});
			return verdict;
		},
	};
}

function readVerdict(a: Record<string, unknown>): Omit<Verdict, "proposed" | "refused"> | null {
	if (typeof a.agree !== "boolean" || typeof a.why !== "string") return null;
	const m = a.move as { right_cm?: unknown; out_cm?: unknown } | undefined;
	const move = typeof m?.right_cm === "number" && typeof m.out_cm === "number" ? { right_cm: m.right_cm, out_cm: m.out_cm } : undefined;
	const skill = typeof a.next_skill === "string" && a.next_skill.trim() ? a.next_skill.trim() : undefined;
	const next = skill ? { skill, ...(typeof a.next_amount === "number" ? { amount: a.next_amount } : {}) } : undefined;
	return { agree: a.agree, why: a.why, ...(move ? { move } : {}), ...(next ? { next } : {}) };
}

function readEdits(v: unknown): EditProposal[] {
	if (!Array.isArray(v)) return [];
	return v.flatMap((e) => (e && typeof e.target === "string" && typeof e.text === "string" ? [{ target: e.target, text: e.text, reason: typeof e.reason === "string" ? e.reason : "" }] : []));
}

const PREAMBLE = `You check a small robot arm, an SO-101 with a two-jaw gripper and a camera on the wrist. A fast vision model, \
the decider, picks each step from a fixed set of code skills by reading short texts and the wrist picture; code carries \
the step out. At checkpoints code stops and shows you pictures and a claim; judge the claim from the pictures and \
answer with one verdict. Disagree only when the pictures show the claim is wrong: code acts on your answer as the \
checkpoint says. At a handback, when one of skills_ready_now would get the goal moving again, name it in next_skill \
(with next_amount for a skill with an amount): code runs it and the decider carries on from there.

You may also propose clearer words for the decider (words_the_decider_reads): the question asking for the next skill \
(target "choice"), each skill's description (target: its name) and each how-far question (target "<skill>.amount"). \
Proposals are logged for an offline optimizer that tests them on recorded runs; they do not change this run. Propose \
only when the pictures and recent steps show the decider misjudging something clearer words would fix. Keep each text \
to one or two short sentences about what can be seen in the wrist picture, and do not restate facts code already \
gives the decider.`;
