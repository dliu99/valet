import type { Cam, Frame } from "./arm.ts";
import type { Config, DeciderKind } from "./config.ts";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonObject = { [key: string]: Json };

export type ImageName = Cam;

/** One of the criteria's keys; `criteria` maps each option to what it means. */
export interface ChoiceQuestion {
	type: "choice";
	instructions: string;
	criteria: Record<string, string>;
}
/** A position on `criteria`, levels numbered from 0 in order; may fall between two. */
export interface ScoreQuestion {
	type: "score";
	instructions: string;
	criteria: string[];
}
export interface BoolQuestion {
	type: "bool";
	instructions: string;
	criteria: { true: string; false: string };
}
export interface ChoiceAnswer {
	type: "choice";
	choice: string;
	probabilities: Record<string, number>;
	confidence: number;
}
export interface ScoreAnswer {
	type: "score";
	score: number;
	confidence: number;
}
export interface BoolAnswer {
	type: "bool";
	probability: number;
}

export interface BoxQuestion {
	type: "box";
	instructions: string;
}
export interface Box {
	left: number;
	top: number;
	right: number;
	bottom: number;
}
export interface BoxAnswer {
	type: "box";
	box: Box;
	confidence: number;
}
export type Question = ChoiceQuestion | ScoreQuestion | BoolQuestion | BoxQuestion;
export type Answer = ChoiceAnswer | ScoreAnswer | BoolAnswer | BoxAnswer;
export type Answers = Record<string, Answer>;

export interface DecisionRequest {
	state: JsonObject;
	images: Partial<Record<ImageName, Frame>>;
	questions: Record<string, Question>;
}

export interface Usage {
	input: number;
	output: number;
	/** Thinking tokens, billed as output (Gemini's thoughtsTokenCount). */
	thoughts?: number;
	/** The exact model that answered. */
	model?: string;
}

export interface Exchange {
	request: unknown;
	response: unknown;
	usage: Usage | null;
}

export interface DecideCtx {
	/** step: a skill choice toward a goal (brain/director.ts); ask: a look inside a skill; replay: a re-ask of a recorded decision. */
	role: "step" | "ask" | "replay";
	task?: string;
	tick?: number;
	exchange?: (e: Exchange) => void;
}

export interface Caps {
	maxSide: number;
}

export interface DecisionModel {
	id: string;
	caps: Caps;
	decide(req: DecisionRequest, ctx: DecideCtx): Promise<Answers>;
}

export class DecisionError extends Error {}

export function imagePath(name: ImageName): string {
	return `images.${name}`;
}

export function topChoice(a: Answer | undefined): { choice: string; p: number } | undefined {
	if (a?.type !== "choice") return undefined;
	return { choice: a.choice, p: a.probabilities[a.choice] ?? a.confidence };
}

export function yesProbability(a: Answer | undefined): number | undefined {
	return a?.type === "bool" ? a.probability : undefined;
}

export interface DeciderDeps {
	config: Config;
}

export async function makeDecider(kind: DeciderKind, deps: DeciderDeps): Promise<DecisionModel> {
	const { config } = deps;
	if (kind === "jev" || kind === "h2o") {
		const { systemOne, JEV_BASE_URL, H2O_BASE_URL } = await import("./deciders/systemone.ts");
		const jev = kind === "jev";
		return systemOne({
			id: jev ? "jev" : "h2o",
			baseUrl: config.decider.baseUrl || (jev ? JEV_BASE_URL : H2O_BASE_URL),
			model: config.decider.model || (jev ? "jev-latest" : "h2o-lightning-4b"),
			apiKey: jev ? requireKey("TYPESAFE_API_KEY", "--decider jev") : undefined,
		});
	}
	const { gemini, GEMINI_DECISION_MODEL } = await import("./deciders/gemini.ts");
	return gemini({ apiKey: requireKey("GEMINI_API_KEY", "--decider gemini"), model: config.decider.model || GEMINI_DECISION_MODEL, boxModel: config.decider.boxModel, baseUrl: config.decider.baseUrl });
}

export function requireKey(name: string, why: string): string {
	const key = process.env[name];
	if (!key) throw new Error(`${why} needs ${name} (in .env or the environment)`);
	return key;
}
