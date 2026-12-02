import type { ClassifierAnswer, ClassifierQuestion } from "@earendil-works/pi-ai";
import type { Cam, Frame } from "./arm.ts";
import type { Config, DeciderKind } from "./config.ts";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonObject = { [key: string]: Json };

export type ImageName = Cam;

/** Decision models answer yes/no, choice and score questions only; locating an object is SAM 3's job (armd /segment). */
export type Question = ClassifierQuestion;
export type Answer = ClassifierAnswer;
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
<<<<<<< HEAD
	/** step: a skill choice toward a goal (brain/director.ts); ask: a look inside a skill; replay: a re-ask of a recorded decision. */
=======
	/** step: a skill choice toward a goal (brain/director.ts); ask: a look inside a skill; replay: a re-ask or an eval. */
>>>>>>> origin/main
	role: "step" | "ask" | "replay";
	task?: string;
	tick?: number;
	exchange?: (e: Exchange) => void;
}

export interface Caps {
	maxSide: number;
	/** For a decider that reads each question in its own pass (h2o): ask the skill choice alone, then only the chosen
	 * skill's amount, instead of every offered skill's amount with the choice. */
	askAmountAfterChoice?: boolean;
}

export interface DecisionModel {
	id: string;
	caps: Caps;
	/** The exact request it would send for `req`, when that is fixed by `req` alone; the eval caches answers by it. */
	wire?(req: DecisionRequest): unknown;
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
	/** Needed by the chat decider only. */
	chat?: import("./models.ts").ChatModels;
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
			// h2o runs on this Mac: seconds per question, longer while its weights load.
			timeoutMs: jev ? 20_000 : 120_000,
			// h2o re-reads the whole prompt for every question: a smaller frame and fewer questions are what make it fast
			...(jev ? {} : { attentionMode: config.decider.attentionMode || undefined, maxSide: 320, askAmountAfterChoice: true }),
		});
	}
	if (kind === "gemini") {
<<<<<<< HEAD
		const { gemini, GEMINI_DECISION_MODEL } = await import("./deciders/gemini.ts");
		return gemini({ apiKey: requireKey("GEMINI_API_KEY", "--decider gemini"), model: config.decider.model || GEMINI_DECISION_MODEL, boxModel: config.decider.boxModel, baseUrl: config.decider.baseUrl });
=======
		const { geminiDecider } = await import("./deciders/gemini.ts");
		return geminiDecider({ apiKey: requireKey("GEMINI_API_KEY", "--decider gemini"), model: config.decider.model || "gemini-decision-1", resolution: config.decider.resolution, url: config.decider.baseUrl });
>>>>>>> origin/main
	}
	const { chatDecider } = await import("./deciders/chat.ts");
	if (!deps.chat) throw new Error("the chat decider needs pi-ai chat models");
	return chatDecider(deps.chat.models, deps.chat.resolve(config.decider.chat));
}

function requireKey(name: string, why: string): string {
	const key = process.env[name];
	if (!key) throw new Error(`${why} needs ${name} (in .env or the environment)`);
	return key;
}
