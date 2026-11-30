import type { Resolution } from "../config.ts";
import { DecisionError, imagePath, type Answer, type Answers, type DecisionModel, type DecisionRequest, type Exchange, type ImageName, type JsonObject, type Question } from "../decision.ts";

/**
 * Gemini Decision 1 through Google's Decisions API: a calibrated decision model like Jev, asked the same typed
 * questions. The model never sees question ids or option keys (the API sorts the keys), so the texts carry the meaning.
 */
export const GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions";

export interface GeminiOptions {
	apiKey: string;
	model: string;
	resolution: Resolution;
	url?: string;
	timeoutMs?: number;
}

export function geminiDecider(opts: GeminiOptions): DecisionModel {
	const url = opts.url || GEMINI_DECISIONS_URL;
	return {
		id: `gemini:${opts.model}@${opts.resolution}`,
		caps: { maxSide: 640 },
		async decide(req, ctx) {
			const request = wireRequest(opts.model, opts.resolution, req);
			let res: Response;
			let text: string;
			for (let attempt = 0; ; attempt++) {
				try {
					res = await fetch(url, {
						method: "POST",
						headers: { "Content-Type": "application/json", "x-goog-api-key": opts.apiKey },
						body: JSON.stringify(request),
						signal: AbortSignal.timeout(opts.timeoutMs ?? 20_000),
					});
				} catch (e) {
					ctx.exchange?.({ request, response: { error: (e as Error).message }, usage: null });
					throw new DecisionError(`gemini unreachable: ${(e as Error).message}`);
				}
				text = await res.text();
				// Over the per-minute token limit: wait as long as the API asks, a few times, rather than lose the decision.
				const wait = res.status === 429 && attempt < MAX_RATE_RETRIES ? retryDelayMs(res, text) : null;
				if (wait === null) break;
				ctx.exchange?.({ request, response: { status: res.status, body: parseJson(text) ?? text, retry_in_ms: wait }, usage: null });
				await new Promise((r) => setTimeout(r, wait));
			}
			const body = parseJson(text);
			const exchange: Exchange = { request, response: res.ok ? body : { status: res.status, body: body ?? text }, usage: readUsage(body) };
			ctx.exchange?.(exchange);
			if (!res.ok) throw new DecisionError(`gemini answered HTTP ${res.status}: ${text.slice(0, 400)}`);
			return readAnswers(req.questions, body);
		},
	};
}

/** The state as JSON text that names each image, then each image after a line with its name. */
export function wireRequest(model: string, resolution: Resolution, req: DecisionRequest): JsonObject {
	const names = (Object.keys(req.images) as ImageName[]).filter((n) => req.images[n]);
	const images = Object.fromEntries(names.map((n) => [n, `the image after the line "${imagePath(n)}:" below`]));
	const state = names.length ? { ...req.state, images } : req.state;
	const input: JsonObject[] = [{ type: "text", text: `State (JSON):\n${JSON.stringify(state, null, 1)}\n` }];
	for (const name of names) {
		const frame = req.images[name]!;
		input.push({ type: "text", text: `\n${imagePath(name)}:\n` });
		input.push({ type: "image", data: frame.data_b64, mime_type: frame.mime, resolution });
	}
	const questions: JsonObject = {};
	for (const [id, q] of Object.entries(req.questions)) questions[id] = wireQuestion(id, q);
	return { model, input, questions };
}

function wireQuestion(id: string, q: Question): JsonObject {
	if (q.type === "box") throw new DecisionError(`gemini has no box questions (${id})`);
	if (q.type === "bool") return { type: "noul", instructions: q.instructions, criteria: { true_description: q.criteria.true, false_description: q.criteria.false } };
	if (q.type === "choice") return { type: "choice", instructions: q.instructions, criteria: q.criteria };
	return { type: "score", instructions: q.instructions, criteria: q.criteria };
}

function readAnswers(questions: Record<string, Question>, body: unknown): Answers {
	const raw = (body as { answers?: Record<string, any> } | null)?.answers;
	if (!raw || typeof raw !== "object") throw new DecisionError("gemini returned no answers");
	const out: Answers = {};
	for (const [id, q] of Object.entries(questions)) {
		const a = raw[id];
		if (!a || typeof a !== "object") throw new DecisionError(`gemini gave no answer to ${id}`);
		out[id] = readAnswer(id, q, a);
	}
	return out;
}

function readAnswer(id: string, q: Question, a: any): Answer {
	const num = (v: unknown, what: string): number => {
		if (typeof v !== "number" || !Number.isFinite(v)) throw new DecisionError(`gemini returned an invalid ${what} for ${id}`);
		return v;
	};
	if (q.type === "choice") {
		if (a.type !== "choice" || typeof a.choice !== "string") throw new DecisionError(`gemini did not answer ${id} with a choice`);
		const probabilities = Object.fromEntries(Object.entries(a.probabilities ?? {}).map(([k, v]) => [k, num(v, `probability of ${k}`)]));
		return { type: "choice", choice: a.choice, probabilities, confidence: num(a.confidence, "confidence") };
	}
	if (q.type === "bool") {
		if (a.type !== "noul") throw new DecisionError(`gemini did not answer ${id} with a noul`);
		return { type: "bool", probability: num(a.noul, "noul") };
	}
	if (q.type === "box") throw new DecisionError(`gemini has no box questions (${id})`);
	if (a.type !== "score") throw new DecisionError(`gemini did not answer ${id} with a score`);
	return { type: "score", score: num(a.score, "score"), confidence: num(a.confidence, "confidence") };
}

const MAX_RATE_RETRIES = 3;
const MAX_RATE_WAIT_MS = 65_000;

function retryDelayMs(res: Response, text: string): number | null {
	const header = Number(res.headers.get("retry-after"));
	const said = /retry in (\d+(?:\.\d+)?)s/i.exec(text);
	const s = Number.isFinite(header) && header > 0 ? header : said ? Number(said[1]) : 30;
	const ms = Math.ceil(s * 1000) + 500;
	return ms <= MAX_RATE_WAIT_MS ? ms : null;
}

function readUsage(body: unknown): Exchange["usage"] {
	const u = (body as { usage?: { total_input_tokens?: number; total_output_tokens?: number } } | null)?.usage;
	if (!u) return null;
	return { input: u.total_input_tokens ?? 0, output: u.total_output_tokens ?? 0 };
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		return null;
	}
}
