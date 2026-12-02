import { setTimeout as sleep } from "node:timers/promises";
import type { Config } from "./config.ts";
import { DecisionError, requireKey, type Exchange, type JsonObject } from "./decision.ts";
import { failure, GEMINI_BASE_URL, generatedText, generatedUsage, post, thinkingLow } from "./deciders/gemini.ts";

export const ANTHROPIC_URL = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION = "2023-06-01";
const TIMEOUT_MS = 60_000;
/** Rate limits and overloads are waited out, up to this long a request in all. */
const MAX_WAIT_MS = 60_000;

export interface JudgeAsk {
	system: string;
	/** Each picture, sent after the words that name it. */
	pictures: { label: string; mime: string; data_b64: string }[];
	text: string;
	/** The answer's shape, a JSON Schema object: a forced tool's input for Claude, the response schema for Gemini. */
	answer: { name: string; description: string; schema: JsonObject };
}

/** A model that judges a checkpoint from pictures and answers with one JSON object. */
export interface Judge {
	id: string;
	ask(a: JudgeAsk, exchange: (e: Exchange) => void): Promise<Record<string, unknown>>;
}

/** `model` when it is a Claude model and ANTHROPIC_API_KEY is set; otherwise `fallback`, a Gemini model. */
export function makeJudge(cfg: Config["judge"]): Judge {
	const claude = cfg.model.startsWith("claude-");
	const anthropicKey = process.env.ANTHROPIC_API_KEY;
	if (claude && anthropicKey) return anthropicJudge(cfg.model, anthropicKey);
	const model = claude ? cfg.fallback : cfg.model;
	if (!model.startsWith("gemini-")) throw new Error(`the judge is a claude-* or gemini-* model, got ${JSON.stringify(model)}`);
	if (claude) console.error(`ANTHROPIC_API_KEY is not set: ${model} judges instead of ${cfg.model}`);
	return geminiJudge(model, requireKey("GEMINI_API_KEY", `the judge ${model}`));
}

function anthropicJudge(model: string, apiKey: string): Judge {
	return {
		id: `anthropic:${model}`,
		async ask(a, exchange) {
			const pictures = a.pictures.flatMap((p) => [{ type: "text", text: `${p.label}:` }, { type: "image", source: { type: "base64", media_type: p.mime, data: p.data_b64 } }]);
			const request = {
				model,
				max_tokens: 1024,
				system: a.system,
				tools: [{ name: a.answer.name, description: a.answer.description, input_schema: a.answer.schema }],
				tool_choice: { type: "tool", name: a.answer.name },
				messages: [{ role: "user", content: [...pictures, { type: "text", text: a.text }] }],
			};
			let r: Awaited<ReturnType<typeof anthropicPost>>;
			try {
				r = await anthropicPost(request, apiKey);
			} catch (e) {
				exchange({ request, response: { error: (e as Error).message }, usage: null });
				throw new DecisionError(`${model} unreachable: ${(e as Error).message}`);
			}
			const u = r.body?.usage;
			exchange({ request, response: r.ok ? r.body : { status: r.status, body: r.body ?? r.text }, usage: r.ok && u ? { input: u.input_tokens ?? 0, output: u.output_tokens ?? 0, model: r.body.model ?? model } : null });
			if (!r.ok) throw new DecisionError(`${model} answered HTTP ${r.status}: ${String(r.body?.error?.message ?? r.text).slice(0, 300)}`);
			const use = ((r.body?.content ?? []) as { type: string; name?: string; input?: unknown }[]).find((c) => c.type === "tool_use" && c.name === a.answer.name);
			if (!use?.input || typeof use.input !== "object") throw new DecisionError(`${model} did not answer with ${a.answer.name}`);
			return use.input as Record<string, unknown>;
		},
	};
}

async function anthropicPost(request: { model: string }, apiKey: string): Promise<{ ok: boolean; status: number; body: any; text: string }> {
	let waitedMs = 0;
	for (let tries = 1; ; tries++) {
		const res = await fetch(ANTHROPIC_URL, {
			method: "POST",
			headers: { "content-type": "application/json", "x-api-key": apiKey, "anthropic-version": ANTHROPIC_VERSION },
			body: JSON.stringify(request),
			signal: AbortSignal.timeout(TIMEOUT_MS),
		});
		const text = await res.text();
		const body = parseJson(text);
		// 529 is Anthropic's "overloaded".
		if (res.status !== 429 && res.status !== 500 && res.status !== 529) return { ok: res.ok, status: res.status, body, text };
		const after = Number(res.headers.get("retry-after"));
		const delay = after > 0 ? after * 1000 : Math.min(20_000, 1000 * 2 ** tries);
		if (waitedMs + delay > MAX_WAIT_MS) return { ok: false, status: res.status, body, text };
		console.error(`${request.model}: HTTP ${res.status}; trying again in ${(delay / 1000).toFixed(1)} s`);
		await sleep(delay);
		waitedMs += delay;
	}
}

function geminiJudge(model: string, apiKey: string): Judge {
	const url = new URL(`models/${model}:generateContent`, GEMINI_BASE_URL);
	return {
		id: `gemini:${model}`,
		async ask(a, exchange) {
			const pictures = a.pictures.flatMap((p) => [{ text: `${p.label}:` }, { inlineData: { mimeType: p.mime, data: p.data_b64 } }]);
			const request = {
				systemInstruction: { parts: [{ text: a.system }] },
				contents: [{ role: "user", parts: [...pictures, { text: a.text }] }],
				generationConfig: { responseMimeType: "application/json", responseSchema: geminiSchema(a.answer.schema), temperature: 0, ...thinkingLow(model) },
			};
			let reply: Awaited<ReturnType<typeof post>>;
			try {
				reply = await post({ model, url, request }, apiKey, TIMEOUT_MS);
			} catch (e) {
				exchange({ request, response: { error: (e as Error).message }, usage: null });
				throw new DecisionError(`${model} unreachable: ${(e as Error).message}`);
			}
			exchange({ request, response: reply.ok ? reply.body : { status: reply.status, body: reply.body ?? reply.text }, usage: reply.ok ? generatedUsage(model, reply.body) : null });
			if (!reply.ok) throw new DecisionError(failure(model, reply));
			const text = generatedText(model, reply.body);
			try {
				return JSON.parse(text) as Record<string, unknown>;
			} catch {
				throw new DecisionError(`${model}'s answer is not JSON: ${text.slice(0, 200)}`);
			}
		},
	};
}

/** JSON Schema to Gemini's response schema: upper-case types, no additionalProperties. */
function geminiSchema(s: JsonObject): JsonObject {
	const out: JsonObject = {};
	for (const [k, v] of Object.entries(s)) {
		if (k === "additionalProperties") continue;
		if (k === "type") out[k] = String(v).toUpperCase();
		else if (k === "properties") out[k] = Object.fromEntries(Object.entries(v as JsonObject).map(([name, p]) => [name, geminiSchema(p as JsonObject)]));
		else if (k === "items") out[k] = geminiSchema(v as JsonObject);
		else out[k] = v;
	}
	return out;
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		return null;
	}
}
