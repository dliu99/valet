<<<<<<< HEAD
import { setTimeout as sleep } from "node:timers/promises";
import { DecisionError, imagePath, type Answers, type DecisionModel, type DecisionRequest, type Exchange, type ImageName, type Json, type JsonObject, type Question, type Usage } from "../decision.ts";
import { readAnswers } from "./systemone.ts";

export const GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/";
export const GEMINI_DECISION_MODEL = "gemini-decision-1";

/** Per-minute limits are shared by every process on the key: wait them out, up to this long a request in all. */
const MAX_RATE_WAIT_MS = 120_000;
const BOX_SCALE = 1000;
const BOX_PROMPT = `For each key below, give the bounding box of what its text names in the image, as box_2d [ymin, xmin, ymax, xmax] \
on a 0-${BOX_SCALE} scale, with found true; give found false when it is not in the image.`;

export interface GeminiOptions {
	apiKey: string;
	/** Answers choice, score and yes/no questions with calibrated probabilities (the Decisions API). */
	model: string;
	/** Answers box questions, which the Decisions API has no type for, through generateContent. */
	boxModel: string;
	baseUrl?: string;
	maxSide?: number;
	timeoutMs?: number;
}

interface Call {
	model: string;
	url: URL;
	request: JsonObject;
	read(body: any): Answers;
	usage(body: any): Usage | null;
}

/**
 * Gemini as the decider. The Decisions API answers in System One's shape, so its probabilities come from the model, not
 * from numbers it writes. Box questions go to a chat model with a response schema; their confidence is its found flag.
 */
export function gemini(opts: GeminiOptions): DecisionModel {
	const base = (opts.baseUrl || GEMINI_BASE_URL).replace(/\/*$/, "/");
	return {
		id: `gemini:${opts.model}`,
		caps: { maxSide: opts.maxSide ?? 640 },
		async decide(req, ctx) {
			const kinds = new Set(Object.values(req.questions).map((q) => q.type === "box"));
			if (kinds.size > 1) throw new DecisionError("gemini: ask box questions in a request of their own");
			const call = kinds.has(true) ? boxCall(new URL(`models/${opts.boxModel}:generateContent`, base), opts.boxModel, req) : decisionCall(new URL("decisions", base), opts.model, req);
			let reply: Reply;
			try {
				reply = await post(call, opts.apiKey, opts.timeoutMs ?? 30_000);
			} catch (e) {
				ctx.exchange?.({ request: call.request, response: { error: (e as Error).message }, usage: null });
				throw new DecisionError(`${call.model} unreachable: ${(e as Error).message}`);
			}
			const exchange: Exchange = { request: call.request, response: reply.ok ? reply.body : { status: reply.status, body: reply.body ?? reply.text }, usage: reply.ok ? call.usage(reply.body) : null };
			ctx.exchange?.(exchange);
			if (!reply.ok) throw new DecisionError(failure(call.model, reply));
			return call.read(reply.body);
=======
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
>>>>>>> origin/main
		},
	};
}

<<<<<<< HEAD
function images(req: DecisionRequest) {
	return (Object.keys(req.images) as ImageName[]).flatMap((name) => (req.images[name] ? [{ name, frame: req.images[name]! }] : []));
}

function decisionCall(url: URL, model: string, req: DecisionRequest): Call {
	const shown = images(req);
	const state = shown.length ? { ...req.state, images: Object.fromEntries(shown.map((i) => [i.name, `the image labelled ${imagePath(i.name)}`])) } : req.state;
	const input: Json[] = [{ type: "text", text: `State:\n${JSON.stringify(state, null, 1)}` }];
	for (const { name, frame } of shown) input.push({ type: "text", text: `Image \`${imagePath(name)}\` (${frame.width}x${frame.height}):` }, { type: "image", data: frame.data_b64, mime_type: frame.mime });
	const questions: JsonObject = {};
	for (const [id, q] of Object.entries(req.questions)) questions[id] = wireQuestion(q);
	return {
		model,
		url,
		request: { model, input, questions },
		read: (body) => readAnswers(model, req.questions, body),
		usage: (body) => {
			const u = body?.usage;
			return u ? { input: u.total_input_tokens ?? 0, output: u.total_output_tokens ?? 0, thoughts: 0, model } : null;
		},
	};
}

function wireQuestion(q: Question): JsonObject {
	if (q.type === "bool") return { type: "noul", instructions: q.instructions, criteria: { true_description: q.criteria.true, false_description: q.criteria.false } };
	if (q.type === "box") throw new DecisionError("the Decisions API has no box questions");
	return { type: q.type, instructions: q.instructions, criteria: q.criteria };
}

/** Question ids never reach the model: the schema's keys are q0, q1, ... in question order. */
function boxCall(url: URL, model: string, req: DecisionRequest): Call {
	const ids = Object.keys(req.questions);
	const key = (i: number) => `q${i}`;
	const parts: Json[] = [];
	for (const { name, frame } of images(req)) parts.push({ text: `Image \`${imagePath(name)}\`:` }, { inlineData: { mimeType: frame.mime, data: frame.data_b64 } });
	parts.push({ text: `${BOX_PROMPT}\n${ids.map((id, i) => `${key(i)}: ${req.questions[id]!.instructions}`).join("\n")}` });
	const box = { type: "OBJECT", properties: { found: { type: "BOOLEAN" }, box_2d: { type: "ARRAY", items: { type: "INTEGER" }, minItems: 4, maxItems: 4 } }, required: ["found"] };
	const schema = { type: "OBJECT", properties: Object.fromEntries(ids.map((_, i) => [key(i), box])), required: ids.map((_, i) => key(i)) };
	return {
		model,
		url,
		// Thinking adds tens of seconds and does not help detection; "low" is the least Gemini 3 flash models accept.
		request: { contents: [{ role: "user", parts }], generationConfig: { responseMimeType: "application/json", responseSchema: schema, temperature: 0, thinkingConfig: { thinkingLevel: "low" } } },
		read: (body) => {
			const parts = (body?.candidates?.[0]?.content?.parts ?? []) as { text?: string; thought?: boolean }[];
			const text = parts.flatMap((p) => (p.text && !p.thought ? [p.text] : [])).join("");
			if (!text) throw new DecisionError(`${model} gave no answer${body?.promptFeedback?.blockReason ? ` (blocked: ${body.promptFeedback.blockReason})` : ""}`);
			let raw: Record<string, { found?: boolean; box_2d?: unknown }>;
			try {
				raw = JSON.parse(text);
			} catch {
				throw new DecisionError(`${model}'s answer is not JSON: ${text.slice(0, 200)}`);
			}
			return Object.fromEntries(ids.map((id, i) => [id, readBox(raw[key(i)])]));
		},
		usage: (body) => {
			const u = body?.usageMetadata;
			return u ? { input: u.promptTokenCount ?? 0, output: u.candidatesTokenCount ?? 0, thoughts: u.thoughtsTokenCount ?? 0, model: body.modelVersion ?? model } : null;
		},
	};
}

function readBox(a: { found?: boolean; box_2d?: unknown } | undefined): Answers[string] {
	const b = Array.isArray(a?.box_2d) && a.box_2d.length === 4 && a.box_2d.every((v) => typeof v === "number" && Number.isFinite(v)) ? (a.box_2d as number[]).map((v) => Math.min(1, Math.max(0, v / BOX_SCALE))) : null;
	if (!a?.found || !b) return { type: "box", box: { left: 0, top: 0, right: 0, bottom: 0 }, confidence: 0 };
	const [y0, x0, y1, x1] = b as [number, number, number, number];
	return { type: "box", box: { left: Math.min(x0, x1), top: Math.min(y0, y1), right: Math.max(x0, x1), bottom: Math.max(y0, y1) }, confidence: 1 };
}

interface Reply {
	ok: boolean;
	status: number;
	body: any;
	text: string;
	/** Set when the reply is a rate limit: the quotas it names, whether one is daily, and how long was waited. */
	limited?: { quotas: string[]; daily: boolean; waitedMs: number; tries: number };
}

/** POSTs, waiting out per-minute rate limits and brief overloads; a daily quota, or a wait past MAX_RATE_WAIT_MS, ends it. */
async function post(call: Call, apiKey: string, timeoutMs: number): Promise<Reply> {
	let waitedMs = 0;
	for (let tries = 1; ; tries++) {
		const res = await fetch(call.url, { method: "POST", headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey }, body: JSON.stringify(call.request), signal: AbortSignal.timeout(timeoutMs) });
		const text = await res.text();
		const body = parseJson(text);
		if (res.status !== 429 && res.status !== 500 && res.status !== 503) return { ok: res.ok, status: res.status, body, text };
		const quotas = quotaIds(body);
		const message = String((body as any)?.error?.message ?? "");
		const daily = quotas.some((q) => /PerDay/i.test(q)) || /per day|daily/i.test(message);
		const delay = retryDelayMs(body) ?? Math.min(30_000, 1000 * 2 ** tries) * (0.75 + Math.random() / 2);
		if (daily || waitedMs + delay > MAX_RATE_WAIT_MS) return { ok: false, status: res.status, body, text, limited: { quotas, daily, waitedMs, tries } };
		console.error(`${call.model}: HTTP ${res.status}${quotas.length ? ` (${quotas.join(", ")})` : ""} ${message.slice(0, 120)}; trying again in ${(delay / 1000).toFixed(1)} s`);
		await sleep(delay);
		waitedMs += delay;
	}
}

function failure(model: string, r: Reply): string {
	const message = String(r.body?.error?.message ?? r.text).slice(0, 300);
	const l = r.limited;
	if (l?.daily) return `${model}: the daily quota is used up (${l.quotas.join(", ")}); it resets at midnight Pacific time`;
	if (l) return `${model}: still HTTP ${r.status} after ${l.tries} tries over ${Math.round(l.waitedMs / 1000)} s${l.quotas.length ? ` (${l.quotas.join(", ")})` : ""}: ${message}`;
	return `${model} answered HTTP ${r.status}: ${message}`;
}

function details(body: any, type: string): any[] {
	return ((body?.error?.details ?? []) as { "@type"?: string }[]).filter((d) => d["@type"]?.endsWith(type));
}

function quotaIds(body: any): string[] {
	return details(body, "QuotaFailure").flatMap((d) => (d.violations ?? []).map((v: { quotaId?: string; quotaMetric?: string }) => v.quotaId ?? v.quotaMetric ?? "?"));
}

function retryDelayMs(body: any): number | undefined {
	const s = details(body, "RetryInfo")[0]?.retryDelay;
	const m = typeof s === "string" ? /^([\d.]+)s$/.exec(s) : null;
	return m ? Math.ceil(Number(m[1]) * 1000) : undefined;
=======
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
>>>>>>> origin/main
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		return null;
	}
}
