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

/** Thinking adds tens of seconds and does not help these answers; "low" is the least Gemini 3 models accept. */
export const thinkingLow = (model: string): JsonObject => (/^gemini-3/.test(model) ? { thinkingConfig: { thinkingLevel: "low" } } : {});

/** A generateContent reply's answer text, without its thoughts. */
export function generatedText(model: string, body: any): string {
	const parts = (body?.candidates?.[0]?.content?.parts ?? []) as { text?: string; thought?: boolean }[];
	const text = parts.flatMap((p) => (p.text && !p.thought ? [p.text] : [])).join("");
	if (!text) throw new DecisionError(`${model} gave no answer${body?.promptFeedback?.blockReason ? ` (blocked: ${body.promptFeedback.blockReason})` : ""}`);
	return text;
}

export function generatedUsage(model: string, body: any): Usage | null {
	const u = body?.usageMetadata;
	return u ? { input: u.promptTokenCount ?? 0, output: u.candidatesTokenCount ?? 0, thoughts: u.thoughtsTokenCount ?? 0, model: body.modelVersion ?? model } : null;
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
		},
	};
}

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
		request: { contents: [{ role: "user", parts }], generationConfig: { responseMimeType: "application/json", responseSchema: schema, temperature: 0, ...thinkingLow(model) } },
		read: (body) => {
			const text = generatedText(model, body);
			let raw: Record<string, { found?: boolean; box_2d?: unknown }>;
			try {
				raw = JSON.parse(text);
			} catch {
				throw new DecisionError(`${model}'s answer is not JSON: ${text.slice(0, 200)}`);
			}
			return Object.fromEntries(ids.map((id, i) => [id, readBox(raw[key(i)])]));
		},
		usage: (body) => generatedUsage(model, body),
	};
}

function readBox(a: { found?: boolean; box_2d?: unknown } | undefined): Answers[string] {
	const b = Array.isArray(a?.box_2d) && a.box_2d.length === 4 && a.box_2d.every((v) => typeof v === "number" && Number.isFinite(v)) ? (a.box_2d as number[]).map((v) => Math.min(1, Math.max(0, v / BOX_SCALE))) : null;
	if (!a?.found || !b) return { type: "box", box: { left: 0, top: 0, right: 0, bottom: 0 }, confidence: 0 };
	const [y0, x0, y1, x1] = b as [number, number, number, number];
	return { type: "box", box: { left: Math.min(x0, x1), top: Math.min(y0, y1), right: Math.max(x0, x1), bottom: Math.max(y0, y1) }, confidence: 1 };
}

export interface Reply {
	ok: boolean;
	status: number;
	body: any;
	text: string;
	/** Set when the reply is a rate limit: the quotas it names, whether one is daily, and how long was waited. */
	limited?: { quotas: string[]; daily: boolean; waitedMs: number; tries: number };
}

/** POSTs, waiting out per-minute rate limits and brief overloads; a daily quota, or a wait past MAX_RATE_WAIT_MS, ends it. */
export async function post(call: { model: string; url: URL; request: object }, apiKey: string, timeoutMs: number): Promise<Reply> {
	let waitedMs = 0;
	for (let tries = 1; ; tries++) {
		const res = await fetch(call.url, { method: "POST", headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey }, body: JSON.stringify(call.request), signal: AbortSignal.timeout(timeoutMs) });
		const text = await res.text();
		const body = parseJson(text);
		if (res.status !== 429 && res.status !== 500 && res.status !== 503) return { ok: res.ok, status: res.status, body, text };
		const quotas = quotaIds(body);
		const message = String((body as any)?.error?.message ?? "");
		const daily = quotas.some((q) => /PerDay/i.test(q)) || /per day|daily/i.test(message);
		const delay = retryDelayMs(body, message) ?? Math.min(30_000, 1000 * 2 ** tries) * (0.75 + Math.random() / 2);
		if (daily || waitedMs + delay > MAX_RATE_WAIT_MS) return { ok: false, status: res.status, body, text, limited: { quotas, daily, waitedMs, tries } };
		console.error(`${call.model}: HTTP ${res.status}${quotas.length ? ` (${quotas.join(", ")})` : ""} ${message.slice(0, 120)}; trying again in ${(delay / 1000).toFixed(1)} s`);
		await sleep(delay);
		waitedMs += delay;
	}
}

export function failure(model: string, r: Reply): string {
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

/** RetryInfo's delay, else the message's "Please retry in 58s" (the Decisions API's 429s carry only that), plus up to 1 s so sharers of the key spread out. */
function retryDelayMs(body: any, message: string): number | undefined {
	const s = details(body, "RetryInfo")[0]?.retryDelay;
	const m = (typeof s === "string" ? /^([\d.]+)s$/.exec(s) : null) ?? /retry in ([\d.]+)\s*s\b/i.exec(message);
	return m ? Math.ceil(Number(m[1]) * 1000 + Math.random() * 1000) : undefined;
}

function parseJson(text: string): unknown {
	try {
		return JSON.parse(text);
	} catch {
		return null;
	}
}
