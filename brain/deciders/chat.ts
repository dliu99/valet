import type { Context, Model, Api } from "@earendil-works/pi-ai";
import type { Models } from "@earendil-works/pi-ai/models";
import { DecisionError, imagePath, type Answer, type Answers, type DecisionModel, type ImageName, type Question } from "../decision.ts";

const SYSTEM = `You answer structured questions about a robot arm from its state and camera images, the way a calibrated \
decision model would: for each question give probabilities, not explanations. Reply with one JSON object and nothing else.`;

const FORMAT = `Reply with one JSON object whose keys are the question ids:
- a choice question: {"probabilities": {"<option id>": p, ...}} over every option, summing to 1;
- a yes/no question: {"probability": p}, the probability that the answer is yes (true);
- a score question: {"score": s, "confidence": c}, s the position on its levels, numbered from 0 in the order given, and may \
fall between two levels;
- a box question: {"box": {"left": l, "top": t, "right": r, "bottom": b}, "confidence": c}, edges as fractions 0..1 of the image from its \
top-left corner.
`;

/** Any pi-ai chat model that takes images, asked for JSON probabilities, with thinking off. A benchmark, not calibrated. */
export function chatDecider(models: Models, model: Model<Api>): DecisionModel {
	const name = `${model.provider}/${model.id}`;
	if (!model.input.includes("image")) throw new Error(`${name} does not take images`);
	return {
		id: `chat:${name}`,
		caps: { maxSide: 1024 },
		async decide(req, ctx) {
			const names = Object.keys(req.images) as ImageName[];
			const content: Extract<Context["messages"][number], { role: "user" }>["content"] = [
				{ type: "text", text: `State:\n${JSON.stringify({ ...req.state, images: Object.fromEntries(names.map((n) => [n, `the image labelled ${imagePath(n)}`])) }, null, 2)}` },
			];
			for (const name of names) {
				const frame = req.images[name]!;
				content.push({ type: "text", text: `Image \`${imagePath(name)}\` (${frame.width}x${frame.height}):` });
				content.push({ type: "image", data: frame.data_b64, mimeType: frame.mime });
			}
			content.push({ type: "text", text: `Questions:\n${JSON.stringify(describe(req.questions), null, 2)}\n\n${FORMAT}` });
			let request: unknown = null;
			const ask = () =>
				// completeSimple without `reasoning` turns thinking off on every provider (anthropic, google, local).
				models.completeSimple(model, { systemPrompt: SYSTEM, messages: [{ role: "user", content, timestamp: Date.now() }] }, {
					// OpenAI-compatible servers (Ollama) take a JSON schema, so every question gets an answer; others ignore it.
					samplingParams: { response_format: { type: "json_schema", json_schema: { name: "answers", strict: true, schema: answerSchema(req.questions) } } },
					onPayload: (payload: unknown) => {
						request = payload;
						return undefined;
					},
				});
			let reply = await ask();
			// Over a rate limit (Google's free tier allows 15 requests a minute): wait as long as the provider asks, a few times.
			for (let attempt = 0; attempt < 3 && reply.stopReason === "error"; attempt++) {
				const wait = /\b429\b|RESOURCE_EXHAUSTED|rate.?limit/i.test(reply.errorMessage ?? "") ? retryDelayMs(reply.errorMessage!) : null;
				if (wait === null) break;
				ctx.exchange?.({ request, response: reply, usage: null });
				await new Promise((r) => setTimeout(r, wait));
				reply = await ask();
			}
			const usage = reply.usage ? { input: reply.usage.input, output: reply.usage.output } : null;
			ctx.exchange?.({ request, response: reply, usage });
			if (reply.stopReason === "error" || reply.stopReason === "aborted") throw new DecisionError(`${name}: ${reply.errorMessage ?? reply.stopReason}`);
			const text = reply.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
			return readChatAnswers(req.questions, text);
		},
	};
}

function retryDelayMs(message: string): number | null {
	const said = /retry in (\d+(?:\.\d+)?)s|"retryDelay":\s*\\?"(\d+)s/i.exec(message);
	const ms = Math.ceil(Number(said?.[1] ?? said?.[2] ?? 30) * 1000) + 500;
	return ms <= 65_000 ? ms : null;
}

function answerSchema(questions: Record<string, Question>) {
	const num = { type: "number" };
	const obj = (properties: Record<string, unknown>) => ({ type: "object", properties, required: Object.keys(properties), additionalProperties: false });
	return obj(
		Object.fromEntries(
			Object.entries(questions).map(([id, q]) => [
				id,
				q.type === "choice"
					? obj({ probabilities: obj(Object.fromEntries(Object.keys(q.criteria).map((k) => [k, num]))) })
					: q.type === "bool"
						? obj({ probability: num })
						: q.type === "box"
							? obj({ box: obj({ left: num, top: num, right: num, bottom: num }), confidence: num })
							: obj({ score: num, confidence: num }),
			]),
		),
	);
}

function describe(questions: Record<string, Question>) {
	return Object.fromEntries(
		Object.entries(questions).map(([id, q]) => [
			id,
			q.type === "bool" ? { type: "yes/no", instructions: q.instructions, criteria: q.criteria } : q,
		]),
	);
}

export function readChatAnswers(questions: Record<string, Question>, text: string): Answers {
	// A model may think aloud and correct itself between objects; the last object that answers a question is its answer.
	const ids = Object.keys(questions);
	const raw = jsonObjects(text).findLast((o) => ids.some((id) => id in o));
	if (!raw) throw new DecisionError(`the chat model's reply holds no JSON answers: ${text.slice(0, 200)}`);
	const out: Answers = {};
	for (const [id, q] of Object.entries(questions)) {
		const a = raw[id];
		if (!a) throw new DecisionError(`the chat model gave no answer to ${id}`);
		out[id] = readOne(id, q, a);
	}
	return out;
}

/** Every top-level {...} in the text that parses as a JSON object, in order. */
function jsonObjects(text: string): Record<string, any>[] {
	const out: Record<string, any>[] = [];
	let depth = 0;
	let start = -1;
	let inString = false;
	for (let i = 0; i < text.length; i++) {
		const c = text[i];
		if (inString) {
			if (c === "\\") i++;
			else if (c === '"') inString = false;
		} else if (c === '"') inString = depth > 0;
		else if (c === "{") {
			if (depth++ === 0) start = i;
		} else if (c === "}" && depth > 0 && --depth === 0) {
			try {
				const v = JSON.parse(text.slice(start, i + 1));
				if (v && typeof v === "object" && !Array.isArray(v)) out.push(v);
			} catch {}
		}
	}
	return out;
}

function readOne(id: string, q: Question, a: any): Answer {
	const p = (v: unknown) => Math.min(1, Math.max(0, Number(v) || 0));
	if (q.type === "choice") {
		const keys = Object.keys(q.criteria);
		const weights = keys.map((k) => p(a.probabilities?.[k]));
		const total = weights.reduce((s, w) => s + w, 0) || 1;
		const probabilities = Object.fromEntries(keys.map((k, i) => [k, weights[i]! / total]));
		const choice = keys.reduce((best, k) => (probabilities[k]! > probabilities[best]! ? k : best), keys[0]!);
		return { type: "choice", choice, probabilities, confidence: probabilities[choice]! };
	}
	if (q.type === "bool") return { type: "bool", probability: p(a.probability) };
	if (q.type === "box") {
		if (!a.box) throw new DecisionError(`the chat model gave no box for ${id}`);
		return { type: "box", box: { left: p(a.box.left), top: p(a.box.top), right: p(a.box.right), bottom: p(a.box.bottom) }, confidence: p(a.confidence) };
	}
	return { type: "score", score: Math.min(q.criteria.length - 1, Math.max(0, Number(a.score) || 0)), confidence: p(a.confidence) };
}
