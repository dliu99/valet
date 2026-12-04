import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { Frame } from "./arm.ts";
import type { ChatModels } from "./models.ts";

/**
 * Whether a command was carried out, judged from pictures of the desk before and after by a model that is not told
 * what the planner did or claims. This is what a run is scored on: the planner's own "done" is its opinion.
 */

export interface Verdict {
	verdict: "done" | "partly" | "not done";
	/** What the command requires, one fact each, and whether the pictures after show it. */
	checks: { what: string; met: "yes" | "no" | "unclear"; evidence: string }[];
	/** Anything worse than before: food dropped, squashed or torn, things knocked or dragged. */
	damage: string[];
	summary: string;
}

const SYSTEM = `You grade whether a robot arm carried out a person's command on a desk, from pictures only. You are not told what the robot did or says it did.

You get pictures of the desk before the robot started and after it stopped, each set taken from the same places: a fixed camera beside the desk when there is one, and a camera on the robot's wrist, above the robot's base, looking left, straight ahead and right (up in those is away from the robot). The two black knitted shapes at the bottom of every picture are the robot's own jaws; they hide what is behind them, and anything held between them is still in the robot's hand, not set down.

Work it out in this order:
1. From the command and the before pictures, write down what a careful person would expect to see afterwards, as separate facts: what must be where, what must be on top of what and in what order, which way up. Where the command counts things ("the third plate"), settle which one that is from the before pictures and say how you counted.
2. For each fact, look at the after pictures and decide: yes, no, or unclear (hidden, or out of view). Say what you see that decides it.
3. List damage and mess: anything dropped, squashed, torn, knocked over, dragged or left somewhere it should not be.
4. Verdict: done only if every fact is yes and nothing is damaged; partly if some are; not done if none are, or the scene looks untouched.

Be strict. A stack that is askew, a filling hanging mostly off, a piece on the wrong plate are all no.

Answer with JSON only:
{"checks":[{"what":"...","met":"yes|no|unclear","evidence":"..."}],"damage":["..."],"verdict":"done|partly|not done","summary":"one or two sentences"}`;

const image = (f: Frame): ImageContent => ({ type: "image", data: f.data_b64, mimeType: "image/jpeg" });
const text = (t: string): TextContent => ({ type: "text", text: t });
const VIEWS = ["looking left", "looking straight ahead", "looking right"];

/** `before`, `after`: the wrist camera's views (left, ahead, right). `side`: the fixed camera beside the desk, before and after, when there is one. */
export async function judge(o: { command: string; before: Frame[]; after: Frame[]; side?: { before?: Frame; after?: Frame }; chat: ChatModels; model: string; signal?: AbortSignal }): Promise<Verdict> {
	const wrist = (name: string, frames: Frame[]) => frames.flatMap((f, i) => [text(`${name}, from the wrist, ${VIEWS[i] ?? `view ${i + 1}`}:`), image(f)]);
	const fixed = (name: string, f: Frame | undefined) => (f ? [text(`${name}, from a fixed camera beside the desk (it sees the whole desk and the arm from the side):`), image(f)] : []);
	const set = (name: string, frames: Frame[], side: Frame | undefined) => [...fixed(name, side), ...wrist(name, frames)];
	const reply = await o.chat.models.completeSimple(
		o.chat.resolve(o.model),
		{ systemPrompt: SYSTEM, messages: [{ role: "user", content: [text(`The command: "${o.command}"`), ...set("Before", o.before, o.side?.before), ...set("After", o.after, o.side?.after)], timestamp: Date.now() }] },
		{ reasoning: "medium", signal: o.signal },
	);
	if (reply.stopReason === "error") throw new Error(`the judge failed: ${reply.errorMessage ?? "unknown error"}`);
	const said = reply.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
	const v = JSON.parse(said.slice(said.indexOf("{"), said.lastIndexOf("}") + 1)) as Partial<Verdict>;
	return {
		verdict: v.verdict === "done" || v.verdict === "partly" ? v.verdict : "not done",
		checks: (v.checks ?? []).map((c) => ({ what: String(c.what), met: c.met === "yes" || c.met === "no" ? c.met : "unclear", evidence: String(c.evidence ?? "") })),
		damage: (v.damage ?? []).map(String),
		summary: String(v.summary ?? ""),
	};
}

export function verdictText(v: Verdict): string {
	return [`Judged: ${v.verdict}. ${v.summary}`, ...v.checks.map((c) => `- [${c.met}] ${c.what}: ${c.evidence}`), ...(v.damage.length ? [`Damage or mess: ${v.damage.join("; ")}`] : [])].join("\n");
}
