import type { AssistantMessage, ImageContent, Message, TextContent, Tool, ToolCall } from "@earendil-works/pi-ai";
import type { Frame } from "./arm.ts";
import type { ChatModels } from "./models.ts";
import { makeRobot, type ProgramDeps } from "./program.ts";
import type { Recorder } from "./record.ts";
import { WRIST_CONVENTION } from "./words.ts";

/**
 * A vision-language model drives the arm directly: it sees the wrist picture and the arm's state after every action,
 * and acts through a few general tools (move the jaw tips, tilt, roll, grip, locate things with SAM 3). No skill
 * menu, no task programs: the model plans, looks and corrects; the harness only executes and shows the result.
 */

export interface AgentOptions {
	command: string;
	/** A pi-ai chat model spec, e.g. anthropic/claude-opus-5-5. */
	model: string;
	chat: ChatModels;
	deps: ProgramDeps;
	recorder: Recorder;
	signal: AbortSignal;
	maxTurns?: number;
	/** Called with a one-line account of each turn, for the terminal. */
	say?: (line: string) => void;
}

export interface AgentReport {
	done: boolean;
	success: boolean;
	summary: string;
	turns: number;
}

const SETTLE_MS = 800;
const FRAME_SIDE = 768;
/** Pictures older than this many tool results are dropped from the conversation (text kept), to bound its size. */
const KEEP_IMAGES = 6;
const MAX_MOVE_CM = 10;

const SYSTEM = `You control a real SO-101 robot arm (5 joints and a gripper) on a desk, through tools, to carry out a person's command.

How the arm is described:
- The jaw tips' position: pan_deg (rotation about the base; positive is the arm's right), reach_cm (horizontal distance from the base axis), height_cm (above the desk). pitch_deg is how far the jaws point down below horizontal (0 level, 90 straight down); roll_deg is the wrist's turn about the jaws' axis (about ±175° from its middle; a half turn with level jaws turns a held object upside down).
- The arm reaches about 14-40 cm out. Level jaws (pitch 0-10°) only reach from about 26 cm out; close in, the jaws must point steeply down.
- The gripper: 0% closed, about 85% wide open (the jaw tips then about 10 cm apart). When the jaws close on something, the grip reads "holding".
- The wrist camera rides on the gripper, looking along the jaws. ${WRIST_CONVENTION}
- Position estimates from the camera (locate) can be off by 2-3 cm, and the arm's own height reading by about 1 cm. Trust what you see in the picture over the numbers, and correct in small steps.

How to work:
- Act, then look at the picture the tool returns, then correct. Prefer several small moves you can check over one large one.
- Before closing the jaws, check in the picture that the object is between them. After lifting, check it rides with the jaws.
- Moves stop by themselves if the arm presses on something (the result says so).
- Call done when the command is carried out (or when you are sure it cannot be), with a short summary.`;

const TOOLS: Tool[] = [
	{ name: "look", description: "The current wrist picture and the arm's state.", parameters: { type: "object", properties: {} } },
	{
		name: "locate",
		description:
			"Outlines things in the wrist picture with SAM 3 (by name, and anything object-like), numbered on the picture, with each outline's estimated position on the desk (pan_deg, reach_cm of its centre and of its base nearest the camera) and size. Estimates can be 2-3 cm off.",
		parameters: { type: "object", properties: { what: { type: "string", description: "What to look for, e.g. 'white bottle'." } }, required: ["what"] },
	},
	{
		name: "move",
		description: `Moves the jaw tips relative to where they are, holding tilt and roll unless given: right_cm (the arm's right; negative is left), out_cm (away from the base; negative is in), up_cm (negative is down), tilt_deg (positive points the jaws further down), roll_deg (turns the wrist). Each distance at most ${MAX_MOVE_CM} cm. Returns the picture after.`,
		parameters: {
			type: "object",
			properties: {
				right_cm: { type: "number" },
				out_cm: { type: "number" },
				up_cm: { type: "number" },
				tilt_deg: { type: "number" },
				roll_deg: { type: "number" },
			},
		},
	},
	{
		name: "move_to",
		description: "Moves the jaw tips to an absolute position; any field left out stays as it is. Returns the picture after.",
		parameters: {
			type: "object",
			properties: { pan_deg: { type: "number" }, reach_cm: { type: "number" }, height_cm: { type: "number" }, pitch_deg: { type: "number" }, roll_deg: { type: "number" } },
		},
	},
	{
		name: "grip",
		description: "Opens the jaws (to pct, default 85) or closes them until they stop on something. Returns what the grip reads and the picture after.",
		parameters: { type: "object", properties: { action: { type: "string", enum: ["open", "close"] }, pct: { type: "number" } }, required: ["action"] },
	},
	{
		name: "done",
		description: "Ends the task.",
		parameters: { type: "object", properties: { success: { type: "boolean" }, summary: { type: "string" } }, required: ["success", "summary"] },
	},
];

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
const clampCm = (v: number | undefined) => (v === undefined ? undefined : Math.max(-MAX_MOVE_CM, Math.min(MAX_MOVE_CM, v)));
const image = (f: Frame | { data_b64: string }): ImageContent => ({ type: "image", data: f.data_b64, mimeType: "image/jpeg" });
const text = (t: string): TextContent => ({ type: "text", text: t });

export async function runAgent(o: AgentOptions): Promise<AgentReport> {
	const model = o.chat.resolve(o.model);
	const log: string[] = [];
	const r = makeRobot("agent", o.deps, o.signal, log);
	const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

	const state = async () => {
		const a = await r.arm();
		return `Arm: pan ${a.pan_deg}°, reach ${a.reach_cm} cm, jaw tips ${a.height_cm} cm up, pitch ${a.pitch_deg}°, roll ${a.roll_deg}°, gripper ${a.gripper_pct}% (${a.grip}).`;
	};
	const picture = async () => {
		await sleep(SETTLE_MS);
		const look = await o.deps.arm.frames(["wrist"], FRAME_SIDE);
		if (!look.frames.wrist) throw new Error(`no wrist frame (${look.missing.wrist ?? "missing"})`);
		return look.frames.wrist;
	};
	const seen = async (lead: string) => [text(`${lead}\n${await state()}`), image(await picture())];

	/** Runs one tool call; returns its result content and a one-line account. */
	const call = async (c: ToolCall): Promise<{ content: (TextContent | ImageContent)[]; line: string; end?: AgentReport }> => {
		const a = c.arguments as Record<string, unknown>;
		switch (c.name) {
			case "look":
				return { content: await seen("The picture now."), line: "look" };
			case "locate": {
				const what = String(a.what ?? "");
				const found = await r.candidates(what);
				const lines = found.candidates.map(
					(k) =>
						`${k.n} (${k.prompt}, score ${k.score}): centre ${k.centre ? `pan ${k.centre.pan_deg}°, reach ${k.centre.reach_cm} cm` : "off the desk plane"}; base ${k.foot ? `pan ${k.foot.pan_deg}°, reach ${k.foot.reach_cm} cm` : "?"}; ${k.whole ? "whole" : `cut off at the ${k.touches.join(", ")} edge`}`,
				);
				const content: (TextContent | ImageContent)[] = [text(lines.length ? `Outlines for "${what}":\n${lines.join("\n")}\n${await state()}` : `SAM outlined nothing whole for "${what}".\n${await state()}`)];
				if (found.outlined) content.push(image(found.outlined));
				return { content, line: `locate ${what}: ${found.candidates.length} outlines` };
			}
			case "move": {
				const d = { right: clampCm(num(a.right_cm)), out: clampCm(num(a.out_cm)), up: clampCm(num(a.up_cm)), tilt: num(a.tilt_deg), roll: num(a.roll_deg) };
				const now = await r.arm();
				const pan_deg = d.right ? (d.right / Math.max(now.reach_cm, 5)) * (180 / Math.PI) : undefined;
				const m = await r.move({ ...(pan_deg ? { pan_deg } : {}), ...(d.out ? { reach_cm: d.out } : {}), ...(d.up ? { height_cm: d.up } : {}), ...(d.tilt ? { pitch_deg: d.tilt } : {}), ...(d.roll ? { roll_deg: d.roll } : {}) });
				return { content: await seen(`Moved: ${m.result}.`), line: `move ${JSON.stringify(a)}: ${m.result}` };
			}
			case "move_to": {
				const p = { pan_deg: num(a.pan_deg), reach_cm: num(a.reach_cm), height_cm: num(a.height_cm), pitch_deg: num(a.pitch_deg), roll_deg: num(a.roll_deg) };
				const m = await r.moveTo(Object.fromEntries(Object.entries(p).filter(([, v]) => v !== undefined)));
				return { content: await seen(`Moved: ${m.result}.`), line: `move_to ${JSON.stringify(a)}: ${m.result}` };
			}
			case "grip": {
				const to = a.action === "close" ? "close" : "open";
				const g = await r.grip(to, to === "open" ? (num(a.pct) ?? 85) : undefined);
				return { content: await seen(`Gripper ${to}: ${g.result}; the grip reads ${g.grip}.`), line: `grip ${to}: ${g.grip}` };
			}
			case "done": {
				const report = { done: true, success: Boolean(a.success), summary: String(a.summary ?? ""), turns: 0 };
				return { content: [text("Ended.")], line: `done (${report.success ? "success" : "failed"}): ${report.summary}`, end: report };
			}
			default:
				return { content: [text(`No tool ${c.name}.`)], line: `unknown tool ${c.name}` };
		}
	};

	const messages: Message[] = [{ role: "user", content: [text(`Command: ${o.command}`), ...(await seen("The picture now."))], timestamp: Date.now() }];
	const maxTurns = o.maxTurns ?? 60;
	for (let turn = 1; turn <= maxTurns; turn++) {
		if (o.signal.aborted) return { done: false, success: false, summary: "stopped from outside", turns: turn - 1 };
		pruneImages(messages);
		const t0 = performance.now();
		const reply: AssistantMessage = await o.chat.models.completeSimple(model, { systemPrompt: SYSTEM, messages, tools: TOOLS }, { reasoning: "low", signal: o.signal });
		if (reply.stopReason === "error") throw new Error(`the model failed: ${reply.errorMessage ?? "unknown error"}`);
		messages.push(reply);
		const thought = reply.content.filter((c): c is TextContent => c.type === "text").map((c) => c.text).join(" ").trim();
		const calls = reply.content.filter((c): c is ToolCall => c.type === "toolCall");
		const thinkMs = Math.round(performance.now() - t0);
		if (!calls.length) {
			messages.push({ role: "user", content: [text("Use the tools to act, and call done when finished.")], timestamp: Date.now() });
			continue;
		}
		for (const c of calls) {
			const t1 = performance.now();
			let res: Awaited<ReturnType<typeof call>>;
			try {
				res = await call(c);
			} catch (e) {
				res = { content: [text(`Failed: ${(e as Error).message}`)], line: `${c.name} failed: ${(e as Error).message}` };
			}
			const ms = Math.round(performance.now() - t1);
			o.say?.(`  turn ${turn} [model ${thinkMs} ms, tool ${ms} ms] ${res.line}${thought ? `  — ${thought.slice(0, 160)}` : ""}`);
			await o.recorder.step({ task: "agent", step: turn, goal: o.command, what: "", skill: `agent:${c.name}`, amount: null, unit: null, p: null, ok: !res.line.includes("failed"), why: `${res.line}${thought ? ` | ${thought}` : ""}`, result: (c.arguments ?? {}) as never, log: log.splice(0), held: null, ms: thinkMs + ms });
			messages.push({ role: "toolResult", toolCallId: c.id, toolName: c.name, content: res.content, isError: false, timestamp: Date.now() } as Message);
			if (res.end) return { ...res.end, turns: turn };
		}
	}
	return { done: false, success: false, summary: `no done after ${maxTurns} turns`, turns: maxTurns };
}

/** Keeps only the newest KEEP_IMAGES pictures in tool results; older ones become a note, so the conversation stays small. */
function pruneImages(messages: Message[]): void {
	let kept = 0;
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i]!;
		if (m.role !== "toolResult" && m.role !== "user") continue;
		if (!Array.isArray(m.content)) continue;
		const has = m.content.some((c) => c.type === "image");
		if (!has) continue;
		if (kept < KEEP_IMAGES) {
			kept++;
			continue;
		}
		(m as { content: (TextContent | ImageContent)[] }).content = m.content.map((c) => (c.type === "image" ? text("[an earlier picture, no longer shown]") : c));
	}
}
