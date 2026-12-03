import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import type { AssistantMessage, ImageContent, Message, TextContent, Tool, ToolCall } from "@earendil-works/pi-ai";
import type { Frame } from "./arm.ts";
import type { ChatModels } from "./models.ts";
import { pick, place, tracer } from "./hands.ts";
import { makeRobot, type ProgramDeps } from "./program.ts";
import type { Json } from "./decision.ts";
import type { Recorder } from "./record.ts";

/**
 * A planner drives the arm: it knows the body from the arm manual (brain/arm-manual.md), moves the spoon tips and
 * sets the spoons' opening in small steps, asks the fast decision model yes/no questions about the picture for instant
 * feedback, and sees the wrist picture after every action, re-planning when a step does not go as expected.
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
	/** What the hand's two fingers are, as the decision model should look for one ("metal spoon"). */
	fingers?: string;
	/** Where each pick_up and set_down is logged, a line each (runs/bench.jsonl): what the hands are tuned against. */
	bench?: string;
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

/** How sure the decision model must be for step_until to take its yes. */
const SURE = 0.7;
/** A spoon that stops this far short of the opening it was sent to has met something. */
const STALL_PCT = 2;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

const MANUAL = readFileSync(new URL("./arm-manual.md", import.meta.url), "utf8");

/**
 * Agent skills (the SKILL.md convention): each folder under skills/ has a SKILL.md whose front matter gives a name and
 * a description. The planner is shown only those; it loads a skill's body when the task calls for it.
 */
interface AgentSkill {
	name: string;
	description: string;
	body: string;
}
function loadSkills(): AgentSkill[] {
	const dir = new URL("../skills/", import.meta.url);
	if (!existsSync(dir)) return [];
	return readdirSync(dir, { withFileTypes: true }).flatMap((d) => {
		const file = new URL(`${d.name}/SKILL.md`, dir);
		if (!d.isDirectory() || !existsSync(file)) return [];
		const m = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(readFileSync(file, "utf8"));
		const field = (k: string) => new RegExp(`^${k}:\\s*(.+)$`, "m").exec(m?.[1] ?? "")?.[1]?.trim();
		const [name, description] = [field("name"), field("description")];
		return m && name && description ? [{ name, description, body: m[2]!.trim() }] : [];
	});
}
const AGENT_SKILLS = loadSkills();

const SYSTEM = `You plan and drive a real SO-101 robot arm on a desk to carry out a person's command.

${MANUAL}

## Skills

${AGENT_SKILLS.map((k) => `- ${k.name}: ${k.description}`).join("\n") || "(none)"}

A skill is a written procedure for one kind of task. Load the one that fits with the skill tool before you move anything, and follow it.

## Your tools

- move, move_to: move the spoon tips. Each returns the picture after.
- spoons: set how far apart the spoons are. Returns the picture after, and says when they stopped early on something.
- step_until: repeat one small step (close, open, down, up, left, right, out, in) until a fast vision model answers yes to your question about the picture, or the step count runs out, or the arm meets something. It runs without you in between, a couple of seconds a step: use it whenever you would otherwise step and look several times for one yes/no fact.
- pick_up: picks up a flat, soft thing that is roughly under the open spoons, in code: one call from above it to holding it. set_down: carries what is held to a place and sets it down by feel. These are fast and do the fine work; your part is to bring the spoons roughly over the thing, and to look and decide when one of them says it failed.
- check: one yes/no question to the fast vision model about the picture now, with the probability of yes.
- choose: the fast vision model picks which of several statements best describes the picture now. It sees only the picture, not your plan: ask about what is visible, list the real alternatives, and never put the answer you hope for into the question.
- look: the picture and the arm's state now.

## How to work

- **One action a turn.** Every tool that moves the arm or the spoons takes "because": what you see in the picture that matters, and why this action follows. A second action in the same reply is not run: its picture did not exist when you chose it.
- Start with a short plan. Carry it out one small move at a time near the food.
- After every step, compare the picture with what you expected. When they differ, say why and change the plan: never repeat an attempt that failed without changing something and saying what.
- Call done when the command is carried out (or when you are sure it cannot be), with a short summary.`;

const STEPS = { close: "pct", open: "pct", down: "cm", up: "cm", left: "cm", right: "cm", out: "cm", in: "cm" } as const;
type StepKind = keyof typeof STEPS;

const TOOLS: Tool[] = [
	{
		name: "skill",
		description: `Loads a skill's full instructions. Skills: ${AGENT_SKILLS.map((k) => k.name).join(", ") || "none"}.`,
		parameters: { type: "object", properties: { name: { type: "string", enum: AGENT_SKILLS.map((k) => k.name) } }, required: ["name"] },
	},
	{
		name: "pick_up",
		description: "Picks up a flat, soft thing that is roughly under the open spoons, and lifts it back to this height. In code, without you: it gets both spoons clear of the thing by sight, comes down beside it to what it lies on (felt, not known), pinches its two side edges by force, and checks that it came up. It sets the spoons' opening itself. Before calling: be above the thing (8 cm or more above the desk), the fixed (left) spoon about 2 cm to the left of the thing's left edge, the tips about half way along its sides. It does not search far: more than a few centimetres off, it fails. On failure it opens, rises and says what it felt; look, change something, and say what.",
		parameters: {
			type: "object",
			properties: {
				what: { type: "string", description: "The thing, in a word or two as a vision model should look for it, e.g. 'bread'." },
				walled: { type: "boolean", description: "True when it lies in something with walls close around it (a dish): the opening is then fitted to the thing first, which takes longer." },
			},
			required: ["what"],
		},
	},
	{
		name: "set_down",
		description: "Sets down what the spoons hold. With pan_deg and reach_cm it first carries it there at this height; then it lowers until the spoons meet what is under them (the desk, a dish's floor, or a stack that takes the slice off them), lets go, and rises. Be at carrying height, clear of everything, before calling.",
		parameters: { type: "object", properties: { pan_deg: { type: "number" }, reach_cm: { type: "number" } } },
	},
	{
		name: "step_until",
		description: `Repeats one small step until the fast vision model answers yes (probability ${SURE} or more) to a yes/no question about the wrist picture, asked after every step. step: close or open (the spoons, by size percent), or down, up, left, right, out, in (the spoon tips, by size cm). Stops early when the arm or a spoon meets something. Returns each step's probability and the picture at the end.`,
		parameters: {
			type: "object",
			properties: {
				step: { type: "string", enum: Object.keys(STEPS) },
				size: { type: "number", description: "One step: percent for close/open (1-5), cm for the others (0.3-2)." },
				question: { type: "string", description: "Yes/no, about what the picture shows, e.g. 'Is the slice of bread squeezed between the two spoons?'" },
				max_steps: { type: "integer", description: "At most this many steps (1-10)." },
			},
			required: ["step", "size", "question", "max_steps"],
		},
	},
	{
		name: "check",
		description: "Asks the fast vision model a yes/no question about the wrist picture now (about 1 s). Returns the probability of yes.",
		parameters: { type: "object", properties: { question: { type: "string" } }, required: ["question"] },
	},
	{
		name: "choose",
		description: "The fast vision model picks which of 2-5 statements best describes the wrist picture now, with its probability. Give alternatives that cover what could be true, including the one you fear.",
		parameters: { type: "object", properties: { question: { type: "string" }, options: { type: "array", items: { type: "string" }, minItems: 2, maxItems: 5 } }, required: ["question", "options"] },
	},
	{ name: "look", description: "The current wrist picture and the arm's state.", parameters: { type: "object", properties: {} } },
	{
		name: "move",
		description: `Moves the spoon tips relative to where they are, holding tilt and roll unless given: right_cm (the arm's right; negative is left), out_cm (away from the base; negative is in), up_cm (negative is down), tilt_deg (positive points the spoons further down), roll_deg (turns the wrist). Each distance at most ${MAX_MOVE_CM} cm. Returns the picture after.`,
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
		description: "Moves the spoon tips to an absolute position; any field left out stays as it is. Returns the picture after.",
		parameters: {
			type: "object",
			properties: { pan_deg: { type: "number" }, reach_cm: { type: "number" }, height_cm: { type: "number" }, pitch_deg: { type: "number" }, roll_deg: { type: "number" } },
		},
	},
	{
		name: "spoons",
		description: "Sets how far apart the spoons are, as a percentage of the gripper's travel (0 shut, 100 fully open). It goes to that opening and stops there: it does not squeeze harder on what is between them. Returns the picture after.",
		parameters: { type: "object", properties: { pct: { type: "number" } }, required: ["pct"] },
	},
	{
		name: "done",
		description: "Ends the task.",
		parameters: { type: "object", properties: { success: { type: "boolean" }, summary: { type: "string" } }, required: ["success", "summary"] },
	},
];

/** The tools that move the arm or the spoons: one a turn, each with its reason. */
const ACTIONS = new Set(["move", "move_to", "spoons", "step_until", "pick_up", "set_down"]);
for (const t of TOOLS) {
	if (!ACTIONS.has(t.name)) continue;
	const p = t.parameters as { properties: Record<string, unknown>; required?: string[] };
	p.properties.because = { type: "string", description: "What you see in the picture that matters, and why this action follows from it. One or two sentences." };
	p.required = [...(p.required ?? []), "because"];
}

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
	/** The picture last shown to the planner, kept under runs/frames so a run can be read back with what it saw. */
	let shown: string | null = null;
	const seen = async (lead: string) => {
		const frame = await picture();
		shown = o.recorder.saveFrame(frame).sha256;
		return [text(`${lead}\n${await state()}`), image(frame)];
	};
	/** Sends the spoons to an opening; closing that stops short of it has met something. */
	/** Where the spoons were last sent: held apart from it, they are pressing on something. */
	let spoonsSent: number | undefined;
	const setSpoons = async (pct: number) => {
		const to = Math.max(0, Math.min(100, pct));
		spoonsSent = to;
		const g = await r.grip("open", to);
		const stalled = g.arm.gripper_pct - to > STALL_PCT;
		return { stalled, said: stalled ? `stopped early at ${g.arm.gripper_pct}%: the moving spoon met something` : `at ${g.arm.gripper_pct}%` };
	};

	/** What the spoons hold since the last pick_up, for letting it go; and the pictures the hands keep on the way. */
	let held: import("./hands.ts").Grip | null = null;
	const widths = new Map<string, number>();
	const snap = async (label: string) => {
		const frame = (await o.deps.arm.frames(["wrist"], FRAME_SIDE)).frames.wrist;
		if (frame) await o.recorder.step({ task: "agent", step: 0, goal: o.command, what: "", skill: "agent:look", amount: null, unit: null, p: null, ok: true, why: label, result: {}, log: [], held: null, ms: 0, frame: o.recorder.saveFrame(frame).sha256, output: label });
	};
	const bench = (leg: string, ok: boolean, ms: number, why: string, extra: Record<string, unknown>) => {
		if (!o.bench) return;
		mkdirSync(dirname(o.bench), { recursive: true });
		appendFileSync(o.bench, `${JSON.stringify({ t: new Date().toISOString(), leg, ok, s: Math.round(ms / 100) / 10, why, ...extra })}\n`);
	};

	/** Runs one tool call; returns its result content and a one-line account. */
	const call = async (c: ToolCall): Promise<{ content: (TextContent | ImageContent)[]; line: string; end?: AgentReport }> => {
		const a = c.arguments as Record<string, unknown>;
		switch (c.name) {
			case "look":
				return { content: await seen("The picture now."), line: "look" };
			case "choose": {
				const options = (Array.isArray(a.options) ? a.options : []).map(String).slice(0, 5);
				if (options.length < 2) return { content: [text("choose needs 2-5 options.")], line: "choose: bad arguments" };
				const q = String(a.question ?? "");
				const picked = await r.choose(q, Object.fromEntries(options.map((o, i) => [String(i + 1), o])));
				const said = options[Number(picked.choice) - 1] ?? "none of them";
				return { content: [text(`It picked: "${said}" (p ${picked.p}).`)], line: `choose "${q}": "${said}" (p ${picked.p})` };
			}
			case "check": {
				const q = String(a.question ?? "");
				const p = await r.check(q);
				return { content: [text(`p(yes) = ${p}`)], line: `check "${q}": ${p}` };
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
			case "skill": {
				const k = AGENT_SKILLS.find((x) => x.name === a.name);
				return k ? { content: [text(k.body)], line: `skill ${k.name}: loaded` } : { content: [text(`No skill ${String(a.name)}.`)], line: `skill ${String(a.name)}: unknown` };
			}
			case "spoons": {
				const pct = Math.max(0, Math.min(100, num(a.pct) ?? 0));
				const s = await setSpoons(pct);
				return { content: await seen(`Spoons sent to ${pct}%: ${s.said}.`), line: `spoons ${pct}%: ${s.said}` };
			}
			case "pick_up": {
				const what = String(a.what ?? "").trim();
				if (!what) return { content: [text("pick_up needs what.")], line: "pick_up: bad arguments" };
				const t = tracer(snap);
				const width_pct = widths.get(what);
				const got = await pick(r, { what, fingers: o.fingers ?? "metal spoon", walled: Boolean(a.walled), ...(width_pct !== undefined ? { width_pct } : {}) }, t);
				held = got.grip ?? null;
				// What a pinch felt is how wide these things are: the next one starts just wider than that, with no search.
				if (got.grip) widths.set(what, got.grip.touched_pct);
				bench("pick", got.ok, got.ms, got.why, { what, walled: Boolean(a.walled), phases: got.phases, grip: got.grip ?? null });
				return { content: await seen(`pick_up ${what}: ${got.ok ? "ok" : "failed"} in ${(got.ms / 1000).toFixed(1)} s: ${got.why}\n${t.lines.join("\n")}`), line: `pick_up ${what}: ${got.ok ? "ok" : "failed"}: ${got.why}` };
			}
			case "set_down": {
				const to = num(a.pan_deg) !== undefined && num(a.reach_cm) !== undefined ? { pan_deg: num(a.pan_deg)!, reach_cm: num(a.reach_cm)! } : undefined;
				const t = tracer(snap);
				const put = await place(r, { ...(to ? { to } : {}), touched_pct: held?.touched_pct ?? (await r.arm()).gripper_pct + 4 }, t);
				held = null;
				bench("place", put.ok, put.ms, put.why, { spot: put.spot ?? null, height_cm: put.height_cm ?? null });
				return { content: await seen(`set_down: ${put.ok ? "ok" : "failed"} in ${(put.ms / 1000).toFixed(1)} s: ${put.why}\n${t.lines.join("\n")}`), line: `set_down: ${put.ok ? "ok" : "failed"}: ${put.why}` };
			}
			case "step_until": {
				const kind = String(a.step) as StepKind;
				const unit = STEPS[kind];
				const question = String(a.question ?? "");
				if (!unit || !question) return { content: [text("step_until needs a step and a question.")], line: "step_until: bad arguments" };
				const size = unit === "pct" ? Math.max(1, Math.min(5, num(a.size) ?? 2)) : Math.max(0.3, Math.min(2, num(a.size) ?? 1));
				const max = Math.max(1, Math.min(10, Math.round(num(a.max_steps) ?? 5)));
				const trace: string[] = [];
				let spoonGoal: number | undefined;
				let ended = `no yes after ${max} steps`;
				for (let i = 1; i <= max; i++) {
					let met = "";
					if (unit === "pct") {
						// Each step is measured from where the spoons were sent, not where they got to: stepping from where
						// they stalled never asks for more than one step past it, and the stall goes unseen.
						spoonGoal = (spoonGoal ?? (await r.arm()).gripper_pct) + (kind === "open" ? size : -size);
						const s = await setSpoons(spoonGoal);
						if (s.stalled) met = s.said;
					} else {
						const now = await r.arm();
						const pan = kind === "left" || kind === "right" ? ((kind === "right" ? size : -size) / Math.max(now.reach_cm, 5)) * (180 / Math.PI) : 0;
						const m = await r.move({ ...(pan ? { pan_deg: pan } : {}), ...(kind === "out" || kind === "in" ? { reach_cm: kind === "out" ? size : -size } : {}), ...(kind === "up" || kind === "down" ? { height_cm: kind === "up" ? size : -size } : {}) });
						if (m.result !== "moved") met = m.result;
					}
					const p = await r.check(question);
					trace.push(`step ${i}: p(yes) ${p}${met ? ` (${met})` : ""}`);
					if (p >= SURE) {
						ended = `yes after ${i} step${i > 1 ? "s" : ""} (p ${p})`;
						break;
					}
					if (met) {
						ended = `stopped after ${i} step${i > 1 ? "s" : ""}: ${met}`;
						break;
					}
				}
				return { content: await seen(`${kind} ${size} ${unit} at a time until "${question}": ${ended}.\n${trace.join("\n")}`), line: `step_until ${kind} ${size} ${unit} "${question}": ${ended}` };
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
	await o.recorder.step({ task: "agent", step: 0, goal: o.command, what: "", skill: "agent:start", amount: null, unit: null, p: null, ok: true, why: "the picture the planner started from", result: {}, log: [], held: null, ms: 0, frame: shown, output: await state() });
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
		await o.recorder.turn({ task: "agent", turn, model: o.model, t: Date.now(), thought: thought || calls.map((c) => String((c.arguments as Record<string, unknown> | undefined)?.because ?? "")).filter(Boolean).join(" "), calls: calls.map((c) => ({ name: c.name, arguments: (c.arguments ?? {}) as Json })), ms: thinkMs });
		if (!calls.length) {
			messages.push({ role: "user", content: [text("Use the tools to act, and call done when finished.")], timestamp: Date.now() });
			continue;
		}
		let acted = false;
		for (const c of calls) {
			const t1 = performance.now();
			let res: Awaited<ReturnType<typeof call>>;
			shown = null;
			const because = String((c.arguments as Record<string, unknown> | undefined)?.because ?? "").trim();
			try {
				// One action a turn, and each with its reason: a second action sent with the first was decided before
				// its picture existed (a move down and a pinch in one reply closed the spoons unseen).
				if (ACTIONS.has(c.name) && acted) res = { content: [text("Not run: one action a turn. Look at the picture the first action returned, then decide this one.")], line: `${c.name}: not run (one action a turn)` };
				else if (ACTIONS.has(c.name) && !because) res = { content: [text("Not run: give `because`: what you see in the picture that matters, and why this action follows.")], line: `${c.name}: not run (no reason given)` };
				else {
					if (ACTIONS.has(c.name)) acted = true;
					res = await call(c);
				}
			} catch (e) {
				res = { content: [text(`Failed: ${(e as Error).message}`)], line: `${c.name} failed: ${(e as Error).message}` };
			}
			const ms = Math.round(performance.now() - t1);
			o.say?.(`  turn ${turn} [model ${thinkMs} ms, tool ${ms} ms] ${res.line}${thought ? `  — ${thought.slice(0, 160)}` : ""}`);
			await o.recorder.step({ task: "agent", step: turn, goal: o.command, what: "", skill: `agent:${c.name}`, amount: null, unit: null, p: null, ok: !res.line.includes("failed"), why: `${res.line}${thought || because ? ` | ${thought || because}` : ""}`, result: (c.arguments ?? {}) as never, log: log.splice(0), held: null, ms: thinkMs + ms, frame: shown, output: res.content.flatMap((x) => (x.type === "text" ? [x.text] : [])).join("\n") });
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
