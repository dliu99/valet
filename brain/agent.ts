import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import type { AssistantMessage, ImageContent, Message, TextContent, Tool, ToolCall } from "@earendil-works/pi-ai";
import type { ArmState, Frame } from "./arm.ts";
import type { ChatModels } from "./models.ts";
import { edgesPick, lift, lowerToSurface, pinch, release, riseTo, type Pinch, type Squeeze } from "./hands.ts";
import { judge, verdictText, type Verdict } from "./judge.ts";
import { makeRobot, type ProgramDeps } from "./program.ts";
import type { Json } from "./decision.ts";
import type { Recorder } from "./record.ts";

/**
 * A planner drives the arm: it knows the body from the arm manual (brain/arm-manual.md), sees the desk from above
 * before it starts, writes its plan down, and carries it out one action at a time. It puts the jaws somewhere by
 * pointing at a spot in a picture; the hand tells it what it feels; it sees the wrist picture after every action and
 * re-plans when a step does not go as expected. When it stops, the desk is looked at again from above and judged
 * against the command by a model that is not told what the planner did.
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
	/** Where each run's verdict is logged, a line each (runs/bench.jsonl). */
	bench?: string;
	/** Called with a one-line account of each turn, for the terminal. */
	say?: (line: string) => void;
}

export interface AgentReport {
	done: boolean;
	/** The judge's verdict when there is one; the planner's own claim otherwise. */
	success: boolean;
	summary: string;
	turns: number;
	verdict?: Verdict;
}

const SETTLE_MS = 800;
/** How hard the planner thinks before each action: at "low" it acted on a first reading of the picture and rarely revised. */
const REASONING = "medium";
const FRAME_SIDE = 768;
/** Pictures older than this many are dropped from the conversation (text kept), to bound its size. */
const KEEP_IMAGES = 6;
const MAX_MOVE_CM = 10;
/**
 * Where the desk is looked at from, at the start and for the judge at the end: the jaws above the base, looking down
 * and out, turned to the left, straight ahead and to the right. From here one picture takes in about 45 cm of desk.
 */
const SURVEY = { roll_deg: -90, pans: [-40, 0, 40] } as const;
/** Where the tips go for the survey, the first the arm can reach: the bare jaws' first; spoons reach 10 cm further, so their tips are further out. */
const SURVEY_AT = [
	{ reach_cm: 16, height_cm: 22, pitch_deg: 50 },
	{ reach_cm: 26, height_cm: 18, pitch_deg: 50 },
	{ reach_cm: 28, height_cm: 16, pitch_deg: 45 },
] as const;
const SURVEY_VIEWS = ["looking left", "looking straight ahead", "looking right"];
/** A run that has not finished by now stops acting and is judged on what is on the desk. */
const BUDGET_S = 300;
/**
 * grab and set_down: how each kind of thing is taken. jaws: the opening the jaws come down with; under: what is put
 * over the spot pointed at; press: stay pressed on it while closing; thin: nothing to feel between shut jaws.
 */
const GRIPS = {
	ring: { jaws_pct: 36, under: "fixed jaw", squeezes: ["firm", "hard"], press: false, thin: false },
	slice: { jaws_pct: 30, under: "middle", squeezes: ["gentle"], press: true, thin: true },
	block: { jaws_pct: 45, under: "middle", squeezes: ["gentle", "firm"], press: false, thin: false },
	// Plastic spoons squeezing a bagel half "firm" held it through the test lift and let it go on the way up, four times.
	edges: { jaws_pct: 45, under: "middle", squeezes: ["max"], press: false, thin: false },
} as const satisfies Record<string, { jaws_pct: number; under: "fixed jaw" | "middle"; squeezes: readonly Squeeze[]; press: boolean; thin: boolean }>;
type GripKind = keyof typeof GRIPS;
/**
 * What the fast vision model is asked before the jaws come down, about the picture with the landing rings drawn on
 * it, and the answer each needs. A grab whose answers are wrong does not come down. It is good at whether a drawn
 * ring is on a named thing or well off it. It cannot place a ring to the centimetre: on real pictures of a bagel it
 * gave 0.62-0.70 for a ring in the hole and for one on the crust 2 cm from it, and 0.14-0.24 for rings 3 cm or more
 * away, and it held back a grab whose jaw was over the hole (0.38). So it is not asked about a ring's hole: whether
 * the jaw went down the hole is felt, by how low it gets.
 */
const GATES: Record<GripKind, (what: string) => { ask: string; want: boolean; fail: string; sure?: number }[]> = {
	ring: (what) => [
		{ ask: `A magenta ring is drawn on the picture. Is the magenta ring on the ${what}?`, want: false, fail: "the moving jaw (magenta ring) would come down on it, not beside it" },
	],
	slice: (what) => [
		{ ask: `A cyan ring is drawn on the picture. Is the cyan ring on the ${what}?`, want: true, fail: "the fixed jaw (cyan ring) would miss it" },
		{ ask: `A magenta ring is drawn on the picture. Is the magenta ring on the ${what}?`, want: true, fail: "the moving jaw (magenta ring) would miss it" },
	],
	// With spoons no rings are drawn (their landing is not known well enough): the planner judges the picture, and
	// the hand feels whether they came down beside the piece.
	edges: () => [],
	block: (what) => [
		{ ask: `A cyan ring is drawn on the picture. Is the cyan ring on the ${what}?`, want: false, fail: "the fixed jaw (cyan ring) would come down on it, not beside it" },
		{ ask: `A magenta ring is drawn on the picture. Is the magenta ring on the ${what}?`, want: false, fail: "the moving jaw (magenta ring) would come down on it, not beside it" },
	],
};
/** grip "edges": each tip comes down this far outside the edge pointed at. */
const EDGE_ROOM_CM = 1.0;
/** How far above the piece's top the spoons stop for a last look before coming down beside it. */
const CHECK_ABOVE_CM = 1.5;
const FAST_DPS_UP = 30;
const SPOONS_LEVEL_ROLL_DEG = -115;
/** The spoons have come down about this much nearer the arm than the spot aimed at, every time (runs 4404, 4467 and the hand tests): aim that much further out. */
const SPOONS_LAND_SHORT_CM = 4;
const SPOONS_MEET_PCT = 10;
const SPOONS_PCT_PER_CM = 2.7;
const SPOONS_WIDEST_PCT = 60;
/** A grab pointed at from close still only hovers when the spot is further than this from the jaws: aim is weakest at the picture's edge. */
const COMMIT_WITHIN_CM = 3.5;
/** A point is aimed at from close when its picture was taken with the jaws pointing down and no more than this far above it. */
const CLOSE_ABOVE_CM = { grab: 10, set_down: 15 };
/** Where grab hovers before its last look, where it comes down from, and how high things are carried. */
const LOOK_ABOVE_CM = 6;
const DROP_FROM_CM = 4;
const CARRY_CM = 12;
/** A jaw that stops this far short of the opening it was sent to has met something. */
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

const SYSTEM = `You plan and drive a real SO-101 robot arm on a desk to carry out a person's command. Nothing about the desk is known in advance: what is on it, and where, is what you see in the pictures.

${MANUAL}

## Skills

${AGENT_SKILLS.map((k) => `- ${k.name}: ${k.description}`).join("\n") || "(none)"}

A skill is written know-how for one kind of task. Load the ones that fit with the skill tool before you plan.

## Your tools

- survey: looks at the whole desk from above (three pictures: left, ahead, right). You are given one at the start.
- mark: gives a name to a spot in a picture, to go back to later.
- plan, step: write your plan down, and tick its steps off.
- grab: takes a thing you point at, in one call: goes over it, comes down by touch, closes on it, test-lifts it and carries it up. set_down: puts what is held on a spot you point at, and lets go. These two are how things get moved.
- go_to, move, jaws, lower, pinch, lift, release: the single steps those are made of, for when one of them has to be done differently or a grab went wrong.
- look: the picture and the arm's state now. check, choose: a quick question to a fast vision model about the picture now.
- done: ends the task.

Every picture has a name (P1, P2, ...) and a size in pixels, with thin yellow lines every 64 pixels labelled with their x and y. Point at a spot by its picture and its x (from the left edge) and y (from the top edge): read them off the lines.

## How to work

1. **See.** Study the survey pictures. Say what is on the desk and where, and mark every thing and place the command involves. When the command counts or names things ("the third plate", "the bottom half"), settle which one that is, and say how you decided.
2. **Plan.** Call plan with the steps in order, before anything else moves: one step for each thing carried (what, from where, to where, and how it must end up), in the order that makes the result right. Think the whole command through first: what goes underneath goes first.
3. **Act, one action a turn.** Every tool that moves the arm takes "because": what you see in the picture that matters, and why this action follows. A second action in the same reply is not run: its picture did not exist when you chose it. Tools that do not move the arm (mark, plan, step) can go in the same reply as an action.
4. **Check each result against the picture** before the next action. When it is not what you expected, say why and change something: never repeat an attempt that failed without changing something and saying what. Tick a step done only when a picture shows it done.
5. **Mind the clock.** You have ${BUDGET_S / 60} minutes in all; the time left is shown after every action. A piece carried takes about four actions. When a piece has failed three times, mark its step failed and go on with what can still be done: a result with one part missing beats running out of time on it.
6. **done** when the command is carried out, or when no more of it can be. Leave the jaws open and clear of the food. The desk is then looked at from above and judged against the command by someone who has not seen what you did.`;

const TOOLS: Tool[] = [
	{
		name: "skill",
		description: `Loads a skill's full instructions. Skills: ${AGENT_SKILLS.map((k) => k.name).join(", ") || "none"}.`,
		parameters: { type: "object", properties: { name: { type: "string", enum: AGENT_SKILLS.map((k) => k.name) } }, required: ["name"] },
	},
	{
		name: "survey",
		description: "Rises above the base and takes three pictures of the desk: looking left, straight ahead and right. Use it to find things, and to see the result of your work as the judge will. Whatever the jaws hold stays held.",
		parameters: { type: "object", properties: {} },
	},
	{
		name: "mark",
		description: "Names a spot in a picture so you can go_to it later, after that picture is gone: a plate's middle, a thing's middle. top_cm is how high above the desk that spot is (0 for a plate or the desk, the thing's height for its top). A mark made from a closer picture is more exact; make it again when you get one.",
		parameters: {
			type: "object",
			properties: { name: { type: "string" }, picture: { type: "string", description: "The picture's name, e.g. P2 (default: the newest)." }, x: { type: "number" }, y: { type: "number" }, top_cm: { type: "number" } },
			required: ["name", "x", "y", "top_cm"],
		},
	},
	{
		name: "plan",
		description: "Writes down the plan: the steps in order, each one thing to carry or do, with where it ends up. Calling it again replaces the plan (do that when the plan has to change). It is shown back to you after every action.",
		parameters: { type: "object", properties: { steps: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 12 } }, required: ["steps"] },
	},
	{
		name: "step",
		description: "Sets the state of one plan step: doing, done (only when a picture shows it), or failed, with a note.",
		parameters: { type: "object", properties: { n: { type: "integer" }, state: { type: "string", enum: ["doing", "done", "failed"] }, note: { type: "string" } }, required: ["n", "state"] },
	},
	{
		name: "grab",
		description:
			"Takes the thing at a spot you point at: a mark, or (x, y) in a picture, lying top_cm above the desk. grip says how: ring (a bagel half, a doughnut: point at the middle of the hole's opening, top_cm the ring's height; the fixed jaw goes down the hole and the ring's wall is squeezed against it by the moving jaw), slice (a thin soft thing lying flat: point at its middle; the jaws come down on it either side of that point, press, and gather it as they shut), block (a solid piece narrower than the jaws: point at its middle, and give jaws_pct about 2 cm wider than it), edges (squeezing a piece by two opposite edges, the spoons' way: give (x, y) at the middle of its left edge and (x2, y2) at the middle of its right edge, in the same picture, at its top's height; the opening is worked out to put each tip 1.5 cm outside its edge). Pointed at from far (a survey picture, a mark made from one), it only goes to hover over the spot and returns the picture: point again in that picture, using the plumb lines, and call grab again. Pointed at from close, it does the rest: fine aim, a check by the fast vision model that each jaw is over what it should be (if not, it stays up and says which), down by touch, pinch, a 1.5 cm test lift, then up to carrying height. It returns what it felt at each stage and the picture; anything but held, it has let go and risen. turn_deg turns the wrist first.",
		parameters: {
			type: "object",
			properties: {
				mark: { type: "string" },
				picture: { type: "string", description: "The picture's name, e.g. P7 (default: the newest)." },
				x: { type: "number" },
				y: { type: "number" },
				top_cm: { type: "number", description: "How high above the desk the spot you point at is: 0 for something flat on a plate, the thing's height for the top of a ring's hole. A wrong height puts the jaws off by about half the error." },
				grip: { type: "string", enum: ["ring", "slice", "block", "edges"] },
				x2: { type: "number", description: "grip edges only: x of the second edge; (x, y) is then the first edge, and the tips close across the line between them." },
				y2: { type: "number" },
				jaws_pct: { type: "number", description: "The opening to come down with (default: 36 for a ring, 30 for a slice)." },
				turn_deg: { type: "number", description: "Turn the wrist by this much first (it stays turned for later grabs until turned back). Negative lowers the moving (right) tip and raises the fixed (left) one, positive the opposite: the way to level the tips when one rode up on the piece. Large turns also swing the line the tips close along." },
				commit: { type: "boolean", description: "grip edges only: after a grab left the spoons ready just above the piece, come straight down from there, squeeze and lift. No point is needed." },
				ready: { type: "string", description: "grip edges: a yes/no question of your own for the fast vision model, asked once the spoons are down beside the piece, just before the squeeze; yes must mean it is right to squeeze (for example: \"Is the bagel half lying between the two metal spoons, one spoon on each side of it?\"). It sees only the picture; ask about what is plainly visible. On no, nothing is squeezed and you get the picture." },
				what: { type: "string", description: "What the thing is, in two or three plain words a stranger would use for it in the picture (\"bagel\", \"slice of turkey\"): the fast vision model is asked about it by this name." },
			},
			required: ["grip", "what", "top_cm"],
		},
	},
	{
		name: "push",
		description:
			"Slides a piece along the surface it lies on, with the spoons (or jaws) shut: point at (x, y), a spot on the surface just beside the piece on the side you push from, and at (x2, y2), where that spot should end up, both in one close picture. The hand closes, comes down by feel at (x, y), slides straight to (x2, y2) about 1 cm off the surface, and rises. Use it to move a piece off a plate's raised rim, or away from another piece, so there is flat room on both sides to take it. Returns the picture.",
		parameters: {
			type: "object",
			properties: { picture: { type: "string" }, x: { type: "number" }, y: { type: "number" }, x2: { type: "number" }, y2: { type: "number" } },
			required: ["x", "y", "x2", "y2"],
		},
	},
	{
		name: "set_down",
		description:
			"Puts what is held down on a spot you point at (a mark, or x, y in a picture, lying top_cm above the desk) and lets go: a ring's hole ends over the spot; a slice or a block ends with its middle over it. Pointed at from far, it only carries the thing to above the spot and returns the picture: point again in that picture and call set_down again. Pointed at from close, it aims, lowers until the thing rests, opens the jaws and rises. Returns the picture.",
		parameters: {
			type: "object",
			properties: {
				mark: { type: "string" },
				picture: { type: "string", description: "The picture's name (default: the newest)." },
				x: { type: "number" },
				y: { type: "number" },
				top_cm: { type: "number", description: "How high above the desk the surface it goes onto is: 0 for a plate, the height of the stack for the top of a stack. A wrong height puts the piece off by about half the error." },
			},
			required: ["top_cm"],
		},
	},
	{
		name: "go_to",
		description:
			"Moves the jaws to above a spot, without taking anything: either a mark, or a point (x, y) in a picture, lying top_cm above the desk. `under` says what comes over the spot: the fixed jaw's tip (default), or the middle between the two jaws. The jaw tips end height_cm above the desk (default 10), pointing as steeply down as the arm can there. jaws_pct sets the opening first. From a survey picture it lands within a few centimetres; from a close one, within one. Returns the picture after.",
		parameters: {
			type: "object",
			properties: {
				mark: { type: "string" },
				picture: { type: "string", description: "The picture's name, e.g. P7 (default: the newest)." },
				x: { type: "number" },
				y: { type: "number" },
				top_cm: { type: "number", description: "How high above the desk the spot is (default 0)." },
				under: { type: "string", enum: ["fixed jaw", "middle"] },
				height_cm: { type: "number" },
				jaws_pct: { type: "number" },
			},
		},
	},
	{
		name: "move",
		description: `Moves the jaws relative to where they are, holding tilt and roll unless given: right_cm (the arm's right; negative is left), out_cm (away from the base; negative is in), up_cm (negative is down), tilt_deg (positive points the jaws further down), turn_deg (turns the wrist: positive turns the desk clockwise in the picture, the jaws staying put). Each distance at most ${MAX_MOVE_CM} cm. Returns the picture after.`,
		parameters: { type: "object", properties: { right_cm: { type: "number" }, out_cm: { type: "number" }, up_cm: { type: "number" }, tilt_deg: { type: "number" }, turn_deg: { type: "number" } } },
	},
	{
		name: "jaws",
		description: "Sets how far apart the jaws are, as a percentage of the gripper's travel (0 shut, 100 fully open). It goes to that opening and stops there: it does not squeeze harder on what is between them. Returns the picture after.",
		parameters: { type: "object", properties: { pct: { type: "number" } }, required: ["pct"] },
	},
	{
		name: "lower",
		description: "Lowers the jaws straight down until they, or what they hold, come to rest on whatever is underneath, felt through the arm, and eases off (with press, it stays pressing: for gathering a slice). Nothing about the surface needs to be known. Returns what it met and the picture. It does not look: the plumb lines in the picture show what each jaw will come down on.",
		parameters: { type: "object", properties: { press: { type: "boolean" } } },
	},
	{
		name: "pinch",
		description:
			"Closes the jaws by force on what is between them and holds. squeeze: gentle for what bruises (soft bread, fruit), firm for what is springy or heavy (a bagel, a roll). Says what it felt: firm (something that pushes back is pinched), nothing or weak (it opens back), or shut (the jaws met each other: it opens back). For a thin soft thing lying flat (a slice of meat or cheese, a leaf) pass thin: the jaws gather it as they close and stay shut on it, and since a slice cannot be felt between them, the picture after the lift is what tells.",
		parameters: { type: "object", properties: { squeeze: { type: "string", enum: ["gentle", "firm", "hard", "max"] }, thin: { type: "boolean" } }, required: ["squeeze"] },
	},
	{
		name: "lift",
		description: "After a pinch: rises 1.5 cm slowly and feels whether the thing is still held (if not, it has dropped back from that small height and the jaws reopen), then goes on up to to_height_cm. Says held, or not held and when it let go. Returns the picture.",
		parameters: { type: "object", properties: { to_height_cm: { type: "number", description: "Height of the jaw tips above the desk to lift to (default 10)." } } },
	},
	{
		name: "release",
		description: "Lets go of what is held: opens the jaws to where they were before the pinch, and rises 4 cm. Call it once the thing rests where it should (after lower). Returns the picture.",
		parameters: { type: "object", properties: {} },
	},
	{
		name: "check",
		description: "Asks a fast vision model a yes/no question about the wrist picture now (about 1 s). Returns the probability of yes. It sees only the picture: ask about what is visible.",
		parameters: { type: "object", properties: { question: { type: "string" } }, required: ["question"] },
	},
	{
		name: "choose",
		description: "The fast vision model picks which of 2-5 statements best describes the wrist picture now, with its probability. Give alternatives that cover what could be true, including the one you fear.",
		parameters: { type: "object", properties: { question: { type: "string" }, options: { type: "array", items: { type: "string" }, minItems: 2, maxItems: 5 } }, required: ["question", "options"] },
	},
	{ name: "look", description: "The current wrist picture and the arm's state.", parameters: { type: "object", properties: {} } },
	{ name: "watch", description: "The picture from the fixed camera beside the desk, when there is one: the whole desk and the arm, from the side. Quick, and the arm does not move: use it to check where things ended up, or whether something is held.", parameters: { type: "object", properties: {} } },
	{
		name: "done",
		description: "Ends the task.",
		parameters: { type: "object", properties: { success: { type: "boolean" }, summary: { type: "string" } }, required: ["success", "summary"] },
	},
];

/** The tools that move the arm or the jaws: one a turn, each with its reason. */
const ACTIONS = new Set(["survey", "grab", "push", "set_down", "go_to", "move", "jaws", "lower", "pinch", "lift", "release"]);
/** Those that may run before there is a plan: looking is how the plan gets made. */
const BEFORE_PLAN = new Set(["survey"]);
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

/** A picture the planner has been shown: enough to place a point of it on the desk later. */
interface Seen {
	joints: ArmState["joints"];
	width: number;
	height: number;
	/** How high the jaw tips were, and how steeply they pointed down, when it was taken. */
	tips_cm: number;
	pitch_deg: number;
}
interface Spot {
	picture: string;
	x: number;
	y: number;
	top_cm: number;
}

export async function runAgent(o: AgentOptions): Promise<AgentReport> {
	const model = o.chat.resolve(o.model);
	const log: string[] = [];
	const r = makeRobot("agent", o.deps, o.signal, log);
	const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
	const started = performance.now();

	const state = async () => {
		const a = await r.arm();
		return `Arm: pan ${a.pan_deg}°, reach ${a.reach_cm} cm, jaw tips ${a.height_cm} cm up, pitch ${a.pitch_deg}°, roll ${a.roll_deg}°, jaws ${a.gripper_pct}% (${a.grip}).`;
	};
	const pictures = new Map<string, Seen>();
	const marks = new Map<string, Spot>();
	let newest = "";
	/** The pictures a tool showed the planner, kept under runs/frames so a run can be read back with what it saw. */
	let shown: string[] = [];
	/** `ring_cm`: the landing rings are drawn where the jaws pass this height (the top of what they are coming down on). */
	const snap = async (ring_cm = 0): Promise<{ name: string; frame: Frame }> => {
		await sleep(SETTLE_MS);
		const [arm, look] = [await o.deps.arm.state(), await o.deps.arm.frames(["wrist"], FRAME_SIDE, { ring_cm }, true)];
		const frame = look.frames.wrist;
		if (!frame) throw new Error(`no wrist frame (${look.missing.wrist ?? "missing"})`);
		newest = `P${pictures.size + 1}`;
		pictures.set(newest, { joints: arm.joints, width: frame.width, height: frame.height, tips_cm: arm.height_m * 100, pitch_deg: arm.pitch_deg });
		shown.push(o.recorder.saveFrame(frame).sha256);
		return { name: newest, frame };
	};

	let plan: { what: string; state: "to do" | "doing" | "done" | "failed"; note?: string }[] = [];
	const timeLeft = () => {
		const s = Math.max(0, Math.round(BUDGET_S - (performance.now() - started) / 1000));
		return `Time left: ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}.`;
	};
	const planText = () => (plan.length ? `Plan:\n${plan.map((s, i) => `${i + 1}. [${s.state}] ${s.what}${s.note ? ` (${s.note})` : ""}`).join("\n")}` : "No plan yet: call plan before moving anything.");
	const seen = async (lead: string, ring_cm = 0) => {
		const p = await snap(ring_cm);
		return [text(`${lead}\n${await state()} ${timeLeft()}\n${planText()}\nPicture ${p.name} (${p.frame.width} x ${p.frame.height} px):`), image(p.frame)];
	};
	/** The three pictures from above the base. */
	const survey = async (): Promise<{ content: (TextContent | ImageContent)[]; frames: Frame[] }> => {
		const content: (TextContent | ImageContent)[] = [];
		const frames: Frame[] = [];
		for (const [i, pan_deg] of SURVEY.pans.entries()) {
			let moved = false;
			for (const at of SURVEY_AT) {
				const ok = await r.moveTo({ pan_deg, ...at, roll_deg: SURVEY.roll_deg }, { speed_dps: 45 }).then(() => true, (e: Error) => {
					if (!/unreachable|no joints/.test(e.message)) throw e;
					return false;
				});
				if ((moved = ok)) break;
			}
			if (!moved) throw new Error(`no survey pose is reachable at pan ${pan_deg}°`);
			const p = await snap();
			frames.push(p.frame);
			content.push(text(`Picture ${p.name} (${p.frame.width} x ${p.frame.height} px), from above the base ${SURVEY_VIEWS[i]} (pan ${pan_deg}°):`), image(p.frame));
		}
		return { content, frames };
	};
	const setJaws = async (pct: number) => {
		const to = clamp(pct, 0, 100);
		const g = await r.grip("open", to);
		const stalled = g.arm.gripper_pct - to > STALL_PCT;
		return stalled ? `stopped early at ${g.arm.gripper_pct}%: the moving jaw met something` : `at ${g.arm.gripper_pct}%`;
	};

	/** The last pinch: what lift and release work from. And the kind of grip a grab took, for set_down. */
	let grip: Pinch | null = null;
	let held: GripKind | null = null;
	/** The kind of grip the last grab was going for, taken or not: what a pinch and lift made by hand after it hold. */
	let goingFor: GripKind | null = null;

	/** The spot a tool call points at: a mark, or a point of a picture. Or why it is not one. */
	const spotOf = (a: Record<string, unknown>): { spot: Spot; pic: Seen; label: string } | string => {
		const markName = a.mark === undefined ? undefined : String(a.mark);
		const marked = markName ? marks.get(markName) : undefined;
		if (markName && !marked) return `No mark "${markName}". Marks: ${[...marks.keys()].join(", ") || "none"}.`;
		const spot = marked ? { ...marked, top_cm: num(a.top_cm) ?? marked.top_cm } : { picture: String(a.picture ?? newest), x: num(a.x), y: num(a.y), top_cm: num(a.top_cm) ?? 0 };
		const pic = pictures.get(spot.picture);
		if (!pic || spot.x === undefined || spot.y === undefined) return `Point at a mark, or give x and y in a picture you have been shown (not ${spot.picture}).`;
		return { spot: spot as Spot, pic, label: markName ? `"${markName}"` : `${spot.picture} (${spot.x}, ${spot.y})` };
	};
	const STEEPEST = /pitches (-?\d+) to (-?\d+)° are reachable/;
	/** A move to a place, pointing as steeply down as the arm can hold there: straight down if it can, else the steepest tilt armd names. */
	const steep = async (to: { pan_deg: number; reach_cm: number; height_cm: number }) => {
		try {
			return await r.moveTo({ ...to, pitch_deg: 90 });
		} catch (e) {
			const steepest = STEEPEST.exec((e as Error).message)?.[2];
			if (steepest === undefined) throw e;
			return r.moveTo({ ...to, pitch_deg: Number(steepest) });
		}
	};
	/**
	 * Puts the fixed jaw's tip (or the middle between the jaws) over a spot, `height_cm` up. The aim is worked out again
	 * after the move, and the move repeated while it still asks for more than 2 mm: the first may have changed the
	 * tilt, which shifts where the jaws sit under the wrist.
	 */
	const over = async (spot: Spot, pic: Seen, under: "fixed jaw" | "middle", height_cm: number) => {
		let m: Awaited<ReturnType<typeof r.moveTo>> | undefined;
		let where = "";
		for (let i = 0; i < 3; i++) {
			const at = await o.deps.arm.aim({ u: spot.x / pic.width, v: spot.y / pic.height, aspect: pic.width / pic.height, top_m: spot.top_cm / 100, joints: pic.joints, under });
			if (!at.hit) throw new Error(`that point of ${spot.picture} is not on the desk: ${at.why}`);
			where = `pan ${Math.round(at.spot.pan_deg)}°, reach ${Math.round(at.spot.reach_m * 100)} cm`;
			const now = await r.arm();
			const off = Math.hypot(at.reach_m * 100 - now.reach_cm, (((at.pan_deg - now.pan_deg) * Math.PI) / 180) * now.reach_cm);
			if (m && off < 0.2) break;
			m = await steep({ pan_deg: at.pan_deg, reach_cm: at.reach_m * 100, height_cm });
		}
		return { m: m!, where };
	};
	/** How far across the desk the jaws are from being over a spot. */
	const offFrom = async (spot: Spot, pic: Seen, under: "fixed jaw" | "middle") => {
		const at = await o.deps.arm.aim({ u: spot.x / pic.width, v: spot.y / pic.height, aspect: pic.width / pic.height, top_m: spot.top_cm / 100, joints: pic.joints, under });
		if (!at.hit) throw new Error(`that point of ${spot.picture} is not on the desk: ${at.why}`);
		const now = await r.arm();
		return Math.hypot(at.reach_m * 100 - now.reach_cm, (((at.pan_deg - now.pan_deg) * Math.PI) / 180) * now.reach_cm);
	};
	/** Whether a picture was taken from close enough above a spot, looking down, to aim at it within a centimetre. */
	// Spoons close to the base point no steeper than 55-65°: still close enough to aim within a centimetre.
	const fromClose = (pic: Seen, spot: Spot, within_cm: number) => pic.pitch_deg >= 50 && pic.tips_cm - spot.top_cm <= within_cm;

	/** Runs one tool call; returns its result content and a one-line account. */
	const call = async (c: ToolCall): Promise<{ content: (TextContent | ImageContent)[]; line: string; end?: { success: boolean; summary: string } }> => {
		const a = c.arguments as Record<string, unknown>;
		switch (c.name) {
			case "look":
				return { content: await seen("The picture now."), line: "look" };
			case "watch": {
				const f = await sideFrame();
				if (!f) return { content: [text("There is no fixed camera beside the desk right now.")], line: "watch: no side camera" };
				shown.push(o.recorder.saveFrame(f).sha256);
				return { content: [text("The fixed camera beside the desk, now:"), image(f)], line: "watch" };
			}
			case "survey": {
				const s = await survey();
				return { content: [text(`Surveyed. ${await state()}\n${planText()}`), ...s.content], line: "survey" };
			}
			case "mark": {
				const name = String(a.name ?? "").trim();
				const spot = { picture: String(a.picture ?? newest), x: num(a.x), y: num(a.y), top_cm: num(a.top_cm) ?? 0 };
				const pic = pictures.get(spot.picture);
				if (!name || !pic || spot.x === undefined || spot.y === undefined) return { content: [text(`mark needs a name, x, y and a picture you have been shown (not ${spot.picture}).`)], line: "mark: bad arguments" };
				const at = await o.deps.arm.aim({ u: spot.x / pic.width, v: spot.y / pic.height, aspect: pic.width / pic.height, top_m: spot.top_cm / 100, joints: pic.joints });
				if (!at.hit) return { content: [text(`That point of ${spot.picture} is not on the desk: ${at.why}.`)], line: `mark ${name}: not on the desk` };
				marks.set(name, spot as Spot);
				const where = `pan ${Math.round(at.spot.pan_deg)}°, reach ${Math.round(at.spot.reach_m * 100)} cm`;
				return { content: [text(`Marked "${name}" at ${spot.picture} (${spot.x}, ${spot.y}): about ${where}.`)], line: `mark "${name}": ${where}` };
			}
			case "plan": {
				const steps = (Array.isArray(a.steps) ? a.steps : []).map(String).filter(Boolean).slice(0, 12);
				if (!steps.length) return { content: [text("plan needs steps.")], line: "plan: bad arguments" };
				plan = steps.map((what) => ({ what, state: "to do" }));
				return { content: [text(planText())], line: `plan: ${steps.length} steps: ${steps.join(" | ")}` };
			}
			case "step": {
				const s = plan[(num(a.n) ?? 0) - 1];
				const to = String(a.state);
				if (!s || (to !== "doing" && to !== "done" && to !== "failed")) return { content: [text(`step needs n (1-${plan.length}) and a state.`)], line: "step: bad arguments" };
				s.state = to;
				if (a.note) s.note = String(a.note);
				return { content: [text(planText())], line: `step ${a.n}: ${to}${a.note ? ` (${String(a.note)})` : ""}` };
			}
			case "grab": {
				const kind = String(a.grip) as GripKind;
				const g = GRIPS[kind];
				const s = a.commit === true && a.x === undefined && a.mark === undefined ? spotOf({ ...a, picture: newest, x: 0, y: 0, top_cm: num(a.top_cm) ?? 2.5 }) : spotOf(a);
				if (!g || typeof s === "string") return { content: [text(g ? (s as string) : "grab needs grip: ring, slice, block or edges.")], line: "grab: bad arguments" };
				const { spot, pic, label } = s;
				const what = String(a.what ?? "").trim() || "thing";
				goingFor = kind;
				const said: string[] = [];
				const now = await r.arm();
				const commit = kind === "edges" && a.commit === true;
				if (kind === "edges" && !commit) {
				}
				// The opening is set and the wrist turned up clear of things, never down beside them.
				if (!commit && now.height_cm < spot.top_cm + DROP_FROM_CM - 0.5) await riseTo(r, spot.top_cm + DROP_FROM_CM, now.pitch_deg);
				let jaws = commit ? now.gripper_pct : clamp(num(a.jaws_pct) ?? g.jaws_pct, 10, 60);
				let roll_to: number | undefined;
				if (kind === "edges" && !commit) {
					const x2 = num(a.x2), y2 = num(a.y2);
					if (x2 === undefined || y2 === undefined || a.mark !== undefined) return { content: [text("grip edges needs (x, y) and (x2, y2): the middles of the two edges, in one picture.")], line: "grab edges: bad arguments" };
					const at = async (x: number, y: number) => {
						const p = await o.deps.arm.aim({ u: x / pic.width, v: y / pic.height, aspect: pic.width / pic.height, top_m: spot.top_cm / 100, joints: pic.joints });
						if (!p.hit) throw new Error(`that point of ${spot.picture} is not on the desk: ${p.why}`);
						return p.spot;
					};
					const [e1, e2] = [await at(spot.x, spot.y), await at(x2, y2)];
					const polar = (p: { pan_deg: number; reach_m: number }) => [p.reach_m * Math.cos((p.pan_deg * Math.PI) / 180), p.reach_m * Math.sin((p.pan_deg * Math.PI) / 180)] as const;
					const [p1, p2] = [polar(e1), polar(e2)];
					const width_cm = Math.hypot(p1[0] - p2[0], p1[1] - p2[1]) * 100;
					// The metal spoons' opening against the gap between their tips: they meet at 10%, and slices of bread
					// 10-11 cm across were first touched at 36-40% (2026-12-02). (Worked out from where the camera sees the
					// tips instead, it put 9 cm at 29%, which would land the spoons on the piece.)
					const need = width_cm + 2 * EDGE_ROOM_CM;
					jaws = SPOONS_MEET_PCT + need * SPOONS_PCT_PER_CM;
					if (jaws > SPOONS_WIDEST_PCT) return { content: [text(`Too wide: the edges are ${width_cm.toFixed(1)} cm apart; with ${EDGE_ROOM_CM} cm of room each side that needs ${jaws.toFixed(0)}% and the spoons open to ${SPOONS_WIDEST_PCT}%.`)], line: `grab edges: too wide (${width_cm.toFixed(1)} cm)` };
					said.push(`The edges are ${width_cm.toFixed(1)} cm apart.`);
					// The spoons close along the picture's level line; an edge-to-edge line at a slant is met by turning the
					// wrist that much (a positive turn turns the desk clockwise in the picture), from the roll at which the
					// metal spoons' tips are level (-97: at -90 the moving one rode higher, 2026-12-02).
					let slant = (Math.atan2(-(y2 - spot.y), x2 - spot.x) * 180) / Math.PI;
					if (slant > 90) slant -= 180;
					if (slant < -90) slant += 180;
					const picRoll = pic.joints.wrist_roll;
					roll_to = clamp(picRoll + slant + (num(a.turn_deg) ?? 0) + (Math.abs(picRoll - SPOONS_LEVEL_ROLL_DEG) > 25 ? 0 : SPOONS_LEVEL_ROLL_DEG - picRoll), -175, 175);
					said.push(`The edge-to-edge line is ${Math.abs(slant) < 3 ? "level" : `at ${slant.toFixed(0)}°`} in the picture.`);
					// From here the spot is the middle between the edges.
					spot.x = (spot.x + x2) / 2;
					spot.y = (spot.y + y2) / 2;
				}
				if (!commit && Math.abs(now.gripper_pct - jaws) > 1.5) said.push(`Jaws ${await setJaws(jaws)}.`);
				if (roll_to !== undefined) {
					const turn = roll_to - (await r.arm()).roll_deg;
					if (Math.abs(turn) > 1.5) await r.move({ roll_deg: turn });
				}
				else if (kind !== "edges" && num(a.turn_deg)) await r.move({ roll_deg: num(a.turn_deg)! });
				const rings = `The rings are drawn where each jaw passes ${spot.top_cm} cm above the desk (the height you gave): cyan the fixed jaw, magenta the moving jaw.`;
				const far = commit ? "" : !fromClose(pic, spot, CLOSE_ABOVE_CM.grab) ? `from ${Math.round(pic.tips_cm - spot.top_cm)} cm up${pic.pitch_deg < 50 ? " and at a slant" : ""}` : (await offFrom(spot, pic, g.under)) > COMMIT_WITHIN_CM ? "at the edge of the picture, well away from the jaws" : "";
				if (far) {
					const went = await over(spot, pic, g.under, spot.top_cm + LOOK_ABOVE_CM);
					return {
						content: await seen(`Hovering over ${label} (about ${went.where}); nothing taken yet. It was pointed at ${far}, which is good to a few centimetres only. ${said.join(" ")}\nPoint at the spot again in this picture and call grab again. ${rings}`, spot.top_cm),
						line: `grab ${kind} ${label}: hovering, to be pointed at again`,
					};
				}
				if (kind === "edges") {
					// Top down, the way the working bread runs did it: from just above the piece, the fast vision model
					// clears the spoons off it before every step down; then down by feel, squeeze, lift (hands.edgesPick).
					// Run 1259's approach pose: 9 cm up, tilted 47 degrees, the wrist at -97, spoons wide.
					await r.grip("open", 48);
					const at1259 = await o.deps.arm.aim({ u: spot.x / pic.width, v: spot.y / pic.height, aspect: pic.width / pic.height, top_m: spot.top_cm / 100, joints: pic.joints, under: "middle" });
					if (at1259.hit) await r.moveTo({ pan_deg: at1259.pan_deg, reach_cm: at1259.reach_m * 100 + SPOONS_LAND_SHORT_CM, height_cm: 9, pitch_deg: 47, roll_deg: -106 }).catch(() => over(spot, pic, g.under, 9));
					const e = await edgesPick(r, { what, top_cm: spot.top_cm, carry_cm: CARRY_CM, ...(typeof a.ready === "string" && a.ready.trim() ? { ready: a.ready.trim() } : {}) });
					grip = e.grip ?? null;
					if (e.ok) held = kind;
					const outcome = e.ok ? "Held." : e.stage === "clearing" ? "Not taken: could not get both spoons clear of it." : e.stage === "down" ? "Not taken: a spoon came down on it, or on a rim." : e.stage === "pinch" ? "Not taken: the squeeze met nothing firm." : "Not taken: it slipped out on the lift.";
					return { content: await seen(`${outcome} ${said.join(" ")} ${e.said}`), line: `grab edges ${label}: ${outcome} ${e.said}` };
				}
				if (!commit) await over(spot, pic, g.under, spot.top_cm + DROP_FROM_CM);
				// Before coming down: is each jaw over what it should be? Asked of the fast vision model, about the rings.
				const failed: string[] = [];
				for (const gate of GATES[kind](what)) {
					const p = await r.check(gate.ask, { ring_cm: spot.top_cm });
					if (p >= (gate.sure ?? 0.5) !== gate.want) failed.push(`${gate.fail} (p ${p})`);
				}
				if (failed.length) {
					return {
						content: await seen(`Not taken, and not come down: ${failed.join("; ")}, by the fast vision model's reading of this picture. ${said.join(" ")}\nIf it is right, point again; if you can see it is wrong, say so and use lower and pinch yourself. ${rings}`, spot.top_cm),
						line: `grab ${kind} ${label}: held back above it: ${failed.join("; ")}`,
					};
				}
				let low = await lowerToSurface(r, { press: g.press });
				said.push(`Lowered: ${low.said}.`);
				// The picture at the bottom, before the squeeze: whether each tip is down beside the piece or riding on it
				// (spoons are not always level), for the planner to correct the next try by turning the wrist.
				const bottom = await snap(spot.top_cm);
				const atBottom = () => [text(`Picture ${bottom.name}, at the bottom just before the squeeze: is each tip down beside the ${what}, or is one riding on it?`), image(bottom.frame)];
				// A ring's fixed jaw goes down its hole to the plate. Resting near the ring's top, it is on the bread.
				if (kind === "ring" && spot.top_cm >= 1.5 && low.height_cm > spot.top_cm - 1) {
					await riseTo(r, spot.top_cm + LOOK_ABOVE_CM, (await r.arm()).pitch_deg);
					return { content: await seen(`Not taken: the fixed jaw came to rest ${low.height_cm} cm up, on the ${what} and not down its hole. ${said.join(" ")} Rose to look. ${rings}`, spot.top_cm), line: `grab ${kind} ${label}: the fixed jaw landed on it, not in the hole` };
				}
				let outcome = "";
				for (const [i, squeeze] of g.squeezes.entries()) {
					if (i > 0) {
						low = await lowerToSurface(r, { press: g.press });
						said.push(`Lowered again: ${low.said}.`);
					}
					grip = await pinch(r, { squeeze, thin: g.thin });
					said.push(`Pinch (${squeeze}): ${grip.said}.`);
					if (grip.met !== "firm" && !(grip.met === "shut" && g.thin)) {
						grip = null;
						await riseTo(r, spot.top_cm + LOOK_ABOVE_CM, (await r.arm()).pitch_deg);
						return { content: [...atBottom(), ...(await seen(`Not taken: the pinch did not hold. ${said.join(" ")} Rose to look. ${rings}`, spot.top_cm))], line: `grab ${kind} ${label}: not taken. ${said.join(" ")}` };
					}
					const up = await lift(r, grip, CARRY_CM);
					said.push(`Lift: ${up.said}.`);
					if (up.held === false) {
						grip = null;
						outcome = "Not taken: it slipped out.";
						// Let go as the lift began, it lies where it was: squeeze harder, once.
						if (up.lost === "at once" && i + 1 < g.squeezes.length) continue;
						break;
					}
					held = kind;
					if (up.held) outcome = "Held.";
					else {
						// A slice between shut jaws cannot be felt: the fast vision model looks.
						const p = await r.check(`Two black knitted jaws reach in from the bottom of the picture. Is a ${what} hanging from the tips of the jaws?`);
						outcome = `The jaws are shut and up. The fast vision model puts the chance that the ${what} hangs from them at ${p}${p >= 0.6 ? ": taken as held" : p <= 0.3 ? ": probably still lying where it was" : ": unsure"}. Check the picture.`;
					}
					break;
				}
				return { content: [...atBottom(), ...(await seen(`${outcome} ${said.join(" ")}`))], line: `grab ${kind} ${label}: ${outcome} ${said.join(" ")}` };
			}
			case "push": {
				const picName = String(a.picture ?? newest);
				const pic = pictures.get(picName);
				const [x, y, x2, y2] = [num(a.x), num(a.y), num(a.x2), num(a.y2)];
				if (!pic || x === undefined || y === undefined || x2 === undefined || y2 === undefined) return { content: [text("push needs x, y, x2, y2 in a picture you have been shown.")], line: "push: bad arguments" };
				const aimAt = async (px: number, py: number) => {
					const p = await o.deps.arm.aim({ u: px / pic.width, v: py / pic.height, aspect: pic.width / pic.height, top_m: 0, joints: pic.joints });
					if (!p.hit) throw new Error(`that point of ${picName} is not on the desk: ${p.why}`);
					return p;
				};
				const [from, to] = [await aimAt(x, y), await aimAt(x2, y2)];
				await riseTo(r, 4, (await r.arm()).pitch_deg);
				await r.grip("close");
				await steep({ pan_deg: from.pan_deg, reach_cm: from.reach_m * 100, height_cm: 4 });
				const low = await lowerToSurface(r);
				const at = await r.arm();
				const m = await r.moveTo({ pan_deg: at.pan_deg + (to.pan_deg - from.pan_deg), reach_cm: at.reach_cm + (to.reach_m - from.reach_m) * 100, height_cm: Math.max(at.height_cm, 0.8), pitch_deg: at.pitch_deg }, { speed_dps: 10 }).catch((e: Error) => ({ result: `refused: ${e.message.slice(0, 80)}`, arm: at }));
				await r.move({ height_cm: 4 }, { speed_dps: FAST_DPS_UP }).catch(() => undefined);
				return { content: await seen(`Pushed from ${picName} (${x}, ${y}) toward (${x2}, ${y2}): lowered ${low.said}; slid: ${m.result}. The spoons are shut and up: open them before the next grab (grab sets its own opening).`), line: `push: ${low.said}; slid ${m.result}` };
			}
			case "set_down": {
				const s = spotOf(a);
				if (typeof s === "string") return { content: [text(s)], line: "set_down: bad arguments" };
				const { spot, pic, label } = s;
				const under = held ? GRIPS[held].under : "middle";
				const now = await r.arm();
				const carry = Math.max(now.height_cm, spot.top_cm + 8);
				if (!fromClose(pic, spot, CLOSE_ABOVE_CM.set_down)) {
					const went = await over(spot, pic, under, Math.max(carry, CARRY_CM));
					return {
						content: await seen(`Carried to above ${label} (about ${went.where}); not set down yet. It was pointed at from far, which is good to a few centimetres only.\nPoint at the spot again in this picture and call set_down again. The cyan line shows where the fixed jaw comes down${under === "fixed jaw" ? " (and with it the hole of the ring it holds)" : ""}, the magenta line where the moving jaw does.`),
						line: `set_down ${label}: above it, to be pointed at again`,
					};
				}
				await over(spot, pic, under, carry);
				const low = await lowerToSurface(r);
				const said = await release(r, grip?.from_pct ?? Math.max(now.gripper_pct, 40));
				grip = null;
				held = null;
				return { content: await seen(`Set down at ${label}. Lowered: ${low.said}. Released: ${said}.`), line: `set_down ${label}: lowered: ${low.said}; released: ${said}` };
			}
			case "go_to": {
				const s = spotOf(a);
				if (typeof s === "string") return { content: [text(s)], line: "go_to: bad arguments" };
				const { spot, pic, label } = s;
				const jaws = num(a.jaws_pct);
				const opened = jaws === undefined ? "" : ` Jaws ${await setJaws(jaws)}.`;
				const went = await over(spot, pic, a.under === "middle" ? "middle" : "fixed jaw", clamp(num(a.height_cm) ?? 10, 1, 25));
				const m = went.m;
				return { content: await seen(`Went to above ${label} (about ${went.where}): ${m.result}.${opened}`), line: `go_to ${JSON.stringify({ ...a, because: undefined })}: ${m.result}, pan ${m.arm.pan_deg}° reach ${m.arm.reach_cm} cm height ${m.arm.height_cm} cm pitch ${m.arm.pitch_deg}°` };
			}
			case "move": {
				const d = { right: clampCm(num(a.right_cm)), out: clampCm(num(a.out_cm)), up: clampCm(num(a.up_cm)), tilt: num(a.tilt_deg), roll: num(a.turn_deg) };
				const now = await r.arm();
				const pan_deg = d.right ? (d.right / Math.max(now.reach_cm, 5)) * (180 / Math.PI) : undefined;
				let eased = "";
				const m = await r.move({ ...(pan_deg ? { pan_deg } : {}), ...(d.out ? { reach_cm: d.out } : {}), ...(d.up ? { height_cm: d.up } : {}), ...(d.tilt ? { pitch_deg: d.tilt } : {}), ...(d.roll ? { roll_deg: d.roll } : {}) }).catch((e: Error) => {
					// Further out or higher than the arm can hold this tilt: go there at the steepest it can.
					const steepest = STEEPEST.exec(e.message)?.[2];
					if (steepest === undefined || d.tilt) throw e;
					eased = ` The tilt eased to ${steepest}°: the arm cannot point more steeply down there.`;
					return r.moveTo({ pan_deg: now.pan_deg + (pan_deg ?? 0), reach_cm: now.reach_cm + (d.out ?? 0), height_cm: now.height_cm + (d.up ?? 0), pitch_deg: Number(steepest), roll_deg: now.roll_deg + (d.roll ?? 0) });
				});
				return { content: await seen(`Moved: ${m.result}.${eased}`), line: `move ${JSON.stringify({ ...a, because: undefined })}: ${m.result}${eased}` };
			}
			case "skill": {
				const k = AGENT_SKILLS.find((x) => x.name === a.name);
				return k ? { content: [text(k.body)], line: `skill ${k.name}: loaded` } : { content: [text(`No skill ${String(a.name)}.`)], line: `skill ${String(a.name)}: unknown` };
			}
			case "jaws": {
				const pct = clamp(num(a.pct) ?? 0, 0, 100);
				const said = await setJaws(pct);
				return { content: await seen(`Jaws sent to ${pct}%: ${said}.`), line: `jaws ${pct}%: ${said}` };
			}
			case "lower": {
				const t1 = performance.now();
				const low = await lowerToSurface(r, { press: a.press === true });
				return { content: await seen(`Lowered: ${low.said}.`), line: `lower: ${low.said} (${((performance.now() - t1) / 1000).toFixed(1)} s)` };
			}
			case "pinch": {
				grip = await pinch(r, { squeeze: a.squeeze === "firm" ? "firm" : "gentle", thin: a.thin === true });
				return { content: await seen(`Pinch: ${grip.said}.`), line: `pinch: ${grip.met}: ${grip.said}` };
			}
			case "lift": {
				if (!grip || (grip.met !== "firm" && !(grip.met === "shut" && grip.sent_pct !== undefined))) return { content: [text("Nothing is pinched: lift follows a pinch that came back firm (or shut, on something thin).")], line: "lift: nothing pinched" };
				const up = await lift(r, grip, clamp(num(a.to_height_cm) ?? 10, 2, 25));
				if (up.held === false) grip = null;
				else held = held ?? goingFor ?? (grip?.met === "shut" ? "slice" : "block");
				return { content: await seen(`Lift: ${up.said}.`), line: `lift: ${up.held === null ? "cannot feel" : up.held ? "held" : "not held"}: ${up.said}` };
			}
			case "release": {
				const said = await release(r, grip?.from_pct ?? Math.max((await r.arm()).gripper_pct, 40));
				grip = null;
				held = null;
				return { content: await seen(`Released: ${said}.`), line: `release: ${said}` };
			}
			case "choose": {
				const options = (Array.isArray(a.options) ? a.options : []).map(String).slice(0, 5);
				if (options.length < 2) return { content: [text("choose needs 2-5 options.")], line: "choose: bad arguments" };
				const q = String(a.question ?? "");
				const picked = await r.choose(q, Object.fromEntries(options.map((x, i) => [String(i + 1), x])));
				const said = options[Number(picked.choice) - 1] ?? "none of them";
				return { content: [text(`It picked: "${said}" (p ${picked.p}).`)], line: `choose "${q}": "${said}" (p ${picked.p})` };
			}
			case "check": {
				const q = String(a.question ?? "");
				const p = await r.check(q);
				return { content: [text(`p(yes) = ${p}`)], line: `check "${q}": ${p}` };
			}
			case "done":
				return { content: [text("Ended.")], line: `done (${a.success ? "success" : "failed"}): ${String(a.summary ?? "")}`, end: { success: Boolean(a.success), summary: String(a.summary ?? "") } };
			default:
				return { content: [text(`No tool ${c.name}.`)], line: `unknown tool ${c.name}` };
		}
	};

	const record = (step: number, skill: string, line: string, ms: number, output: string, args: unknown = {}) =>
		o.recorder.step({ task: "agent", step, goal: o.command, what: "", skill, amount: null, unit: null, p: null, ok: !line.includes("failed"), why: line, result: args as never, log: log.splice(0), held: null, ms, frame: shown.at(-1) ?? null, output });
	/** One record a picture, so a tool that showed several is read back with all of them. */
	const recordViews = async (step: number, skill: string) => {
		for (const [i, sha] of shown.slice(0, -1).entries()) await o.recorder.step({ task: "agent", step, goal: o.command, what: "", skill, amount: null, unit: null, p: null, ok: true, why: `view ${i + 1}`, result: {}, log: [], held: null, ms: 0, frame: sha, output: "" });
	};

	const sideFrame = async () => (await o.deps.arm.frames(["side"], FRAME_SIDE).catch(() => null))?.frames.side;
	const sideBefore = await sideFrame();
	const first = await survey();
	const before = first.frames;
	await recordViews(0, "agent:survey");
	await record(0, "agent:start", "the desk as the planner first saw it", Math.round(performance.now() - started), await state());
	const messages: Message[] = [{ role: "user", content: [text(`Command: ${o.command}\n\nThe desk, surveyed just now. ${await state()} ${timeLeft()}`), ...first.content, ...(sideBefore ? [text("And the fixed camera beside the desk (use watch to see it again):"), image(sideBefore)] : [])], timestamp: Date.now() }];

	/** Looks at the desk again and has it judged against the command; the run's score. */
	const finish = async (turns: number, claim: { success: boolean; summary: string }): Promise<AgentReport> => {
		let verdict: Verdict | undefined;
		try {
			shown = [];
			const t0 = performance.now();
			const after = (await survey()).frames;
			const sideAfter = await sideFrame();
			if (sideAfter) shown.push(o.recorder.saveFrame(sideAfter).sha256);
			await recordViews(turns + 1, "agent:survey");
			verdict = await judge({ command: o.command, before, after, side: { ...(sideBefore ? { before: sideBefore } : {}), ...(sideAfter ? { after: sideAfter } : {}) }, chat: o.chat, model: o.model, signal: o.signal });
			await record(turns + 1, "agent:judge", `judged ${verdict.verdict}`, Math.round(performance.now() - t0), verdictText(verdict));
		} catch (e) {
			o.say?.(`  not judged: ${(e as Error).message}`);
		}
		const seconds = Math.round((performance.now() - started) / 1000);
		if (o.bench) {
			mkdirSync(dirname(o.bench), { recursive: true });
			appendFileSync(o.bench, `${JSON.stringify({ t: new Date().toISOString(), task: o.command, verdict: verdict?.verdict ?? null, met: verdict?.checks.filter((c) => c.met === "yes").length ?? null, checks: verdict?.checks.length ?? null, damage: verdict?.damage ?? null, planner_says: claim.success, turns, s: seconds })}\n`);
		}
		const summary = `${claim.summary}${verdict ? `\n${verdictText(verdict)}` : ""}\n${turns} turns, ${seconds} s.`;
		return { done: true, success: verdict ? verdict.verdict === "done" : claim.success, summary, turns, ...(verdict ? { verdict } : {}) };
	};

	const maxTurns = o.maxTurns ?? 90;
	for (let turn = 1; turn <= maxTurns; turn++) {
		if (o.signal.aborted) return { done: false, success: false, summary: "stopped from outside", turns: turn - 1 };
		if ((performance.now() - started) / 1000 >= BUDGET_S) return finish(turn - 1, { success: false, summary: `Out of time (${BUDGET_S} s). ${planText()}` });
		pruneImages(messages);
		const t0 = performance.now();
		const reply: AssistantMessage = await o.chat.models.completeSimple(model, { systemPrompt: SYSTEM, messages, tools: TOOLS }, { reasoning: REASONING, signal: o.signal });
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
			shown = [];
			const because = String((c.arguments as Record<string, unknown> | undefined)?.because ?? "").trim();
			try {
				// One action a turn, and each with its reason: a second action sent with the first was decided before
				// its picture existed (a move down and a pinch in one reply closed the jaws unseen).
				if (ACTIONS.has(c.name) && acted) res = { content: [text("Not run: one action a turn. Look at the picture the first action returned, then decide this one.")], line: `${c.name}: not run (one action a turn)` };
				else if (ACTIONS.has(c.name) && !because) res = { content: [text("Not run: give `because`: what you see in the picture that matters, and why this action follows.")], line: `${c.name}: not run (no reason given)` };
				else if (ACTIONS.has(c.name) && !plan.length && !BEFORE_PLAN.has(c.name)) res = { content: [text("Not run: there is no plan yet. Work out the whole task from the survey pictures and call plan first.")], line: `${c.name}: not run (no plan yet)` };
				else {
					if (ACTIONS.has(c.name)) acted = true;
					res = await call(c);
				}
			} catch (e) {
				res = { content: [text(`Failed: ${(e as Error).message}`)], line: `${c.name} failed: ${(e as Error).message}` };
			}
			const ms = Math.round(performance.now() - t1);
			o.say?.(`  turn ${turn} [model ${thinkMs} ms, tool ${ms} ms] ${res.line}${thought ? `  — ${thought.slice(0, 160)}` : ""}`);
			await recordViews(turn, `agent:${c.name}`);
			await record(turn, `agent:${c.name}`, `${res.line}${thought || because ? ` | ${thought || because}` : ""}`, thinkMs + ms, res.content.flatMap((x) => (x.type === "text" ? [x.text] : [])).join("\n"), c.arguments ?? {});
			messages.push({ role: "toolResult", toolCallId: c.id, toolName: c.name, content: res.content, isError: false, timestamp: Date.now() } as Message);
			if (res.end) return finish(turn, res.end);
		}
	}
	return finish(maxTurns, { success: false, summary: `no done after ${maxTurns} turns` });
}

/** Keeps only the newest KEEP_IMAGES pictures; older ones become a note, so the conversation stays small. */
function pruneImages(messages: Message[]): void {
	let kept = 0;
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i]!;
		if (m.role !== "toolResult" && m.role !== "user") continue;
		if (!Array.isArray(m.content)) continue;
		const content = m.content as (TextContent | ImageContent)[];
		for (let j = content.length - 1; j >= 0; j--) {
			if (content[j]!.type !== "image") continue;
			if (kept < KEEP_IMAGES) kept++;
			else content[j] = text("[this picture is no longer shown; a mark made from it still works]");
		}
	}
}
