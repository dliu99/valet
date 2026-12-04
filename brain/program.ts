import { ArmError, type ArmClient, type ArmState, type Frame, type Motion } from "./arm.ts";
import { topChoice, yesProbability, type DecisionRequest } from "./decision.ts";
import type { RecordedModel, Recorder } from "./record.ts";

export interface ProgramDeps {
	arm: ArmClient;
	model: RecordedModel;
	recorder: Recorder;
	view: string;
}

/** The wrist camera's picture lags the arm: a frame taken sooner than this after a move can still show the old view. */
export const SETTLE_MS = 700;

/** How the decider is told to read the wrist picture, with every question. */
export const WRIST_CONVENTION =
	"The picture is from a camera on the robot's wrist, looking along its two jaws (black, knitted), which reach in from the bottom of the picture: the fixed jaw on the left, the moving jaw on the right.";

interface Pose {
	pan_deg?: number;
	reach_cm?: number;
	height_cm?: number;
	pitch_deg?: number;
	roll_deg?: number;
}

export function armSummary(arm: ArmState) {
	const r = (v: number) => Math.round(v * 10) / 10;
	return {
		pan_deg: r(arm.pan_deg),
		reach_cm: r(arm.reach_m * 100),
		height_cm: r(arm.height_m * 100),
		pitch_deg: r(arm.pitch_deg),
		roll_deg: r(arm.roll_deg),
		gripper_pct: r(arm.gripper_pct),
		grip: arm.grip,
	};
}

export type Robot = ReturnType<typeof makeRobot>;

/** The arm as the agent's tools drive it: distances in cm, angles in degrees. */
export function makeRobot(id: string, deps: ProgramDeps, stop: AbortSignal, log: string[]) {
	let calls = 0;
	let movedAt = 0;
	const settled = async () => {
		const wait = movedAt + SETTLE_MS - performance.now();
		if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));
	};
	const live = () => {
		if (stop.aborted) throw stop.reason;
		calls++;
	};
	/** `plumb`: with the jaws' plumb lines drawn on it, ringed where each tip passes that height (see ArmClient.frames). */
	const wrist = async (plumb?: { ring_cm: number }): Promise<Frame> => {
		await settled();
		const look = await deps.arm.frames(["wrist"], deps.model.caps.maxSide, plumb);
		if (!look.frames.wrist) throw new Error(`no wrist frame (${look.missing.wrist ?? "missing"})`);
		return look.frames.wrist;
	};
	/** The decider's answers about the live wrist frame. */
	const ask = async (questions: DecisionRequest["questions"], plumb?: { ring_cm: number }) => {
		const [arm, frame] = await Promise.all([deps.arm.state(), wrist(plumb)]);
		const request: DecisionRequest = { state: { camera: `${deps.view}. ${WRIST_CONVENTION}`, arm: armSummary(arm) }, images: { wrist: frame }, questions };
		return { frame, answers: await deps.model.decide(request, { role: "ask", task: id, tick: calls, arm }) };
	};
	const motion = async (m: Motion) => {
		const t0 = performance.now();
		let r: Awaited<ReturnType<ArmClient["act"]>>;
		try {
			r = await deps.arm.act(m).finally(() => void (movedAt = performance.now()));
		} catch (e) {
			const error = e instanceof ArmError ? `${e.kind}: ${e.message}` : (e as Error).message;
			await deps.recorder.motion({ task: id, tick: calls, motion: m, result: null, error, ms: Math.round(performance.now() - t0) });
			if (e instanceof ArmError && e.refusal) throw new Error(`refused: ${error}`);
			throw e;
		}
		// Recorded once, refused or not (a refusal used to be recorded twice, and read as two attempts).
		await deps.recorder.motion({ task: id, tick: calls, motion: m, result: r as never, error: null, ms: Math.round(performance.now() - t0) });
		if (!r.ok && !r.stopped) throw new Error(`refused: ${r.refused}`);
		return { result: r.ok ? "moved" : `stopped: ${r.stopped}`, arm: armSummary(r.after), info: r.info, ms: r.ms };
	};
	const metres = (p: Pose) => ({
		...(p.pan_deg !== undefined ? { pan_deg: p.pan_deg } : {}),
		...(p.reach_cm !== undefined ? { reach_m: p.reach_cm / 100 } : {}),
		...(p.height_cm !== undefined ? { height_m: p.height_cm / 100 } : {}),
		...(p.pitch_deg !== undefined ? { pitch_deg: p.pitch_deg } : {}),
		...(p.roll_deg !== undefined ? { roll_deg: p.roll_deg } : {}),
	});

	return {
		log: (...args: unknown[]) => void log.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")),
		sleep: async (ms: number) => {
			live();
			await new Promise((resolve) => setTimeout(resolve, Math.min(ms, 10_000)));
			live();
		},
		arm: async () => (live(), armSummary(await deps.arm.state())),
		/** How hard the shoulder and elbow are working, in amps: it rises when the tips press on something. */
		load: async () => {
			live();
			const a = (await deps.arm.state()).amps;
			return Math.abs(a.shoulder_lift ?? 0) + Math.abs(a.elbow_flex ?? 0);
		},
		// The agent's moves stop where the arm presses on something (it sets things down by touch); the debug UI's do not.
		moveTo: async (p: Pose, o: { speed_dps?: number; contact_deg?: number; watch_grip?: boolean } = {}) => (live(), motion({ kind: "to", ...metres(p), stop_on_contact: true, ...o })),
		/** `touch`: a slow descent meant to end on the surface, which armd lets go down to it instead of stopping short. */
		move: async (p: Pose, o: { speed_dps?: number; contact_deg?: number; watch_grip?: boolean; touch?: boolean } = {}) => (live(), motion({ kind: "delta", ...metres(p), stop_on_contact: true, ...o })),
		/** Every option's probability for one choice question about the live wrist frame, for a caller that weighs them itself. */
		chooseAll: async (question: string, options: Record<string, string>): Promise<Record<string, number>> => {
			live();
			const { answers } = await ask({ which: { type: "choice", instructions: question, criteria: options } });
			return answers.which?.type === "choice" ? answers.which.probabilities : {};
		},
		/** armd's gentle close: until the moving jaw is held back by something, then `squeeze_pct` further. */
		pinch: async (o: { max_close_pct?: number; squeeze_pct?: number; firm_pct?: number; past_touch_pct?: number } = {}) => (live(), motion({ kind: "pinch", ...o })),
		pose: async (name: string) => (live(), motion({ kind: "pose", name })),
		grip: async (to: "open" | "close", pct?: number) => {
			live();
			const r = await motion({ kind: "grip", to, ...(to === "open" && pct !== undefined ? { pct } : {}) });
			return { ...r, grip: r.arm.grip };
		},
		/** The probability of yes. With `plumb`, the picture asked about has the jaws' plumb lines and landing rings drawn on it. */
		check: async (question: string, plumb?: { ring_cm: number }) => {
			live();
			const { answers } = await ask({ check: { type: "bool", instructions: question, criteria: { true: "Yes.", false: "No, or the image does not show it." } } }, plumb);
			return Math.round((yesProbability(answers.check) ?? 0) * 100) / 100;
		},
		/** The decider's pick among `options` (id -> what it means) about the live wrist frame, and how sure it is. */
		choose: async (question: string, options: Record<string, string>) => {
			live();
			const { answers } = await ask({ which: { type: "choice", instructions: question, criteria: options } });
			const top = topChoice(answers.which);
			return { choice: top?.choice ?? "", p: Math.round((top?.p ?? 0) * 100) / 100 };
		},
	};
}
