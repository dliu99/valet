export type Cam = "wrist" | "side";
export const CAMS: readonly Cam[] = ["wrist", "side"];

export type Grip = "open" | "holding" | "jammed" | "empty" | "unknown";

export interface ArmState {
	t: number;
	kind: "so101" | "fake";
	allow_motion: boolean;
	joints: { shoulder_pan: number; shoulder_lift: number; elbow_flex: number; wrist_flex: number; wrist_roll: number; gripper: number };
	tip: { x: number; y: number; z: number };
	pan_deg: number;
	reach_m: number;
	height_m: number;
	pitch_deg: number;
	roll_deg: number;
	gripper_pct: number;
	grip: Grip;
	amps: Record<string, number>;
	peak_amps: number;
	torque: boolean;
}

export interface Frame {
	cam: Cam;
	t_capture: number;
	age_ms: number;
	sha256: string;
	width: number;
	height: number;
	mime: "image/jpeg";
	data_b64: string;
	upright: boolean;
}

export type Motion =
	| { kind: "delta"; pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number; speed_dps?: number; stop_on_contact?: boolean; contact_deg?: number; watch_grip?: boolean }
	| { kind: "to"; pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number; speed_dps?: number; stop_on_contact?: boolean; contact_deg?: number; watch_grip?: boolean }
	/** A gentle close for soft things: until the moving jaw is held back, then squeeze_pct further. */
	| { kind: "pinch"; max_close_pct?: number; squeeze_pct?: number; touch_pct?: number; firm_pct?: number; past_touch_pct?: number }
	| { kind: "pose"; name: string }
	| { kind: "grip"; to: "open" | "close"; pct?: number }
	| { kind: "remember"; name: string };

/** How low the jaw tips may come at a spot, for one tilt (armd's answer to a move it refused at the desk). */
export interface Floor {
	pitch_deg: number;
	height_m: number;
}

export interface MotionResult {
	ok: boolean;
	refused?: string;
	stopped?: string;
	floor?: Floor[];
	/** A pinch: what it met (nothing | soft | hard) and the openings. A move that watched the grip: how far the jaws were held apart at its start and end. */
	info?: { met?: "nothing" | "soft" | "hard" | "firm" | "weak"; from_pct?: number; touched_pct?: number; sent_pct?: number; held_pct?: number; closed_pct?: number; closed_to_pct?: number; backed_off_pct?: number; held_apart_start_pct?: number; held_apart_end_pct?: number; holding_at_start?: boolean };
	before: ArmState;
	after: ArmState;
	ms: number;
}

export type Frames = Partial<Record<Cam, Frame>>;
export type Poses = Record<string, { joints: Partial<ArmState["joints"]> }>;

export class ArmError extends Error {
	readonly kind: string;
	readonly status: number;
	constructor(message: string, kind: string, status: number) {
		super(message);
		this.kind = kind;
		this.status = status;
	}
	get refusal(): boolean {
		return this.status === 422;
	}
}

export const ACT_TIMEOUT_MS = 90_000;

export interface ArmClient {
	readonly url: string;
	state(): Promise<ArmState>;
	frames(cams: readonly Cam[], maxSide?: number): Promise<{ frames: Frames; missing: Partial<Record<Cam, string>> }>;
	act(motion: Motion): Promise<MotionResult>;
	hold(): Promise<ArmState>;
	/** Torque off: the arm goes limp. */
	relax(): Promise<ArmState>;
	/**
	 * The arm's velocity for the next 0.3 s; keep sending to keep moving. The jaw tips in m/s (side toward the arm's
	 * right, reach out, height up) and their tilt in °/s (pitch down, roll), or joints by name in °/s.
	 */
	teleop(v: Record<string, number>): Promise<{ running: boolean }>;
	poses(): Promise<Poses>;
}

export function armClient(url: string, timeoutMs = 15_000): ArmClient {
	const call = async <T>(method: "GET" | "POST", path: string, body?: unknown, ms = timeoutMs): Promise<T> => {
		let res: Response;
		try {
			res = await fetch(url + path, {
				method,
				headers: { "Content-Type": "application/json" },
				body: method === "POST" ? JSON.stringify(body ?? {}) : undefined,
				signal: AbortSignal.timeout(ms),
			});
		} catch (e) {
			throw new ArmError(`armd at ${url} unreachable: ${(e as Error).message}`, "network", 0);
		}
		const text = await res.text();
		let data: unknown;
		try {
			data = JSON.parse(text);
		} catch {
			throw new ArmError(`armd ${method} ${path}: HTTP ${res.status}, not JSON: ${text.slice(0, 200)}`, "bad_response", res.status);
		}
		if (!res.ok) {
			const err = data as { error?: string; kind?: string };
			throw new ArmError(err.error ?? `HTTP ${res.status}`, err.kind ?? "error", res.status);
		}
		return data as T;
	};
	return {
		url,
		state: () => call("GET", "/state"),
		frames: (cams, maxSide) => call("POST", "/frames", maxSide ? { cams, max_side: maxSide } : { cams }),
		// A slow move outlasts the default wait.
		act: (motion) => call("POST", "/act", { motion }, Math.max(timeoutMs, ACT_TIMEOUT_MS)),
		hold: () => call("POST", "/hold"),
		relax: () => call("POST", "/relax"),
		teleop: (v) => call("POST", "/teleop", v),
		poses: () => call("GET", "/poses"),
	};
}
