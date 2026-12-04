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
}

export type Motion =
	| { kind: "delta"; pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number; speed_dps?: number; stop_on_contact?: boolean; contact_deg?: number; watch_grip?: boolean; touch?: boolean }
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
	/**
	 * `plumb`: with the line straight down from each jaw tip to the desk drawn on the wrist frame, and a ring where
	 * each tip passes `ring_cm` above the desk (the top of the thing it is coming down on; the desk by default).
	 */
	frames(cams: readonly Cam[], maxSide?: number, plumb?: boolean | { ring_cm: number }, grid?: boolean): Promise<{ frames: Frames; missing: Partial<Record<Cam, string>> }>;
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
	/**
	 * Where to send the jaws (pan, reach) so that the fixed jaw's tip (or the middle between the two tips), as the
	 * camera sees it, comes over a spot picked in a wrist picture: u, v in 0..1 of the frame taken at `joints` (the
	 * live one when left out), the spot lying `top_m` above the desk.
	 */
	aim(spot: { u: number; v: number; aspect: number; top_m: number; joints?: ArmState["joints"]; under?: "fixed jaw" | "middle"; width_m?: number }): Promise<Aim>;
}

/** `opening`, when a width was asked about: the opening that puts the tips that far apart, and the widest they go. */
export type Aim = { hit: true; pan_deg: number; reach_m: number; spot: { pan_deg: number; reach_m: number; height_m: number }; opening?: { pct: number; widest_m: number; fits: boolean } } | { hit: false; why: string };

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
		frames: (cams, maxSide, plumb, grid) => call("POST", "/frames", { cams, ...(maxSide ? { max_side: maxSide } : {}), ...(plumb ? { plumb } : {}), ...(grid ? { grid: true } : {}) }),
		// A slow move outlasts the default wait.
		act: (motion) => call("POST", "/act", { motion }, Math.max(timeoutMs, ACT_TIMEOUT_MS)),
		hold: () => call("POST", "/hold"),
		relax: () => call("POST", "/relax"),
		teleop: (v) => call("POST", "/teleop", v),
		poses: () => call("GET", "/poses"),
		aim: (spot) => call("POST", "/aim", spot),
	};
}
