export type Cam = "wrist" | "side";
export const CAMS: readonly Cam[] = ["wrist", "side"];

export type Grip = "open" | "holding" | "jammed" | "empty" | "unknown";

export interface ArmState {
	t: number;
	kind: "so101" | "fake" | "sim";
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
	| { kind: "delta"; pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number; speed_dps?: number; stop_on_contact?: boolean; contact_deg?: number }
	| { kind: "to"; pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number; speed_dps?: number; stop_on_contact?: boolean; contact_deg?: number }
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

export interface Ray {
	origin_m: number[];
	dir: number[];
}
export type Located = ({ hit: true; xyz_m: number[]; pan_deg: number; reach_m: number; height_m: number } | { hit: false; why: string }) & { ray: Ray };
/** A point of the upright frame: u across, v down, each 0..1. */
export interface UV {
	u: number;
	v: number;
}
export type Side = "left" | "right" | "top" | "bottom";
/** SAM 3's best mask for one prompt. `whole` is false when the mask reaches the frame's edge (`touches` says which). */
export type Segment =
	| { found: false; score: number; count: 0 }
	| {
			found: true;
			score: number;
			count: number;
			whole: boolean;
			touches: Side[];
			area: number;
			bbox_px: [number, number, number, number];
			box: { left: number; top: number; right: number; bottom: number };
			centroid: UV;
			top: UV;
			bottom: UV;
			left: UV;
			right: UV;
			mask_png_b64?: string;
	  };
/** One whole object some prompt found, numbered as `outlined` draws it. */
export type Candidate = Extract<Segment, { found: true }> & { n: number; prompt: string };
export interface Segmentation {
	frame: Omit<Frame, "data_b64"> & { data_b64?: string };
	size: number;
	ms: number;
	load_ms?: number;
	results: Record<string, Segment>;
	/** With `candidates`: every whole object any prompt found, and the frame with each outlined and numbered. */
	candidates?: Candidate[];
	outlined?: Frame;
}
export interface SegmentOptions {
	cam?: Cam;
	size?: 336 | 504 | 672 | 1008;
	maxSide?: number;
	mask?: boolean;
	frame?: boolean;
	/** A recorded upright frame (base64 JPEG) to segment instead of the live one, and the wrist roll it was turned at. */
	image?: string;
	wrist_roll_deg?: number;
	candidates?: boolean;
}
export const SEGMENT_TIMEOUT_MS = 60_000;
export const ACT_TIMEOUT_MS = 90_000;

export type Triangulated = { ok: true; xyz_m: number[]; pan_deg: number; reach_m: number; height_m: number; gap_m: number; angle_deg: number } | { ok: false; why: string; angle_deg: number };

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
	/** Where (u, v) of the upright wrist frame lies on a plane heightM above the table, at the live joints or the given ones. */
	locate(u: number, v: number, aspect: number, heightM: number, joints?: Record<string, number>): Promise<Located>;
	triangulate(a: Ray, b: Ray): Promise<Triangulated>;
	segment(prompts: string[], opts?: SegmentOptions): Promise<Segmentation>;
	/** Where both jaws (the spoons, when fitted) reach to: now, or with the tips at `pose` and the gripper at `pct`. */
	jaws(body: { pose?: { pan_deg?: number; reach_m?: number; height_m?: number; pitch_deg?: number; roll_deg?: number }; pct?: number }): Promise<Jaws>;
}

type Placed3 = { pan_deg: number; reach_m: number; height_m: number };
export interface Jaws {
	fixed: Placed3;
	moving: Placed3;
	gap_m: number;
	/** Which way the fixed jaw's inner face looks across the table, from the arm's line out to the jaws, counter-clockwise. */
	face_deg: number;
	/** The hand's lowest point there, above the desk, and which part it is. */
	lowest: { height_m: number; part: string };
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
		// A slow move (a held slice re-tilted at 12°/s) outlasts the default wait.
		act: (motion) => call("POST", "/act", { motion }, Math.max(timeoutMs, ACT_TIMEOUT_MS)),
		hold: () => call("POST", "/hold"),
		relax: () => call("POST", "/relax"),
		teleop: (v) => call("POST", "/teleop", v),
		poses: () => call("GET", "/poses"),
		locate: (u, v, aspect, heightM, joints) => call("POST", "/locate", { u, v, aspect, height_m: heightM, ...(joints ? { joints } : {}) }),
		triangulate: (a, b) => call("POST", "/triangulate", { a, b }),
		jaws: (body) => call("POST", "/jaws", body),
		segment: (prompts, opts = {}) => {
			const { maxSide, ...rest } = opts;
			return call("POST", "/segment", { prompts, ...rest, ...(maxSide ? { max_side: maxSide } : {}) }, Math.max(timeoutMs, SEGMENT_TIMEOUT_MS));
		},
	};
}
