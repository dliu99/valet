import type { ArmState } from "./arm.ts";
import type { JsonObject } from "./decision.ts";

/** How many recent steps Jev sees. */
export const RECENT = 8;
/** Jev unsure this many steps in a row hands back. */
export const UNSURE_HANDBACK = 2;

export interface Level {
	value: number;
	label: string;
}

/** The value a score stands for: scores run 0..levels-1 and fall between levels, read linearly between their values. */
export function levelValue(levels: readonly Level[], score: number): number {
	const top = levels.length - 1;
	const s = Math.min(top, Math.max(0, score));
	const i = Math.min(top - 1, Math.floor(s));
	return levels[i]!.value + (s - i) * (levels[i + 1]!.value - levels[i]!.value);
}

export const WRIST_CONVENTION =
	"The wrist image is upright: image up is away from the robot's base, image right is the arm's right. With the gripper open only the fixed jaw is in view; the opening is to its right.";

const GRIP_MEANING: Record<ArmState["grip"], string> = {
	open: "open",
	holding: "holding: told to close, it stopped part way, so something is between the jaws",
	jammed: "jammed: told to close, it stopped wide open",
	empty: "empty: told to close, it closed fully on nothing",
	unknown: "unknown",
};

/** The arm's pose and what its gripper sensed, as Jev reads them in `state`. */
export function armFacts(arm: ArmState): JsonObject {
	return {
		arm: {
			jaw_tip_height_above_table_cm: round(arm.height_m * 100, 1),
			reach_from_base_cm: round(arm.reach_m * 100, 1),
			pan_deg: round(arm.pan_deg, 1),
			pitch_deg: round(arm.pitch_deg, 1),
			wrist_roll_deg: round(arm.roll_deg, 1),
			gripper_open_pct: round(arm.gripper_pct, 0),
		},
		gripper: GRIP_MEANING[arm.grip] ?? arm.grip,
	};
}

function round(v: number, digits: number): number {
	const f = 10 ** digits;
	return Math.round(v * f) / f;
}
