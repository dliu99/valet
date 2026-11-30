import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parse } from "smol-toml";
import type { Gate } from "./director.ts";

export type DeciderKind = "jev" | "h2o" | "gemini";
export const DECIDER_KINDS: readonly DeciderKind[] = ["jev", "h2o", "gemini"];

export interface Config {
	armdUrl: string;
	viewpoints: { wrist: string; side: string };
	/** `gate` holds only what [decider] sets; the rest of the gate is the director's GATE. */
	decider: { kind: DeciderKind; baseUrl: string; model: string; boxModel: string; gate: Partial<Gate> };
	/** Checks `valet do`'s checkpoints: `model` (a Claude model needs ANTHROPIC_API_KEY), else `fallback`, a Gemini model. */
	judge: { model: string; fallback: string };
	uiPort: number;
	runsDir: string;
}

export const DEFAULTS: Config = {
	armdUrl: "http://127.0.0.1:8750",
	viewpoints: { wrist: "on the gripper, looking along the jaws", side: "fixed, beside the table" },
	decider: { kind: "jev", baseUrl: "", model: "", boxModel: "gemini-3.1-flash-lite", gate: {} },
	judge: { model: "claude-haiku-5-5", fallback: "gemini-3.5-flash" },
	uiPort: 8760,
	runsDir: "runs",
};

type Table = Record<string, any>;

export function loadConfig(path?: string): Config {
	const file = path ?? (existsSync("valet.toml") ? "valet.toml" : undefined);
	const t: Table = file ? parse(readFileSync(file, "utf8")) : {};
	const d = DEFAULTS;
	// Like the judge's fallback: without TYPESAFE_API_KEY, Gemini decides unless valet.toml says otherwise.
	const kind = t.decider?.kind ?? (process.env.TYPESAFE_API_KEY ? d.decider.kind : "gemini");
	if (!DECIDER_KINDS.includes(kind)) throw new Error(`[decider] kind must be one of ${DECIDER_KINDS.join(", ")}, got ${JSON.stringify(kind)}`);
	return {
		armdUrl: t.armd?.url ?? d.armdUrl,
		viewpoints: { wrist: t.cameras?.wrist_view ?? d.viewpoints.wrist, side: t.cameras?.side_view ?? d.viewpoints.side },
		decider: {
			kind,
			baseUrl: t.decider?.base_url ?? d.decider.baseUrl,
			model: t.decider?.model ?? d.decider.model,
			boxModel: t.decider?.box_model ?? d.decider.boxModel,
			gate: Object.fromEntries((["sure", "margin"] as const).filter((k) => t.decider?.[k] !== undefined).map((k) => [k, probability(`[decider] ${k}`, t.decider[k])])),
		},
		judge: { model: t.judge?.model ?? d.judge.model, fallback: t.judge?.fallback ?? d.judge.fallback },
		uiPort: t.ui?.port ?? d.uiPort,
		runsDir: d.runsDir,
	};
}

export function probability(name: string, v: unknown): number {
	const p = typeof v === "string" && v.trim() !== "" ? Number(v) : v;
	if (typeof p !== "number" || !(p >= 0 && p <= 1)) throw new Error(`${name} must be a number from 0 to 1, got ${JSON.stringify(v)}`);
	return p;
}

export function loadEnv(cwd = process.cwd()): string | undefined {
	const candidates = [join(cwd, ".env")];
	const main = mainCheckout(cwd);
	if (main) candidates.push(join(main, ".env"));
	const found = candidates.find((f) => existsSync(f));
	if (found) process.loadEnvFile(found);
	return found;
}

function mainCheckout(cwd: string): string | undefined {
	const dotGit = join(cwd, ".git");
	if (!existsSync(dotGit)) return undefined;
	const m = /^gitdir:\s*(.+)$/m.exec(safeRead(dotGit));
	if (!m) return undefined;
	const worktreesDir = dirname(m[1]!.trim());
	return dirname(dirname(worktreesDir));
}

function safeRead(file: string): string {
	try {
		return readFileSync(file, "utf8");
	} catch {
		return "";
	}
}
