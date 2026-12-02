import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parse } from "smol-toml";
import type { Gate } from "./director.ts";

<<<<<<< HEAD
export type DeciderKind = "jev" | "h2o" | "chat" | "gemini";
export const DECIDER_KINDS: readonly DeciderKind[] = ["jev", "h2o", "chat", "gemini"];
=======
export type DeciderKind = "jev" | "gemini" | "h2o" | "chat";
export const DECIDER_KINDS: readonly DeciderKind[] = ["jev", "gemini", "h2o", "chat"];

/** How much detail Gemini Decision 1 takes from each image; more costs more input tokens. */
export type Resolution = "low" | "medium" | "high" | "ultra_high";
export const RESOLUTIONS: readonly Resolution[] = ["low", "medium", "high", "ultra_high"];

/** How h2o reads the prompt: one-way (causal) or two-way (bidirectional full-attention layers); "" leaves it to the server. */
export type AttentionMode = "" | "one-way" | "two-way";
export const ATTENTION_MODES: readonly AttentionMode[] = ["", "one-way", "two-way"];

/** Ollama's OpenAI-compatible endpoint, where `local/<model>` names a model by default. */
export const LOCAL_BASE_URL = "http://127.0.0.1:11434/v1";
>>>>>>> origin/main

export interface Config {
	armdUrl: string;
	viewpoints: { wrist: string; side: string };
<<<<<<< HEAD
	/** `gate` holds only what [decider] sets; the rest of the gate is the director's GATE. */
	decider: { kind: DeciderKind; baseUrl: string; model: string; chat: string; boxModel: string; gate: Partial<Gate> };
	planner: { provider: string; model: string };
=======
	/** chat: a provider/model; resolution: gemini's image detail; attentionMode: h2o's reading. */
	decider: { kind: DeciderKind; baseUrl: string; model: string; chat: string; resolution: Resolution; attentionMode: AttentionMode };
	/** The model that checks key states in `valet do`, as provider/model. */
	overseer: string;
	/** The OpenAI-compatible server behind the `local` provider. */
	localBaseUrl: string;
>>>>>>> origin/main
	uiPort: number;
	runsDir: string;
}

export const DEFAULTS: Config = {
	armdUrl: "http://127.0.0.1:8750",
	viewpoints: { wrist: "on the gripper, looking along the jaws", side: "fixed, beside the table" },
<<<<<<< HEAD
	decider: { kind: "jev", baseUrl: "", model: "", chat: "anthropic/claude-opus-5-5", boxModel: "gemini-3.1-flash-lite", gate: {} },
	planner: { provider: "anthropic", model: "claude-opus-5-5" },
=======
	decider: { kind: "jev", baseUrl: "", model: "", chat: "anthropic/claude-opus-5-5", resolution: "low", attentionMode: "two-way" },
	overseer: "anthropic/claude-opus-5-5",
	localBaseUrl: LOCAL_BASE_URL,
>>>>>>> origin/main
	uiPort: 8760,
	runsDir: "runs",
};

type Table = Record<string, any>;

export function loadConfig(path?: string): Config {
	const file = path ?? (existsSync("valet.toml") ? "valet.toml" : undefined);
	const t: Table = file ? parse(readFileSync(file, "utf8")) : {};
	const d = DEFAULTS;
	const kind = t.decider?.kind ?? d.decider.kind;
	if (!DECIDER_KINDS.includes(kind)) throw new Error(`[decider] kind must be one of ${DECIDER_KINDS.join(", ")}, got ${JSON.stringify(kind)}`);
	const resolution = t.decider?.resolution ?? d.decider.resolution;
	if (!RESOLUTIONS.includes(resolution)) throw new Error(`[decider] resolution must be one of ${RESOLUTIONS.join(", ")}, got ${JSON.stringify(resolution)}`);
	const attentionMode = t.decider?.attention_mode ?? d.decider.attentionMode;
	if (!ATTENTION_MODES.includes(attentionMode)) throw new Error(`[decider] attention_mode must be one of ${ATTENTION_MODES.map((m) => JSON.stringify(m)).join(", ")}, got ${JSON.stringify(attentionMode)}`);
	return {
		armdUrl: t.armd?.url ?? d.armdUrl,
		viewpoints: { wrist: t.cameras?.wrist_view ?? d.viewpoints.wrist, side: t.cameras?.side_view ?? d.viewpoints.side },
		decider: {
			kind,
			baseUrl: t.decider?.base_url ?? d.decider.baseUrl,
			model: t.decider?.model ?? d.decider.model,
			chat: t.decider?.chat ?? d.decider.chat,
<<<<<<< HEAD
			boxModel: t.decider?.box_model ?? d.decider.boxModel,
			gate: Object.fromEntries((["sure", "margin"] as const).filter((k) => t.decider?.[k] !== undefined).map((k) => [k, probability(`[decider] ${k}`, t.decider[k])])),
=======
			resolution,
			attentionMode,
>>>>>>> origin/main
		},
		overseer: t.overseer?.model ?? d.overseer,
		localBaseUrl: t.local?.base_url ?? d.localBaseUrl,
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
