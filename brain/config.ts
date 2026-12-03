import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parse } from "smol-toml";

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

export interface Config {
	armdUrl: string;
	viewpoints: { wrist: string; side: string };
	/** chat: a provider/model; resolution: gemini's image detail; attentionMode: h2o's reading. */
	decider: { kind: DeciderKind; baseUrl: string; model: string; chat: string; resolution: Resolution; attentionMode: AttentionMode };
	/** The model that checks key states in `valet do`, as provider/model. */
	overseer: string;
	/** The OpenAI-compatible server behind the `local` provider. */
	localBaseUrl: string;
	/** A file holding its API key (llama-server --api-key-file), when it wants one; LOCAL_API_KEY in the env also works. */
	localKeyFile?: string;
	uiPort: number;
	runsDir: string;
	/** The valet.toml it was read from, if any. */
	file?: string;
}

export const DEFAULTS: Config = {
	armdUrl: "http://127.0.0.1:8750",
	viewpoints: { wrist: "on the gripper, looking along the jaws", side: "fixed, beside the table" },
	decider: { kind: "h2o", baseUrl: "", model: "", chat: "anthropic/claude-opus-5-5", resolution: "low", attentionMode: "two-way" },
	overseer: "anthropic/claude-opus-5-5",
	localBaseUrl: LOCAL_BASE_URL,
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
			resolution,
			attentionMode,
		},
		overseer: t.overseer?.model ?? d.overseer,
		localBaseUrl: t.local?.base_url ?? d.localBaseUrl,
		...(t.local?.api_key_file ? { localKeyFile: String(t.local.api_key_file) } : {}),
		uiPort: t.ui?.port ?? d.uiPort,
		runsDir: d.runsDir,
		...(file ? { file } : {}),
	};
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
