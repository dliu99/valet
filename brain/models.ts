import { readFile } from "node:fs/promises";
import type { Api, Model } from "@earendil-works/pi-ai";
import { openAICompletionsApi } from "@earendil-works/pi-ai/api/openai-completions.lazy";
import { createProvider, type MutableModels } from "@earendil-works/pi-ai/models";
import { builtinModels } from "@earendil-works/pi-ai/providers/all";
import type { Config } from "./config.ts";

/**
 * The one place a "provider/model" spec becomes a pi-ai chat model, for the agent's planner and the chat decider alike.
 * Besides pi-ai's own providers (anthropic, google, ...) there is `local`: an OpenAI-compatible server (Ollama by
 * default, `[local] base_url`) whose models are taken by name as they are asked for.
 */
export interface ChatModels {
	models: MutableModels;
	/** The chat model a spec names; throws when there is none. */
	resolve(spec: string): Model<Api>;
}

export function chatModels(config: Pick<Config, "localBaseUrl" | "localKeyFile">): ChatModels {
	const key = async () => process.env.LOCAL_API_KEY ?? (config.localKeyFile ? (await readFile(config.localKeyFile, "utf8")).trim() : "local");
	const models = builtinModels();
	const local = new Map<string, Model<"openai-completions">>();
	const publish = () =>
		models.setProvider(
			createProvider<"openai-completions">({
				id: "local",
				name: "local",
				baseUrl: config.localBaseUrl,
				auth: { apiKey: { name: "the local server's key", resolve: async () => ({ auth: { apiKey: await key() }, source: "none" }) } },
				models: [...local.values()],
				api: openAICompletionsApi(),
			}) as never,
		);
	publish();
	return {
		models,
		resolve(spec) {
			const { provider, modelId } = splitModel(spec);
			if (provider === "local" && !local.has(modelId)) {
				local.set(modelId, localModel(modelId, config.localBaseUrl));
				publish();
			}
			const model = models.getModel(provider, modelId) as Model<Api> | undefined;
			if (!model) throw new Error(`no pi-ai chat model ${spec}`);
			return model;
		},
	};
}

/**
 * A model on the local server. Thinking is off unless a caller asks for it: pi-ai then sends reasoning_effort "none",
 * which Ollama reads as think=false.
 */
function localModel(id: string, baseUrl: string): Model<"openai-completions"> {
	return {
		id,
		name: id,
		api: "openai-completions",
		provider: "local",
		baseUrl,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		reasoning: true,
		thinkingLevelMap: { off: "none" },
		contextWindow: 32_768,
		maxTokens: 4_096,
		compat: { supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: true, maxTokensField: "max_tokens" },
	};
}

function splitModel(spec: string): { provider: string; modelId: string } {
	const i = spec.indexOf("/");
	if (i < 1 || i === spec.length - 1) throw new Error(`expected provider/model, got ${JSON.stringify(spec)}`);
	return { provider: spec.slice(0, i), modelId: spec.slice(i + 1) };
}
