import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ConversationId } from "@earendil-works/pi-durable";
import { ctx, runEntries, RunDoc, type MotionData, type StepData, type Store, type TickData, type TurnData } from "./record.ts";

/**
 * A run as something to read or hand on, away from the store: every turn in order with what the planner said and
 * called, all each tool told it, the picture it got back, each question the decision model was asked with its answer
 * and picture, and each motion armd ran. One self-contained page (pictures inlined), and the same as Markdown beside
 * the pictures as files.
 */

interface Item {
	at: string;
	title: string;
	lines: string[];
	/** A frame under runs/frames, by its sha256. */
	frame?: string;
}

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const secs = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
const json = (v: unknown) => JSON.stringify(v);

export interface RunExport {
	html: string;
	markdown: string;
	/** Picture files the Markdown names: file name to JPEG bytes. */
	frames: Map<string, Buffer>;
	entries: unknown[];
}

export async function exportRun(store: Store, id: number): Promise<RunExport> {
	const run = await store.harness.snapshot(RunDoc, id as ConversationId, ctx);
	if (!run) throw new Error(`no run ${id}`);
	const entries = await runEntries(store, id as ConversationId);
	const t0 = run.startedAt;
	const at = (t: number | undefined) => (t ? `+${secs(t - t0)}` : "");
	const items: Item[] = [];
	for (const e of entries) {
		if (e.kind === "valet.turn") {
			const d = e.data as TurnData;
			items.push({ at: at(d.t), title: `Turn ${d.turn}: the planner (${d.model}, thought for ${secs(d.ms)})`, lines: [d.thought || "(no words)", ...d.calls.map((c) => `calls ${c.name} ${json(c.arguments)}`)] });
		} else if (e.kind === "valet.step") {
			const d = e.data as StepData;
			const [line] = d.why.split(" | ");
			items.push({ at: "", title: `${d.skill.replace(/^agent:/, "tool ")} (${secs(d.ms)}, ${d.ok ? "ok" : "failed"})`, lines: [line ?? "", ...(d.output ? [d.output] : []), ...(d.log?.length ? [`log:\n${d.log.join("\n")}`] : [])], ...(d.frame ? { frame: d.frame } : {}) });
		} else if (e.kind === "valet.tick") {
			const d = e.data as TickData;
			const questions = d.questions as Record<string, { instructions?: string; criteria?: unknown }>;
			const answers = (d.answers ?? {}) as Record<string, unknown>;
			const lines = Object.entries(questions).map(([k, q]) => `asked: ${q.instructions ?? k}${q.criteria && !("true" in (q.criteria as object)) ? ` ${json(q.criteria)}` : ""}\nanswer: ${json(answers[k])}`);
			if (d.error) lines.push(`error: ${d.error}`);
			items.push({ at: at(d.t), title: `decision model ${d.decider} (${secs(d.ms.model)})`, lines, ...(d.frames[0] ? { frame: d.frames[0].sha256 } : {}) });
		} else if (e.kind === "valet.motion") {
			const d = e.data as MotionData & { motion: unknown; result: { ok?: boolean; refused?: string; stopped?: string; after?: Record<string, number | string> } | null; error: string | null; ms: number };
			const a = d.result?.after;
			const pose = a ? `pan ${a.pan_deg}°, reach ${(Number(a.reach_m) * 100).toFixed(1)} cm, height ${(Number(a.height_m) * 100).toFixed(1)} cm, pitch ${a.pitch_deg}°, roll ${a.roll_deg}°, spoons ${a.gripper_pct}%` : "";
			items.push({ at: "", title: `motion (${secs(d.ms)})`, lines: [json(d.motion), d.error ? `error: ${d.error}` : `${d.result?.ok ? "moved" : (d.result?.refused ?? d.result?.stopped ?? "did not finish")}; now ${pose}`] });
		}
	}
	const frames = new Map<string, Buffer>();
	const bytes = (sha: string) => {
		const file = join(store.framesDir, `${sha}.jpg`);
		return existsSync(file) ? readFileSync(file) : undefined;
	};
	const head = [`Run #${id}: ${run.goal}`, `${run.status}${run.endedAt ? ` after ${secs(run.endedAt - run.startedAt)}` : ""}; planner ${run.planner}; ${run.decider}`, ...(run.summary ? [`Summary: ${run.summary}`] : [])];

	const md: string[] = [`# ${head[0]}`, "", ...head.slice(1), ""];
	const body: string[] = [];
	items.forEach((it, i) => {
		const pic = it.frame ? bytes(it.frame) : undefined;
		const name = pic ? `${String(i + 1).padStart(3, "0")}.jpg` : undefined;
		if (pic && name) frames.set(name, pic);
		md.push(`## ${i + 1}. ${it.title}${it.at ? ` ${it.at}` : ""}`, "", ...it.lines.flatMap((l) => ["```", l, "```"]), ...(name ? ["", `![${name}](frames/${name})`] : []), "");
		body.push(`<section class="${it.title.startsWith("Turn") ? "turn" : it.title.startsWith("decision") ? "ask" : it.title.startsWith("motion") ? "motion" : "tool"}"><h2>${i + 1}. ${esc(it.title)} <small>${esc(it.at)}</small></h2>${it.lines.map((l) => `<pre>${esc(l)}</pre>`).join("")}${pic ? `<img src="data:image/jpeg;base64,${pic.toString("base64")}" alt="picture ${i + 1}">` : ""}</section>`);
	});
	const html = `<!doctype html><html><head><meta charset="utf-8"><title>valet run #${id}</title><style>
body{font:14px/1.45 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#16181d;background:#fff}
h1{font-size:19px}h2{font-size:14px;margin:0 0 6px}small{color:#667;font-weight:400}
section{border:1px solid #d9dde3;border-radius:8px;padding:10px 12px;margin:10px 0}
section.turn{background:#f4f1ff}section.ask{background:#fff7e8}section.motion{background:#f5f6f8;color:#445}
pre{white-space:pre-wrap;word-break:break-word;margin:4px 0;font:12.5px/1.4 ui-monospace,Menlo,monospace}
img{max-width:100%;border-radius:6px;margin-top:6px;display:block}
</style></head><body><h1>${esc(head[0]!)}</h1>${head.slice(1).map((l) => `<p>${esc(l)}</p>`).join("")}${body.join("\n")}</body></html>`;
	return { html, markdown: md.join("\n"), frames, entries: entries.map((e) => ({ id: String(e.id), kind: e.kind, data: e.data })) };
}

/** Writes the export under `dir`: trace.html (self-contained), trace.md with frames/, and trace.json (every record). */
export async function writeExport(store: Store, id: number, dir: string): Promise<string> {
	const x = await exportRun(store, id);
	mkdirSync(join(dir, "frames"), { recursive: true });
	writeFileSync(join(dir, "trace.html"), x.html);
	writeFileSync(join(dir, "trace.md"), x.markdown);
	writeFileSync(join(dir, "trace.json"), JSON.stringify(x.entries, null, 1));
	for (const [name, b] of x.frames) writeFileSync(join(dir, "frames", name), b);
	return dir;
}
