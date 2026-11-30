#!/usr/bin/env node
/**
 * Fits one decider's thresholds (when the director acts on its answer) from cached answers to the labelled steps, with
 * no new calls once the cache holds `--repeat` samples per step (missing ones are asked once and cached).
 *
 * The thresholds are chosen on the train runs and reported on the val runs, before and after. The score is the mean
 * value of a decision, played the way the director plays it: ask; if the answer is unsure (-0.25, eval.ts COST), ask
 * again, reading the step's next cached sample; after `unsure_handback` unsure asks in a row, hand back to Claude
 * (HANDBACK). An answer acted on scores +1 when right and -3 when wrong. Scoring single asks alone (eval.ts `value`) makes
 * being unsure nearly free, so the fit would stop acting at all; the handback is what being unsure really costs.
 * With --weights it also tries per-option multipliers on the probabilities, kept only if they win on val.
 *
 *   npm run calibrate -- --decider jev [--repeat N] [--handback-cost C] [--weights] [--dry]
 *
 * Writes runs/calibration.json under the decider's id unless --dry: the fitted thresholds if they win on val, else the
 * ones before, with the fit and its numbers kept as provenance.
 */
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { CALIBRATION_FILE, readCalibration, type Thresholds } from "./director.ts";
import { bootstrap, COST, costOf, evaluatePasses, rejudge, setup, summarize, type Interval, type Scored } from "./eval.ts";

/** A handback: Claude is asked to look, and in 21 of 59 real `valet do` runs the run ended there. Less than a knock-over. */
export const HANDBACK = -1;

const SURE = Array.from({ length: 96 }, (_, i) => i / 100);
const MARGIN = Array.from({ length: 61 }, (_, i) => i / 100);
const COARSE_SURE = SURE.filter((_, i) => i % 5 === 0);
const COARSE_MARGIN = MARGIN.filter((_, i) => i % 5 === 0);
const WEIGHTS = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2];

/** One labelled step's answers, one per pass. */
interface Step {
	id: string;
	run: number;
	rows: Scored[];
}

const stepsOf = (rows: readonly Scored[]): Step[] => {
	const by = new Map<string, Step>();
	for (const r of rows) {
		const s = by.get(r.id) ?? { id: r.id, run: r.run, rows: [] };
		s.rows[r.pass] = r;
		by.set(r.id, s);
	}
	return [...by.values()];
};

interface Outcome {
	run: number;
	value: number;
	asks: number;
	unsure: number;
	actedRight: number;
	actedWrong: number;
	handback: number;
}

/** A decision on `step` starting from pass `start`, re-asked (the next pass) while unsure, handed back at `unsure_handback`. */
function play(step: Step, start: number, t: Thresholds, handback: number): Outcome {
	const o: Outcome = { run: step.run, value: 0, asks: 0, unsure: 0, actedRight: 0, actedWrong: 0, handback: 0 };
	const n = step.rows.length;
	for (let j = 0; j < t.unsure_handback; j++) {
		const r = rejudge(step.rows[(start + j) % n]!, t);
		o.asks++;
		o.value += costOf(r);
		if (r.acted) {
			if (r.right) o.actedRight++;
			else o.actedWrong++;
			return o;
		}
		o.unsure++;
	}
	o.handback = 1;
	o.value += handback;
	return o;
}

const plays = (steps: readonly Step[], t: Thresholds, handback: number) => steps.flatMap((s) => s.rows.map((_, i) => play(s, i, t, handback)));
const mean = (os: readonly Outcome[], f: (o: Outcome) => number) => os.reduce((a, o) => a + f(o), 0) / Math.max(1, os.length);
const value = (steps: readonly Step[], t: Thresholds, handback: number) => mean(plays(steps, t, handback), (o) => o.value);

/** The best sure and margin for these steps; ties go to the pair nearest `from`. */
function fit(steps: readonly Step[], from: Thresholds, handback: number, weights?: Record<string, number>, sure = SURE, margin = MARGIN): { t: Thresholds; value: number } {
	let best = { t: from, value: -Infinity, d: Infinity };
	for (const s of sure)
		for (const m of margin) {
			const t: Thresholds = { sure: s, margin: m, unsure_handback: from.unsure_handback, ...(weights ? { weights } : {}) };
			const v = value(steps, t, handback);
			const d = Math.abs(s - from.sure) + Math.abs(m - from.margin);
			if (v > best.value + 1e-9 || (Math.abs(v - best.value) <= 1e-9 && d < best.d)) best = { t, value: v, d };
		}
	return { t: best.t, value: best.value };
}

/** Coordinate ascent on one multiplier per option, refitting the thresholds coarsely for each. */
function fitWeights(steps: readonly Step[], from: Thresholds, handback: number, options: readonly string[]): Record<string, number> {
	const w: Record<string, number> = Object.fromEntries(options.map((o) => [o, 1]));
	let best = fit(steps, from, handback, w, COARSE_SURE, COARSE_MARGIN).value;
	for (let sweep = 0; sweep < 3; sweep++) {
		let moved = false;
		for (const o of options)
			for (const x of WEIGHTS) {
				if (x === w[o]) continue;
				const v = fit(steps, from, handback, { ...w, [o]: x }, COARSE_SURE, COARSE_MARGIN).value;
				if (v > best + 1e-9) {
					best = v;
					w[o] = x;
					moved = true;
				}
			}
		if (!moved) break;
	}
	return Object.fromEntries(Object.entries(w).filter(([, x]) => x !== 1));
}

interface Metrics {
	steps: number;
	/** Mean value of a decision, with its 90% interval over runs. */
	value: number;
	ci: Interval;
	/** Per decision. */
	actedRight: number;
	actedWrong: number;
	handback: number;
	/** Single asks, as `npm run eval` scores them. */
	ask: { value: number; accuracy: number; unsureRate: number };
}

const r3 = (v: number) => Math.round(v * 1000) / 1000;

function metrics(steps: readonly Step[], t: Thresholds, handback: number): Metrics {
	const os = plays(steps, t, handback);
	const asks = summarize(
		steps.flatMap((s) => s.rows.map((r) => rejudge(r, t))),
		steps[0]?.rows.length ?? 1,
	);
	return {
		steps: steps.length,
		value: r3(mean(os, (o) => o.value)),
		ci: bootstrap(os, (x) => mean(x, (o) => o.value)),
		actedRight: r3(mean(os, (o) => o.actedRight)),
		actedWrong: r3(mean(os, (o) => o.actedWrong)),
		handback: r3(mean(os, (o) => o.handback)),
		ask: { value: asks.value, accuracy: asks.accuracy, unsureRate: asks.unsureRate },
	};
}

/** 90% interval of the per-decision value gained by `after` over `before`, resampling runs. */
function gain(steps: readonly Step[], before: Thresholds, after: Thresholds, handback: number): Interval {
	const [b, a] = [plays(steps, before, handback), plays(steps, after, handback)];
	return bootstrap(
		a.map((o, i) => ({ run: o.run, d: o.value - b[i]!.value })),
		(rs) => rs.reduce((s, r) => s + r.d, 0) / Math.max(1, rs.length),
	);
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const line = (name: string, m: Metrics) =>
	`  ${name.padEnd(7)} value ${m.value.toFixed(3)} [${m.ci[0].toFixed(2)}, ${m.ci[1].toFixed(2)}]  acted right ${pct(m.actedRight)}  acted wrong ${pct(m.actedWrong)}  handback ${pct(m.handback)}  | single asks: top-1 ${pct(m.ask.accuracy)}, unsure ${pct(m.ask.unsureRate)}, value ${m.ask.value.toFixed(3)}`;
const show = (t: Thresholds) => `sure ${t.sure}, margin ${t.margin}, unsure_handback ${t.unsure_handback}${t.weights && Object.keys(t.weights).length ? `, weights ${JSON.stringify(t.weights)}` : ""}`;

async function main(): Promise<number> {
	const { values } = parseArgs({
		options: {
			decider: { type: "string" },
			repeat: { type: "string" },
			"handback-cost": { type: "string" },
			weights: { type: "boolean" },
			dry: { type: "boolean" },
			config: { type: "string" },
			runs: { type: "string" },
			set: { type: "string" },
			width: { type: "string" },
		},
	});
	const s = await setup({ ...values, split: "all" });
	const passes = Math.max(1, Number(values.repeat ?? 3));
	const handback = Number(values["handback-cost"] ?? HANDBACK);
	const before = s.ask.thresholds;
	if (passes < before.unsure_handback) console.log(`note: ${passes} passes for unsure_handback ${before.unsure_handback}: a re-ask repeats an answer already read`);
	const { rows } = await evaluatePasses(s, s.base, "calibrate", passes, Number(values.width ?? 4));
	const all = stepsOf(rows);
	const train = all.filter((x) => x.rows[0]!.split === "train");
	const val = all.filter((x) => x.rows[0]!.split === "val");
	const runs = (xs: readonly Step[]) => new Set(xs.map((x) => x.run)).size;
	console.log(`${s.decider.id}: ${all.length} steps x ${passes} passes (${s.ask.calls} calls, ${s.ask.cached} from the cache); train ${train.length} steps in ${runs(train)} runs, val ${val.length} in ${runs(val)}; handback ${handback}`);

	let after = fit(train, before, handback).t;
	console.log(`\nfitted on train: ${show(after)}\n         before: ${show(before)}`);
	if (values.weights) {
		const options = [...new Set(rows.flatMap((r) => Object.keys(r.probabilities)))].sort();
		const weighted = fit(train, before, handback, fitWeights(train, before, handback, options)).t;
		const [plain, w] = [value(val, after, handback), value(val, weighted, handback)];
		console.log(`with weights: ${show(weighted)}; on val ${w.toFixed(3)} against ${plain.toFixed(3)} without: ${w > plain ? "kept" : "dropped"}`);
		if (w > plain) after = weighted;
	}
	const m = {
		train: { before: metrics(train, before, handback), after: metrics(train, after, handback) },
		val: { before: metrics(val, before, handback), after: metrics(val, after, handback) },
	};
	const g = gain(val, before, after, handback);
	console.log(`\ntrain (fitted here), per decision:\n${line("before", m.train.before)}\n${line("after", m.train.after)}`);
	console.log(`val (held out), per decision:\n${line("before", m.val.before)}\n${line("after", m.val.after)}`);
	console.log(`  gain on val: ${(m.val.after.value - m.val.before.value).toFixed(3)} per decision [${g[0].toFixed(2)}, ${g[1].toFixed(2)}] (90%, paired over runs)`);

	const wins = m.val.after.value > m.val.before.value;
	const chosen = wins ? after : before;
	console.log(wins ? `\nthe fit wins on val: ${show(after)}` : `\nthe fit does not win on val: keeping ${show(before)}`);
	if (values.dry) {
		console.log("--dry: runs/calibration.json left alone");
		return 0;
	}
	const file = readCalibration(s.runsDir);
	file[s.decider.id] = {
		sure: chosen.sure,
		margin: chosen.margin,
		unsure_handback: chosen.unsure_handback,
		...(chosen.weights && Object.keys(chosen.weights).length ? { weights: chosen.weights } : {}),
		fitted: {
			at: new Date().toISOString().slice(0, 10),
			by: `npm run calibrate -- --decider ${values.decider ?? s.decider.id} --repeat ${passes}${values["handback-cost"] ? ` --handback-cost=${handback}` : ""}${values.weights ? " --weights" : ""}`,
			cost: { ...COST, handback },
			n: { passes, train_steps: train.length, train_runs: runs(train), val_steps: val.length, val_runs: runs(val) },
			before: { ...before, val: m.val.before, train: m.train.before },
			fit: { ...after, val: m.val.after, train: m.train.after, val_gain_ci: g },
			kept: wins ? "fit" : "before",
		},
	};
	writeFileSync(join(s.runsDir, CALIBRATION_FILE), `${JSON.stringify(file, null, 1)}\n`);
	console.log(`\nwrote ${s.decider.id}'s thresholds to ${join(s.runsDir, CALIBRATION_FILE)}`);
	return 0;
}

if (import.meta.main)
	main().then(
		(code) => process.stdout.write("", () => process.exit(code)),
		(e) => {
			console.error(`calibrate: ${(e as Error).message}`);
			process.exit(1);
		},
	);
