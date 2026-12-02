"""valet-opt: GEPA over the words one decider reads, trained on the train split, selected on part of val, reported on val.

  uv run --no-sync valet-opt --decider chat --chat anthropic/claude-haiku-5-5 [--reflection anthropic/claude-haiku-5-5]
                             [--budget 600] [--minibatch 8] [--select 80] [--save]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .adapter import ErrorWeightedSelector, WordsAdapter, templates, total_chars
from . import evalcli
from .evalcli import AUTO, HAND, ROOT, Decider, Ledger, amount_levels, current_texts, paired, read_items, run_eval


def load_env() -> None:
    """The keys brain/config.ts loadEnv reads: this checkout's .env, else the main checkout's."""
    for f in (ROOT / ".env", Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()).parent / ".env"):
        if f.is_file():
            for line in f.read_text().splitlines():
                k, eq, v = line.partition("=")
                if eq and not line.lstrip().startswith("#"):
                    os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))
            return


def static_rows(decider: Decider) -> tuple[str, set[str], set[str]]:
    """The decider's id, and the steps whose score cannot depend on the words: nothing accepted on offer, or one skill only."""
    js = r"""
import { readLabelled, offeredFor } from "./brain/eval.ts"; import { SKILLS } from "./brain/skills.ts";
const items = process.argv.slice(1).flatMap(readLabelled); const skip = [], only = [];
for (const i of items) { const o = offeredFor(i, SKILLS, { texts: {}, history: [] }); const n = o.map((k) => k.name);
  if (!i.accepted.some((c) => n.includes(c) || c === "done" || c === "stuck")) skip.push(i.id); else if (o.length === 1 && !o[0].amount) only.push(i.id); }
console.log(JSON.stringify({ skip, only }));"""
    d = json.loads(subprocess.run(["node", "--input-type=module", "-e", js, str(HAND), str(AUTO)], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    one = next(i for i in read_items() if i.id not in d["skip"] and i.id not in d["only"])
    doc = run_eval(decider, [one.id], {})
    return doc["decider"], set(d["skip"]), set(d["only"])


def reflection_lm(model: str, base: str | None, max_tokens: int, extra: dict | None):
    from gepa.lm import LM

    kw = {"extra_body": extra} if extra else {}
    if base:  # an OpenAI-compatible server, e.g. Ollama's /v1
        return LM(model, max_tokens=max_tokens, api_base=base, api_key="local", **kw)
    return LM(model, max_tokens=max_tokens, **kw)


def report_on(decider: Decider, diff: dict[str, str], select_ids: set[str], ledger: Ledger, width: int, repeat: int) -> dict:
    out = {}
    for name, file in (("hand", HAND), ("auto", AUTO)):
        doc = run_eval(decider, None, {"gepa": diff}, sets=str(file), split="val", width=width, repeat=repeat, ledger=ledger)
        cur, new = doc["variants"][0], doc["variants"][-1]
        held = [r for r in new["rows"] if r["id"] not in select_ids]
        out[name] = {
            "current": cur["summary"] | {"confusions": cur["summary"]["confusions"][:6]},
            "gepa": new["summary"] | {"confusions": new["summary"]["confusions"][:6]},
            "paired": paired(cur["rows"], new["rows"]),
            "paired_not_selected_on": paired(cur["rows"], held),
            "table": doc["stderr"].split("\n\nvariant")[1].split("\n\n")[0] if "\n\nvariant" in doc["stderr"] else "",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decider", required=True)
    ap.add_argument("--chat")
    ap.add_argument("--reflection", default="anthropic/claude-haiku-5-5")
    ap.add_argument("--reflection-base", help="api_base of an OpenAI-compatible reflection server (Ollama: http://127.0.0.1:11434/v1)")
    ap.add_argument("--reflection-max-tokens", type=int, default=2000, help="more for a model that thinks before it answers")
    ap.add_argument("--reflection-extra", help='JSON added to each reflection request body; Ollama thinking models: \'{"think": false}\', or they spend max_tokens thinking and answer nothing')
    ap.add_argument("--no-images", action="store_true", help="for a reflection LM that cannot see: leave the wrist frames out")
    ap.add_argument("--budget", type=int, default=600, help="GEPA max_metric_calls")
    ap.add_argument("--minibatch", type=int, default=8)
    ap.add_argument("--select", type=int, default=80, help="val steps GEPA selects on; the report covers all of val")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--call-price", type=float, default=0.0, help="USD per decider call, for the cost line")
    ap.add_argument("--repeat", type=int, default=2, help="passes per step in the val report")
    ap.add_argument("--noise", type=float, default=0.03, help="the least gain in mean step score that counts beyond noise")
    ap.add_argument("--runs", help="another runs dir for eval (its own prompts.json and calibration.json), e.g. to start from older words")
    ap.add_argument("--out")
    ap.add_argument("--save", action="store_true", help="save the winner to this decider's words if it beats today's on val beyond noise")
    a = ap.parse_args()

    load_env()
    os.chdir(ROOT)
    if a.runs:
        evalcli.RUNS = Path(a.runs).resolve()
    decider = Decider(a.decider, a.chat)
    ledger = Ledger()
    t0 = time.monotonic()
    decider_id, skip, only = static_rows(decider)
    items = [i for i in read_items() if i.id not in skip]
    train = [i for i in items if i.split == "train" and i.id not in only]
    val = [i for i in items if i.split == "val" and i.id not in only]
    rnd = random.Random(a.seed)
    select = rnd.sample(val, min(a.select, len(val)))
    base = current_texts(decider_id)
    levels = amount_levels()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    out = Path(a.out or ROOT / "runs/opt" / f"{stamp}-{decider_id.replace('/', '_').replace(':', '_')}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{decider_id}: {len(train)} train steps, selecting on {len(select)} of {len(val)} val steps; {len(base)} targets, {total_chars(base)} characters; reflection {a.reflection}; budget {a.budget}", flush=True)

    import gepa

    adapter = WordsAdapter(decider, base, levels, ledger, width=a.width, seed=a.seed, images=not a.no_images)
    lm = reflection_lm(a.reflection, a.reflection_base, a.reflection_max_tokens, json.loads(a.reflection_extra) if a.reflection_extra else None)
    result = gepa.optimize(
        seed_candidate=base,
        trainset=train,
        valset=select,
        adapter=adapter,
        reflection_lm=lm,
        reflection_prompt_template=templates(base, levels),
        module_selector=ErrorWeightedSelector(a.seed),
        reflection_minibatch_size=a.minibatch,
        max_metric_calls=a.budget,
        cache_evaluation=True,
        run_dir=str(out / "gepa"),
        seed=a.seed,
        raise_on_exception=False,
    )
    search_s = time.monotonic() - t0
    # the best on the selection steps; a tie goes to the shorter words
    best = max(range(len(result.candidates)), key=lambda i: (round(result.val_aggregate_scores[i], 6), -total_chars(result.candidates[i])))
    cand = result.candidates[best]
    diff = {k: v for k, v in cand.items() if base[k] != v}
    print(f"search done in {search_s:.0f} s: {len(result.candidates)} candidates, best #{best} at {result.val_aggregate_scores[best]:.3f} vs seed {result.val_aggregate_scores[0]:.3f} on the selection steps; changes {sorted(diff)}", flush=True)

    rep = report_on(decider, diff, {i.id for i in select}, ledger, a.width, a.repeat) if diff else {}
    both = paired([], [])
    if diff:
        doc = run_eval(decider, None, {"gepa": diff}, split="val", width=a.width, repeat=a.repeat, ledger=ledger)
        both = paired(doc["variants"][0]["rows"], doc["variants"][-1]["rows"])
    # Beyond noise: the paired interval clears zero, and the gain clears what asking today's words twice moves (about 0.024 for Haiku).
    beats = bool(diff) and both["d_score_ci"][0] > 0 and both["d_score"] > a.noise
    saved = False
    if a.save and beats:
        run_eval(decider, None, {"gepa": diff}, split="val", width=a.width, repeat=a.repeat, save="gepa")
        saved = True
    doc = {
        "decider": decider_id,
        "reflection": a.reflection,
        "budget": a.budget,
        "minibatch": a.minibatch,
        "metric_calls": result.total_metric_calls,
        "full_val_evals": result.num_full_val_evals,
        "train": len(train),
        "select": len(select),
        "val": len(val),
        "candidates": [{"score": s, "chars": total_chars(c), "parents": p, "changed": sorted(k for k in c if c[k] != base[k])} for c, s, p in zip(result.candidates, result.val_aggregate_scores, result.parents)],
        "best": best,
        "chars": {"before": total_chars(base), "after": total_chars(cand)},
        "texts": {k: {"before": base[k], "after": v} for k, v in diff.items()},
        "val": rep,
        "val_both_paired": both,
        "beats_beyond_noise": beats,
        "saved": saved,
        "decider_calls": ledger.calls,
        "cached": ledger.cached,
        "cost": {
            "reflection_usd": round(lm.total_cost, 4),
            "reflection_tokens": {"in": lm.total_tokens_in, "out": lm.total_tokens_out},
            "decider_usd": round(ledger.calls * a.call_price, 4),
        },
        "wall_s": {"search": round(search_s), "total": round(time.monotonic() - t0)},
    }
    (out / "report.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("chars", "val_both_paired", "beats_beyond_noise", "saved", "decider_calls", "cost", "wall_s")}, indent=1))
    for name, r in rep.items():
        print(f"\n{name} val:\n{r['table']}\npaired gepa - current: {r['paired']}\n  not selected on: {r['paired_not_selected_on']}")
    print(f"\nreport in {out / 'report.json'}")


if __name__ == "__main__":
    main()
