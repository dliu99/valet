"""GEPA over the words a decider reads: a candidate is {prompt target: text}, scored by brain/eval.ts."""

from __future__ import annotations

import json
import random
from typing import Any

from gepa import EvaluationBatch
from gepa.image import Image

from .evalcli import Decider, Item, Ledger, item_score, run_eval

MAX_TEXT = 400  # what eval --save accepts
PER_100_CHARS = 0.05  # score taken off each step per 100 characters over today's total
RECORDS = 8  # steps shown to the reflection LM per component
ENDS = ("done", "stuck")


def total_chars(candidate: dict[str, str]) -> int:
    return sum(len(t) for t in candidate.values())


class WordsAdapter:
    def __init__(self, decider: Decider, base: dict[str, str], levels: dict[str, dict], ledger: Ledger, width: int = 8, seed: int = 0, images: bool = True):
        self.decider = decider
        self.base = base
        self.base_chars = total_chars(base)
        self.levels = levels
        self.ledger = ledger
        self.width = width
        self.rng = random.Random(seed)
        self.images = images
        self.propose_new_texts = None  # GEPA's own reflective proposer

    def length_penalty(self, candidate: dict[str, str]) -> float:
        return PER_100_CHARS * max(0, total_chars(candidate) - self.base_chars) / 100

    def evaluate(self, batch: list[Item], candidate: dict[str, str], capture_traces: bool = False) -> EvaluationBatch:
        bad = [k for k, v in candidate.items() if not v.strip() or len(v) > MAX_TEXT]
        if bad:
            note = f"invalid: {', '.join(bad)} must be 1 to {MAX_TEXT} characters"
            return EvaluationBatch(outputs=[None] * len(batch), scores=[0.0] * len(batch), trajectories=[{"item": i, "row": None, "error": note} for i in batch] if capture_traces else None)
        diff = {k: v for k, v in candidate.items() if self.base.get(k) != v}
        doc = run_eval(self.decider, [i.id for i in batch], {"cand": diff} if diff else {}, width=self.width, ledger=self.ledger)
        rows = {r["id"]: r for r in doc["variants"][-1]["rows"]}
        pen = self.length_penalty(candidate)
        scores, outputs, trajs = [], [], []
        for i in batch:
            r = rows.get(i.id)
            scores.append(item_score(r) - pen if r else 0.0)
            outputs.append(r)
            trajs.append({"item": i, "row": r, "error": None if r else "no accepted choice on offer"})
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajs if capture_traces else None)

    def _record(self, comp: str, item: Item, row: dict) -> dict:
        s = item.state
        facts = ", ".join(f"{k}={v}" for k, v in s["facts"].items())
        recent = "; ".join(f"{x['skill']}{' ' + str(x['amount']) if x.get('amount') is not None else ''} ({'ok' if x['ok'] else 'failed'}: {x['why'][:100]})" for x in s["recent"][-3:]) or "none"
        probs = ", ".join(f"{k} {v:.2f}" for k, v in sorted(row["probabilities"].items(), key=lambda kv: -kv[1])[:4])
        verdict = "the only skill on offer" if row.get("only") else ("acted" if row["acted"] else "unsure, ran nothing")
        inputs: dict[str, Any] = {
            **({"wrist picture": Image(path=item.frame)} if self.images else {}),
            "goal": s["goal"],
            "phase": row["phase"],
            "facts": facts,
            "recent steps": recent,
            "offered skills": ", ".join(row["offered"]),
        }
        out: dict[str, Any] = {"picked": row["choice"], "probabilities": probs, "director": verdict}
        right = "right" if row["right"] else "WRONG"
        feedback = f"{right}: wanted {' or '.join(row['wanted']) or '-'}, picked {row['choice']}. Operator's reason: {item.reason}{' (an ambiguous step)' if item.ambiguous else ''}"
        if comp.endswith(".amount"):
            skill = comp.removesuffix(".amount")
            lv = self.levels[skill]
            inputs["amount levels"] = f"{', '.join(str(v) for v in lv['levels'])} {lv['unit']} (an answer can only be one of these levels, whatever the words say)"
            a = row["amounts"].get(skill)
            if a:
                out["amount"] = f"score {a['score']:.2f} = {a['value']} {a['unit']}"
        return {"Inputs": inputs, "Generated Outputs": out, "Feedback": feedback}

    def make_reflective_dataset(self, candidate: dict[str, str], eval_batch: EvaluationBatch, components_to_update: list[str]) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        trajs = [t for t in eval_batch.trajectories or [] if t["row"]]
        for comp in components_to_update:
            skill = comp.removesuffix(".amount")
            if comp == "choice":
                mine = trajs
            else:
                mine = [t for t in trajs if skill in t["row"]["wanted"] or t["row"]["choice"] == skill]
            # wrong ones first: they carry the signal
            mine = sorted(mine, key=lambda t: t["row"]["right"])[:RECORDS]
            out[comp] = [self._record(comp, t["item"], t["row"]) for t in mine]
        return out


def implicated(trajectories: list[dict], candidate: dict[str, str]) -> dict[str, float]:
    """How much each component had to do with the steps that went wrong."""
    w: dict[str, float] = {}
    for t in trajectories:
        r = t["row"]
        if not r or (r["right"] and r["acted"]):
            continue
        names = {*r["wanted"], r["choice"]} - set(ENDS)
        for n in names:
            if n in candidate:
                w[n] = w.get(n, 0) + 1
            if f"{n}.amount" in candidate:
                w[f"{n}.amount"] = w.get(f"{n}.amount", 0) + 0.15
        w["choice"] = w.get("choice", 0) + 0.3
    return w


class ErrorWeightedSelector:
    """Picks the component to rewrite at random, weighted by how often it was wanted or picked in the minibatch's misses."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, state, trajectories, subsample_scores, candidate_idx, candidate) -> list[str]:
        w = implicated(trajectories or [], candidate)
        if not w:
            return [self.rng.choice(sorted(candidate))]
        names = sorted(w)
        return [self.rng.choices(names, weights=[w[n] for n in names])[0]]


INTRO = "A vision decision model looks at a robot arm's wrist-camera picture, together with the arm's facts and recent steps, and picks the arm's next skill from a list. Each skill on the list is shown with a short description."

SKILL = INTRO + """ You are rewriting the description of the skill `{name}`. Its current text:
```
<curr_param>
```

Below are recent decisions in which `{name}` was the right next step, or was picked: the wrist picture, what the model picked with its probabilities, and what a careful operator wanted and why.
```
<side_info>
```

Write a new description of `{name}` that makes the model pick it exactly when it is right, and not otherwise.
- The target is one or two short sentences: what the skill does in a few words, and what is visible in the wrist picture when it is the right next step. Under about 150 characters; shorter is better, since every description is read on every decision.
- The facts reach the model separately: do not restate them. Do not refer to these examples, step ids or probabilities.
Return only the new description, inside ``` blocks."""

CHOICE = INTRO + """ You are rewriting the question that asks for the next skill. It may name the request's fields `goal`, `images.wrist`, `facts` and `recent_steps`. Its current text:
```
<curr_param>
```

Below are recent decisions: the wrist picture, what the model picked with its probabilities, and what a careful operator wanted and why.
```
<side_info>
```

Write a new question that leads the model to the operator's choice. One or two short sentences, under about 250 characters; shorter is better. Say how to weigh the picture against the facts if the examples show that matters. Do not refer to these examples, step ids or probabilities.
Return only the new question, inside ``` blocks."""

AMOUNT = INTRO + """ Some skills also ask how far. You are rewriting the how-far question for `{name}`. Its answer is a score read between fixed levels ({levels}), so it can never land outside them, whatever the words say. Its current text:
```
<curr_param>
```

Below are recent decisions involving `{name}`: the wrist picture, the model's pick and its amount, and what a careful operator wanted and why.
```
<side_info>
```

Write a new how-far question: one short sentence, under about 120 characters, about what in the wrist picture sets the distance. Do not refer to these examples or step ids.
Return only the new question, inside ``` blocks."""


def templates(candidate: dict[str, str], levels: dict[str, dict]) -> dict[str, str]:
    out = {}
    for comp in candidate:
        if comp == "choice":
            out[comp] = CHOICE
        elif comp.endswith(".amount"):
            name = comp.removesuffix(".amount")
            lv = levels[name]
            out[comp] = AMOUNT.replace("{name}", name).replace("{levels}", f"{', '.join(str(v) for v in lv['levels'])} {lv['unit']}")
        else:
            out[comp] = SKILL.replace("{name}", comp)
    return out


def dumps(x) -> str:
    return json.dumps(x, indent=1, default=lambda o: o.__dict__)
