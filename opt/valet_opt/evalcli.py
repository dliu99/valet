"""brain/eval.ts as a function: one node process per batch, its --json document back (interface at the top of eval.ts)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HAND = ROOT / "runs/eval/steps.jsonl"
AUTO = ROOT / "runs/eval/auto.jsonl"
# The runs dir eval reads words, thresholds and frames from (valet-opt --runs); the labelled sets stay the ones above.
RUNS = ROOT / "runs"


@dataclass(frozen=True)
class Decider:
    kind: str
    chat: str | None = None

    def args(self) -> list[str]:
        return ["--decider", self.kind, *(["--chat", self.chat] if self.chat else [])]


@dataclass
class Item:
    """One labelled step: what the reflection LM is shown about it."""

    id: str
    run: int
    set: str
    split: str
    state: dict
    accepted: list[str]
    reason: str
    ambiguous: bool
    frame: str


def split_of(run: int) -> str:
    return "val" if hashlib.sha256(str(run).encode()).digest()[0] % 3 == 0 else "train"


def read_items(sets: dict[str, Path] | None = None) -> list[Item]:
    out = []
    for name, file in (sets or {"hand": HAND, "auto": AUTO}).items():
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(Item(d["id"], d["run"], name, split_of(d["run"]), d["state"], d["accepted"], d["reason"], d["ambiguous"], str(ROOT / "runs/frames" / f"{d['frame']['sha256']}.jpg")))
    return out


def current_texts(decider_id: str) -> dict[str, str]:
    """Every prompt target and the text this decider reads for it now."""
    js = (
        'import {currentTexts, readPrompts} from "./brain/prompts.ts"; import {SKILLS} from "./brain/skills.ts";'
        f"console.log(JSON.stringify(currentTexts(SKILLS, readPrompts({json.dumps(str(RUNS))}, {json.dumps(decider_id)}))))"
    )
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def amount_levels() -> dict[str, dict]:
    js = 'import {SKILLS} from "./brain/skills.ts"; console.log(JSON.stringify(Object.fromEntries(SKILLS.filter(k=>k.amount).map(k=>[k.name,{levels:k.amount.levels,unit:k.amount.unit}]))))'
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


@dataclass
class Ledger:
    """Decider calls made and answers read from the cache, over every eval this process ran."""

    calls: int = 0
    cached: int = 0
    evals: int = 0
    seconds: float = 0.0
    log: list[dict] = field(default_factory=list)


def run_eval(decider: Decider, ids: list[str] | None, variants: dict[str, dict[str, str]], *, sets: str | None = None, split: str = "all", width: int = 8, repeat: int = 1, save: str | None = None, ledger: Ledger | None = None) -> dict:
    """Runs eval.ts --json over `ids` (all when None) with these variants; returns its document."""
    import time

    sets = sets or f"{HAND},{AUTO}"
    cmd = ["node", "brain/eval.ts", "--json", *decider.args(), "--set", sets, "--split", split, "--width", str(width), "--repeat", str(repeat), "--runs", str(RUNS)]
    tmp = None
    if ids is not None:
        cmd += ["--only", ",".join(ids)]
    if variants:
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(variants, tmp)
        tmp.close()
        cmd += ["--variants", tmp.name]
    if save:
        cmd += ["--save", save]
    t0 = time.monotonic()
    # to a file: node exits before a large document has drained into a pipe
    with tempfile.TemporaryFile("w+") as out:
        p = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.PIPE, text=True, env=os.environ)
        out.seek(0)
        stdout = out.read()
    if tmp:
        os.unlink(tmp.name)
    if p.returncode != 0:
        raise RuntimeError(f"eval failed ({p.returncode}): {p.stderr[-2000:]}")
    # eval.ts keeps its own copy of the scored rows; ours are in the optimizer's run dir.
    m = re.search(r"scored rows in (\S+?\.json)", p.stderr)
    if m and not save:
        Path(ROOT / m.group(1)).unlink(missing_ok=True)
    doc = json.loads(stdout)
    if ledger is not None:
        ledger.evals += 1
        ledger.seconds += time.monotonic() - t0
        for v in doc["variants"]:
            ledger.calls += v["calls"]
            ledger.cached += v["cached"]
    doc["stderr"] = p.stderr
    return doc


# acted right 1, unsure 0.3, acted wrong 0
def item_score(row: dict) -> float:
    if not row["acted"]:
        return 0.3
    return 1.0 if row["right"] else 0.0


def bootstrap(rows: list[dict], stat, resamples: int = 2000, seed: int = 90) -> tuple[float, float]:
    """5th and 95th percentile of `stat` over resamples of whole runs, as eval.ts does."""
    by_run: dict[int, list[dict]] = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append(r)
    runs = list(by_run.values())
    rnd = random.Random(seed)
    out = []
    for _ in range(resamples):
        pick = [r for _ in runs for r in rnd.choice(runs)]
        out.append(stat(pick))
    out.sort()
    return round(out[int(0.05 * len(out))], 4), round(out[min(len(out) - 1, int(0.95 * len(out)))], 4)


def paired(base: list[dict], new: list[dict]) -> dict:
    """The new words against the old on the same steps: mean differences with 90% intervals over runs."""
    by_id = {(r["id"], r["pass"]): r for r in base}
    pairs = [{"run": r["run"], "d_score": item_score(r) - item_score(by_id[(r["id"], r["pass"])]), "d_top1": int(r["right"]) - int(by_id[(r["id"], r["pass"])]["right"])} for r in new if (r["id"], r["pass"]) in by_id]

    def mean(rs, k):
        return sum(r[k] for r in rs) / len(rs) if rs else 0.0

    return {
        "n": len(pairs),
        "d_score": round(mean(pairs, "d_score"), 4),
        "d_score_ci": bootstrap(pairs, lambda rs: mean(rs, "d_score")),
        "d_top1": round(mean(pairs, "d_top1"), 4),
        "d_top1_ci": bootstrap(pairs, lambda rs: mean(rs, "d_top1")),
    }
