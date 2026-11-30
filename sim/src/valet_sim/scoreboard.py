"""One score for every approach: success on the benchmark seeds, per task and arm-errors condition, and what it cost.

Each experiment appends one JSON line per episode to `experiments/<name>/results/episodes.jsonl` with `record()`.
`python -m valet_sim.scoreboard <worktree or results dir> ...` prints one row per (experiment, config, task, errors)
and flags configs that lean on a slow model: more than `SLOW_CALLS_PER_EPISODE` calls to Claude (or any model slower
than about a second) per episode. `gap` is the success lost when the arm's errors are on (valet_sim.tasks.arm_errors).
Rows from before the suite count as the box task with errors off, and their `placed` as success."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .tasks import DEV_SEEDS, HELDOUT_SEEDS

SLOW_CALLS_PER_EPISODE = 5
# Episodes that ended for a reason outside the policy (model quota, Ctrl-C, a crash): not results, rerun them.
NOT_A_RESULT = {"quota", "interrupted", "error"}


@dataclass(frozen=True)
class Episode:
    experiment: str
    config: str
    seed: int
    placed: bool
    lifted: bool
    seconds: float
    slow_calls: int
    fast_calls: int
    usd: float
    calls: dict[str, int] = field(default_factory=dict)
    task: str = "box"
    errors: str = "off"
    success: bool | None = None
    progress: float | None = None
    steps: int = 0

    @property
    def won(self) -> bool:
        return self.placed if self.success is None else self.success


def record(path: Path, episode: Episode) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(asdict(episode)) + "\n")


def load(roots: list[Path]) -> list[Episode]:
    files = [f for r in roots for f in ([r] if r.is_file() else r.rglob("episodes.jsonl")) if ".venv" not in f.parts]
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("exit") not in NOT_A_RESULT]
    return [Episode(**{k: v for k, v in r.items() if k in Episode.__dataclass_fields__}) for r in rows]


def table(episodes: list[Episode], seeds: tuple[int, ...] = HELDOUT_SEEDS) -> list[dict]:
    groups: dict[tuple[str, str, str, str], dict[int, Episode]] = {}
    for e in episodes:
        if e.seed in seeds:
            groups.setdefault((e.experiment, e.config, e.task, e.errors), {})[e.seed] = e
    out = []
    for (experiment, config, task, errors), by_seed in groups.items():
        eps = list(by_seed.values())
        slow = statistics.median(e.slow_calls for e in eps)
        progress = [e.progress if e.progress is not None else float(e.won) for e in eps]
        out.append({"experiment": experiment, "config": config, "task": task, "errors": errors, "seeds": len(eps),
                    "success": sum(e.won for e in eps), "lifted": sum(e.lifted for e in eps),
                    "progress": round(statistics.mean(progress), 2), "steps": statistics.median(e.steps for e in eps),
                    "median_s": round(statistics.median(e.seconds for e in eps)), "slow_calls": slow,
                    "fast_calls": statistics.median(e.fast_calls for e in eps),
                    "usd": round(statistics.mean(e.usd for e in eps), 3), "scalable": slow <= SLOW_CALLS_PER_EPISODE, "gap": ""})
    rate = {(r["experiment"], r["config"], r["task"], r["errors"]): r["success"] / r["seeds"] for r in out}
    for r in out:
        clean = rate.get((r["experiment"], r["config"], r["task"], "off"))
        if r["errors"] == "on" and clean is not None:
            r["gap"] = f"{(clean - r['success'] / r['seeds']) * 100:+.0f}%"
    return sorted(out, key=lambda r: (r["experiment"], r["config"], r["task"], r["errors"]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m valet_sim.scoreboard", description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--dev", action="store_true", help="score the dev seeds (100-119) instead of the held-out ones (0-19)")
    a = p.parse_args(argv)
    rows = table(load(a.roots), DEV_SEEDS if a.dev else HELDOUT_SEEDS)
    head = ("experiment", "config", "task", "errors", "seeds", "success", "lifted", "progress", "steps", "median_s",
            "slow_calls", "fast_calls", "usd", "scalable", "gap")
    widths = [max(len(h), *(len(str(r[h])) for r in rows)) if rows else len(h) for h in head]
    for line in [head, *([r[h] for h in head] for r in rows)]:
        print("  ".join(str(v).ljust(w) for v, w in zip(line, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
