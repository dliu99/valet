"""An ASPIRE actor on the real arm: a Claude coding agent writes a program for a task in words, runs it on the arm,
reads the trace (every primitive call, and the wrist frame after it), patches the program, and repeats until it
works; then it submits the program and the lessons worth keeping as skill notes.

    PYTHONPATH=experiments/aspire/src .venv/bin/python -m aspire.real_agent \\
        --task "Pick up OBJECT, lift it about 5 cm, hold it 2 s, and set it back down upright where it stood." \\
        --object "the white bottle" [--tool-calls 16]

Each run_program is one attempt on the real arm, one at a time. The agent is told to leave the scene as it found it;
when something falls over or out of reach it calls request_reset, which ends the session for a person to reset.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import ledger

HERE = Path(__file__).resolve().parents[2]
REPO = HERE.parents[1]
MODEL = os.environ.get("ASPIRE_ACTOR_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("ASPIRE_ACTOR_EFFORT", "medium")
MAX_IMAGES = 6

TOOLS = [
    {
        "name": "run_program",
        "description": "Run a program (Python source defining run(robot)) once on the real arm. Returns the run id, how it "
                       "ended, its log lines and the trace of primitive calls. A run takes up to a few minutes.",
        "input_schema": {"type": "object", "properties": {"code": {"type": "string", "description": "The whole program."}}, "required": ["code"]},
    },
    {
        "name": "view_keyframes",
        "description": "Show wrist-camera frames of a run: the frame after the given call numbers (0 is the start; localize "
                       "frames have the box drawn). At most 6 images.",
        "input_schema": {"type": "object", "properties": {"run_id": {"type": "string"}, "calls": {"type": "array", "items": {"type": "integer"}}}, "required": ["run_id", "calls"]},
    },
    {
        "name": "request_reset",
        "description": "Stop: the scene needs a person (the object fell over, rolled out of reach, or is held and stuck). "
                       "Say what to put back where. Ends the session; it continues after the reset with your notes.",
        "input_schema": {"type": "object", "properties": {"what": {"type": "string"}, "code": {"type": "string", "description": "Your best program so far."}, "notes": {"type": "string"}}, "required": ["what", "code", "notes"]},
    },
    {
        "name": "submit",
        "description": "Hand in the final program when it does the task. Ends the session.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The whole program."},
                "notes": {"type": "string", "description": "What failed along the way, what fixed it, and how you know."},
                "skills": {"type": "array", "items": {"type": "string"},
                           "description": "Lessons another program on this arm should reuse, each as a short note: the failure it prevents, when it applies, the fix."},
            },
            "required": ["code", "notes", "skills"],
        },
    },
]


def system(task: str) -> str:
    api = (HERE / "api_real.md").read_text()
    skills = "\n\n".join(p.read_text() for p in sorted((HERE / "skills").glob("*.md")))
    return f"""You are a robotics programmer. You write a Python program that makes a real SO-101 arm do this task:

<task>
{task}
</task>

You use only the primitive API below, and you improve the program by running it on the arm and reading what it left: \
every primitive call's inputs, outputs and status, and the wrist-camera frame after each call.

<api>
{api}
</api>

Skills that earlier programs (on this arm's simulator) found and verified; use what applies:
<skills>
{skills}
</skills>

How to work:
- The arm is real: every run moves it and can knock things over. Leave the scene as you found it. Think about \
reachability (can_reach), and about what the jaws will hit on the way down.
- Decide the approach yourself (from above, from the side, at what height), from measurements and the pictures.
- When a run fails, find the call where it went wrong from the trace and the frames before you change code, and say \
what you found. Change one thing at a time where you can.
- Never hardcode a position read from a trace: the object will be somewhere else next time. Measure it each run.
- If the scene needs a person (the object fell over, or is out of reach), call request_reset.
- When the program does the task, submit it with the lessons worth keeping."""


def render(run_id: str, out: Path, ended: str) -> str:
    lines = [f"run id {run_id}: {ended}"]
    for raw in (out / "trace.jsonl").read_text().splitlines() if (out / "trace.jsonl").exists() else []:
        d = json.loads(raw)
        if "log" in d:
            lines.append(f"    log: {d['log']}")
            continue
        o = d["out"] if isinstance(d.get("out"), dict) else {}
        if d["call"] == "localize":
            lines.append(f"{d['n']:>3} localize {d['in']['text']!r}: found {o.get('found')} bbox {o.get('bbox')} conf {o.get('confidence')} table_xy {o.get('table_xy')}")
        elif d["call"] == "move_to_pose":
            lines.append(f"{d['n']:>3} move_to_pose {d['in']['xyz']} pitch {d['in']['pitch_deg']} roll {d['in']['roll_deg']}: {o.get('status')} at {o.get('grasp_point')} pitch {o.get('pitch_deg')} err {o.get('error_m')}{' ' + str(o.get('why')) if o.get('why') else ''}")
        elif d["call"] == "set_gripper":
            lines.append(f"{d['n']:>3} set_gripper {d['in']['pct']}: {o.get('status')} gripper {o.get('gripper')} amps {o.get('amps')}")
        else:
            lines.append(f"{d['n']:>3} {d['call']}: {json.dumps(o)[:200]}")
    return "\n".join(lines)


class Actor:
    def __init__(self, task: str, obj: str, target: str | None, work: Path, tool_calls: int, history: str = ""):
        self.task, self.obj, self.target, self.work, self.tool_calls, self.history = task, obj, target, work, tool_calls, history
        self.runs: dict[str, Path] = {}
        work.mkdir(parents=True, exist_ok=True)

    def run_program(self, code: str) -> str:
        run_id = f"run{len(self.runs) + 1}"
        out = self.work / run_id
        out.mkdir(parents=True, exist_ok=True)
        (out / "program.py").write_text(code)
        self.runs[run_id] = out
        cmd = [sys.executable, "-m", "aspire.run_real", str(out / "program.py"), "--backend", "h2o", "--object", self.obj, "--out", str(out)]
        if self.target:
            cmd += ["--target", self.target]
        env = {**os.environ, "PYTHONPATH": str(HERE / "src")}
        print(f"  [{run_id}] running on the arm...", flush=True)
        try:
            p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=420)
            ended = (p.stdout.strip().splitlines() or ["(no output)"])[-1] + (f"\n{p.stderr[-1500:]}" if p.returncode else "")
        except subprocess.TimeoutExpired:
            ended = "killed after 420 s"
        text = render(run_id, out, ended)
        print("\n".join("    " + l for l in text.splitlines()[-12:]), flush=True)
        return text

    def view(self, a: dict) -> list:
        out = self.runs.get(a["run_id"])
        if out is None:
            return [{"type": "text", "text": f"no run {a['run_id']}; runs: {list(self.runs)}"}]
        content = []
        for n in a["calls"][:MAX_IMAGES]:
            files = sorted(out.glob(f"c{int(n):02d}_*.jpg"))
            if not files:
                content.append({"type": "text", "text": f"call {n}: no frame"})
                continue
            content.append({"type": "text", "text": f"call {n} ({files[0].stem.split('_', 1)[1]}):"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(files[0].read_bytes()).decode()}})
        return content

    def session(self) -> dict:
        import anthropic

        client = anthropic.Anthropic(max_retries=4)
        intro = f"Task: {self.task}\nOBJECT = {self.obj!r}" + (f"\nTARGET = {self.target!r}" if self.target else "")
        if self.history:
            intro += f"\n\nFrom your earlier session on this task:\n{self.history}"
        messages = [{"role": "user", "content": [{"type": "text", "text": intro}, {"type": "text", "text": f"You have {self.tool_calls} tool calls, submit included."}]}]
        sys_prompt = system(self.task)
        used, end, log = 0, None, []
        t0 = time.time()
        while end is None and used <= self.tool_calls + 2:
            ledger.check(1.0)
            with client.messages.stream(model=MODEL, max_tokens=32000, system=sys_prompt, tools=TOOLS, messages=messages,
                                        cache_control={"type": "ephemeral"}, output_config={"effort": EFFORT}) as stream:
                r = stream.get_final_message()
            ledger.record_claude("real-actor", MODEL, r.usage)
            messages.append({"role": "assistant", "content": r.content})
            for b in r.content:
                if b.type == "text" and b.text.strip():
                    print(f"  agent: {b.text.strip()[:600]}", flush=True)
                    log.append(b.text)
            uses = [b for b in r.content if b.type == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Use run_program to try, and submit when it works."})
                continue
            results = []
            for b in uses:
                used += 1
                if b.name in ("submit", "request_reset"):
                    end = {"how": b.name, **b.input}
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Done."})
                    continue
                try:
                    content = self.run_program(b.input["code"]) if b.name == "run_program" else self.view(b.input)
                except Exception as e:
                    content, err = f"{type(e).__name__}: {e}", True
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": content})
            left = self.tool_calls - used
            if end is None and left <= 2:
                results.append({"type": "text", "text": f"{max(left, 0)} tool calls left: submit your best program, or request_reset."})
            messages.append({"role": "user", "content": results})
        end = end or {"how": "out of tool calls"}
        (self.work / "session.json").write_text(json.dumps({**end, "log": log, "runs": list(self.runs), "wall_s": round(time.time() - t0)}, indent=1, default=str))
        if end.get("code"):
            (self.work / "submitted.py").write_text(end["code"])
        return end


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--target", default=None)
    ap.add_argument("--tool-calls", type=int, default=16)
    ap.add_argument("--history", type=Path, default=None, help="a session.json to continue from (after a reset)")
    a = ap.parse_args()
    for line in (REPO / ".env").read_text().splitlines() if (REPO / ".env").exists() else (Path.home() / "projects/valet/.env").read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() and v and k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip().strip('"')
    history = ""
    if a.history:
        h = json.loads(a.history.read_text())
        history = f"It ended with {h.get('how')}: {h.get('what') or ''}\nNotes: {h.get('notes', '')}\nYour program then:\n{h.get('code', '')}"
    work = REPO / "runs" / "aspire-agent" / time.strftime("%Y%m%d-%H%M%S")
    end = Actor(a.task, a.object, a.target, work, a.tool_calls, history).session()
    print(f"\nsession ended: {end.get('how')}; {end.get('what') or ''}\nnotes: {end.get('notes', '')}\nskills: {json.dumps(end.get('skills', []), indent=1)}\nin {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
