"""Runs an ASPIRE program (one that defines run(robot), see api.md) once on the real arm.

    PYTHONPATH=experiments/aspire/src .venv/bin/python -m aspire.run_real experiments/aspire/programs/benchmark_final.py \\
        --backend h2o [--object "the white box"] [--target "the blue square"]

armd must be running with allow_motion; valet.toml gives its URL and table_z. --object and --target replace the
program's "the white box" and "the blue square", and set OBJECT, TOP and TARGET for programs that read them. The arm parks afterwards; the trace goes to runs/aspire/<time>/.
"""

from __future__ import annotations

import argparse
import math
import time
import traceback
from pathlib import Path

from valet.armd.settings import load

from .real import EpisodeLimit, RealRobot, joint_limits

PARK = {"kind": "to", "pan_deg": 0, "reach_m": 0.16, "height_m": 0.14, "pitch_deg": 50, "roll_deg": -90}
# Every run starts here, jaws open, looking out over the desk.
START = {"kind": "to", "pan_deg": 0, "reach_m": 0.16, "height_m": 0.21, "pitch_deg": 43, "roll_deg": -90}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("program", type=Path)
    ap.add_argument("--backend", default="h2o", choices=["h2o", "jev", "claude"])
    ap.add_argument("--object", default=None)
    ap.add_argument("--top", default=None)
    ap.add_argument("--target", default=None)
    ap.add_argument("--config", type=Path, default=Path("valet.toml"))
    ap.add_argument("--out", type=Path, default=None, help="where the trace goes (default runs/aspire/<time>)")
    a = ap.parse_args()
    s = load(a.config if a.config.is_file() else None)
    source = a.program.read_text()
    if a.object:
        source = source.replace("the white box", a.object)
    if a.target:
        source = source.replace("the blue square", a.target)
    out = a.out or Path("runs/aspire") / time.strftime("%Y%m%d-%H%M%S")
    import json, urllib.request
    for motion in ({"kind": "to", "height_m": 0.14}, START, {"kind": "grip", "to": "open", "pct": 100}):
        urllib.request.urlopen(urllib.request.Request(s.url.rstrip("/") + "/act", json.dumps({"motion": motion}).encode(), {"Content-Type": "application/json"}), timeout=60).read()
    robot = RealRobot(s.url, s.table_z, a.backend, out, joint_limits())
    print(f"program {a.program.name}, localize by {a.backend}, armd {s.url}, table_z {s.table_z}; trace in {out}")
    t0 = time.monotonic()
    # Programs that read OBJECT, TOP and TARGET from their globals get them from the flags.
    ns: dict = {"__name__": "aspire_program", "math": math, **{k: v for k, v in (("OBJECT", a.object), ("TOP", a.top), ("TARGET", a.target)) if v}}
    status = "returned"
    try:
        exec(compile(source, str(a.program), "exec"), ns)
        ns["run"](robot)
    except EpisodeLimit as e:
        status = f"stopped at a limit: {e}"
    except Exception:
        status = "raised:\n" + traceback.format_exc()
    finally:
        robot.log(f"program {status} after {time.monotonic() - t0:.1f} s")
        robot._http("POST", "/act", {"motion": {**PARK}}, timeout=60)
        robot.close()
    print(f"program {status} after {time.monotonic() - t0:.1f} s; trace in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
