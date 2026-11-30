from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from .app import open_fake, open_sim, open_so101
from .check import run_check
from .server import make_server
from .settings import load


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="valet-armd", description="The SO-101 arm server: the only process on the servo bus.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, about in (("serve", "serve the HTTP API"), ("check", "the pre-run check")):
        s = sub.add_parser(name, help=about)
        s.add_argument("--fake", action="store_true", help="a kinematic fake arm and box: no LeRobot, no serial port")
        s.add_argument("--config", type=Path, help="default: ./valet.toml when it exists")
        s.add_argument("--sim", action="store_true", help="valet_sim's MuJoCo benchmark scene: no LeRobot, no serial port")
        s.add_argument("--seed", type=int, default=0, help="with --sim: the benchmark episode to start in (POST /sim/reset changes it)")
        s.add_argument("--realtime", action="store_true", help="with --sim: physics keep pace with the wall clock instead of running as fast as the CPU allows")
        s.add_argument("--task", default="box", help="with --sim: the suite task to start in (valet_sim.tasks; POST /sim/reset changes it)")
        s.add_argument("--errors", action="store_true", help="with --sim: start with the arm's realistic errors on (valet_sim.tasks.arm_errors)")
        s.add_argument("--allow-motion", action="store_true", help="with --fake or --sim only: let motions run without editing valet.toml")
        s.add_argument("--port", type=int, help="listen on this port instead of [armd] url's")
    a = p.parse_args(argv)
    config = a.config or (Path("valet.toml") if Path("valet.toml").is_file() else None)
    settings = load(config)
    if a.allow_motion:
        if not (a.fake or a.sim):
            p.error("--allow-motion is for --fake and --sim; for the arm, set allow_motion in valet.toml")
        settings = replace(settings, allow_motion=True)
    if (a.realtime or a.seed or a.task != "box" or a.errors) and not a.sim:
        p.error("--seed, --task, --errors and --realtime are for --sim")

    def open_app():
        if a.sim:
            app = open_sim(settings, a.seed, a.realtime)
            if a.task != "box" or a.errors:
                app.sim_reset(a.seed, a.task, a.errors)
            return app
        return open_fake(settings) if a.fake else open_so101(settings)

    if a.cmd == "check":
        return 0 if run_check(open_app) else 1

    app = open_app()
    host, port = settings.listen
    port = a.port or port
    server = make_server(app, host, port)
    print(f"armd ({app.kind}) on http://{host}:{port}, allow_motion={settings.allow_motion}, config {config or 'defaults'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
