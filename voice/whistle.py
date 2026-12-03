"""Whistle (huggingface.co/Cactus-Compute/whistle, 17 MB) turning speech into text for the valet app, as a worker.

The app server starts it and talks JSON lines. In: {"id", "pcm", "language"?} with pcm the base64 of 16 kHz mono
float32 samples. Out: {"id", "text", "ms"} or {"id", "error"}. The first line out is {"ready": true, "load_ms"} once
the model has loaded, or {"error"} if it could not. The weights download to ~/.cache/cactus on the first start.
"""

import base64
import json
import os
import sys
import time

# cactus-compute sends usage counts home unless told not to.
os.environ.setdefault("CACTUS_TELEMETRY", "0")


def main() -> int:
    # The protocol gets its own copy of stdout; anything the runtime prints (download progress, notices) goes to stderr.
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def say(message: dict) -> None:
        out.write(json.dumps(message) + "\n")

    t0 = time.perf_counter()
    try:
        from cactus import Whistle

        whistle = Whistle()
    except Exception as e:  # noqa: BLE001 - the server shows why the microphone is off
        say({"error": f"Whistle did not load: {e}"})
        return 1
    say({"ready": True, "load_ms": round((time.perf_counter() - t0) * 1000)})

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            ask = json.loads(line)
            pcm = base64.b64decode(ask["pcm"])
        except (ValueError, KeyError, TypeError) as e:
            say({"id": None, "error": f"bad request: {e}"})
            continue
        t1 = time.perf_counter()
        try:
            heard = whistle.transcribe(pcm, language=ask.get("language") or "en")
            say({"id": ask.get("id"), "text": heard.get("text", "").strip(), "ms": round((time.perf_counter() - t1) * 1000)})
        except Exception as e:  # noqa: BLE001 - one bad clip should not end the worker
            say({"id": ask.get("id"), "error": str(e)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
