"""The only code that writes servo goals or switches torque.

The servos stop short of their goals under the arm's weight: the elbow about 5° (the jaw tips 2-3 cm low) from 20 cm
out, measured. So after each move the Guard reads how far each of the shoulder, elbow and wrist stopped short, adds
that to what it sends from then on (`comp`), and sends the move's end again. `goal` stays the pose asked for: deltas,
the desk check and the lag stops all work on where the arm should be."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

import numpy as np

from .kinematics import ARM, MOTORS

ARM_JOINTS = len(ARM)
LAG_STOP_DEG = 14.0
TICK_S = 1 / 30
SETTLE_S = 0.3
# Which joints get the correction (shoulder_lift, elbow_flex, wrist_flex), how far it may go, and a shortfall beyond
# which a joint is held up by something rather than its weight (no correction then).
COMP_JOINTS = slice(1, 4)
COMP_MAX_DEG = 8.0
COMP_TRUST_DEG = 7.0
COMP_MIN_DEG = 0.4
COMP_ROUNDS = 2


class Servos(Protocol):
    limit: dict[str, float]

    def q(self) -> np.ndarray: ...
    def amps(self) -> np.ndarray: ...
    def voltage(self) -> np.ndarray: ...
    def write_goals(self, goals: dict[str, float]) -> None: ...
    def hold(self) -> None: ...
    def relax(self) -> None: ...
    def torque_enabled(self) -> bool: ...


class Clock(Protocol):
    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class RealClock:
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))


@dataclass(frozen=True)
class Reading:
    q: np.ndarray
    amps: np.ndarray


@dataclass(frozen=True)
class Followed:
    stopped: str | None
    stalled: Reading | None
    final: Reading


class Guard:
    def __init__(self, servos: Servos, clock: Clock | None = None, tick_s: float = TICK_S, settle_s: float = SETTLE_S):
        self.servos = servos
        self.clock = clock or RealClock()
        self.tick_s = tick_s
        self.settle_s = settle_s
        self.limit = dict(servos.limit)
        self.goal: np.ndarray | None = None
        # Added to the goals sent to the servos, so that they end where `goal` asks despite the arm's weight.
        self.comp = np.zeros(len(MOTORS))
        self.peak = np.zeros(len(MOTORS))
        self._bus = threading.RLock()
        self._interrupted: str | None = None

    @property
    def peak_amps(self) -> float:
        return float(np.max(self.peak[:ARM_JOINTS]))

    def read(self) -> Reading:
        with self._bus:
            return Reading(self.servos.q(), self.servos.amps())

    def torque(self) -> bool:
        with self._bus:
            return self.servos.torque_enabled()

    def voltage(self) -> np.ndarray:
        with self._bus:
            return self.servos.voltage()

    def hold(self) -> None:
        with self._bus:
            self._interrupted = None
            if self.goal is not None and self.servos.torque_enabled():
                return
            here = self.servos.q()
            self.servos.hold()
            self.goal = here
            self.comp[:] = 0.0

    def relax(self, reason: str = "relaxed") -> None:
        self._interrupted = reason
        with self._bus:
            self.servos.relax()
            self.goal = None
            self.comp[:] = 0.0

    def interrupt(self, reason: str) -> None:
        self._interrupted = reason

    def follow(self, path: Iterable[np.ndarray], stall: Callable[[Reading, np.ndarray], bool] | None = None,
               stop_on_lag: bool = False, lag_deg: float | None = None) -> Followed:
        """Writes each goal of `path` a tick apart, engaging the arm first if it is not. With `stop_on_lag`, a joint
        falling LAG_STOP_DEG behind its goal (the arm pressing on something) stops it and holds it there. With
        `lag_deg`, a gentler touch: a joint falling `lag_deg` further behind than it did at the start (when it already
        sagged under the load) stops it."""
        if self.goal is None:
            self.hold()
        last = self.read()
        baseline = np.abs(last.q - self.goal)[:ARM_JOINTS] if lag_deg is not None else None
        peak = np.abs(last.amps)
        stopped, stalled = None, None
        for goal in path:
            if self._interrupted:
                stopped = self._interrupted
                break
            t0 = self.clock.now()
            with self._bus:
                if self.goal is None:
                    stopped = self._interrupted or "relaxed"
                    break
                self.goal = np.asarray(goal, float).copy()
                self._send(self.goal)
            self.clock.sleep(self.tick_s - (self.clock.now() - t0))
            last = self.read()
            peak = np.maximum(peak, np.abs(last.amps))
            stopped = self._hold_if_lagging(last, lag_deg, baseline) if stop_on_lag or lag_deg is not None else None
            if stopped:
                break
            if stall and stall(last, goal):
                stalled = last
                break
        if stopped is None and stalled is None:
            self.clock.sleep(self.settle_s)
            last = self.read()
            peak = np.maximum(peak, np.abs(last.amps))
            stopped = self._hold_if_lagging(last, lag_deg, baseline) if stop_on_lag or lag_deg is not None else None
            for _ in range(COMP_ROUNDS):
                if stopped or not self._correct(last):
                    break
                self.clock.sleep(self.settle_s)
                last = self.read()
                peak = np.maximum(peak, np.abs(last.amps))
        self.peak = peak
        return Followed(stopped, stalled, last)

    def _send(self, goal: np.ndarray) -> None:
        lim = np.array([self.limit[m] for m in ARM])
        out = np.asarray(goal, float) + self.comp
        out[:ARM_JOINTS] = np.clip(out[:ARM_JOINTS], -lim, lim)
        self.servos.write_goals(dict(zip(MOTORS, map(float, out))))

    def _correct(self, r: Reading) -> bool:
        """Adds what the arm stopped short of its goal by to `comp` and sends the goal again; False when it is close
        enough, or held up by something."""
        with self._bus:
            if self.goal is None:
                return False
            short = (self.goal - r.q)[COMP_JOINTS]
            if np.max(np.abs(short)) < COMP_MIN_DEG or np.max(np.abs(short)) > COMP_TRUST_DEG:
                return False
            self.comp[COMP_JOINTS] = np.clip(self.comp[COMP_JOINTS] + short, -COMP_MAX_DEG, COMP_MAX_DEG)
            self._send(self.goal)
        return True

    def _hold_if_lagging(self, r: Reading, lag_deg: float | None = None, baseline: np.ndarray | None = None) -> str | None:
        with self._bus:
            if self.goal is None:
                return self._interrupted or "relaxed"
            lag = np.abs(r.q - self.goal)[:ARM_JOINTS]
            if baseline is not None:
                lag = lag - baseline
            if np.max(lag) <= (lag_deg if lag_deg is not None else LAG_STOP_DEG):
                return None
            i = int(np.argmax(lag))
            hold_here = self.goal.copy()
            hold_here[:ARM_JOINTS] = r.q[:ARM_JOINTS]
            # Held where it stopped, pressing no further: no correction on top.
            self.comp[:] = 0.0
            self.servos.write_goals(dict(zip(MOTORS, map(float, hold_here))))
            self.goal = hold_here
        return f"lag: {MOTORS[i]} lagged its goal by {lag[i]:.1f}°; holding where it stopped"
