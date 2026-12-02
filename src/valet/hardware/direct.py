"""The SO-101's servos on the Feetech bus, through LeRobot: what armd's guard reads and writes on the real arm.

Angles are LeRobot's degrees (zero at the middle of each joint's calibrated range). Servos keep holding their last
goal between writes.
"""

from __future__ import annotations

import time

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM = MOTORS[:5]
AMPS_PER_UNIT = 0.0065
PORT = "/dev/tty.usbmodem5B901520711"


class NotCalibrated(RuntimeError):
    pass


class Arm:
    def __init__(self, port: str = PORT, robot_id: str = "valet_follower"):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id))
        if not robot.calibration_fpath.is_file():
            raise NotCalibrated(f"no calibration file at {robot.calibration_fpath}: run lerobot-calibrate with --robot.id={robot_id}")
        # LeRobot's Robot disconnects its bus, torque off, when it is garbage collected.
        self.robot = robot
        self.bus = robot.bus
        self.bus.connect()
        cal = self.bus.read_calibration()
        # Half the calibrated travel, in degrees, less a margin: goals stay inside the hard stops.
        self.limit = {m: (cal[m].range_max - cal[m].range_min) / 2 * 360 / 4095 - 3.0 for m in ARM}

    def close(self) -> None:
        self.bus.disconnect(disable_torque=False)

    def _reconnect(self) -> None:
        try:
            self.bus.disconnect(disable_torque=False)
        except Exception:
            pass
        self.bus.connect()

    def _read(self, name: str, normalize: bool = True) -> dict:
        # The USB serial adapter can drop off and come back; the servos keep their goals meanwhile.
        try:
            return self.bus.sync_read(name, normalize=normalize)
        except (ConnectionError, OSError):
            self._reconnect()
            return self.bus.sync_read(name, normalize=normalize)

    def _write(self, name: str, values: dict) -> None:
        try:
            self.bus.sync_write(name, values)
        except (ConnectionError, OSError):
            self._reconnect()
            self.bus.sync_write(name, values)

    def q(self) -> np.ndarray:
        p = self._read("Present_Position")
        return np.array([p[m] for m in MOTORS], float)

    def amps(self) -> np.ndarray:
        c = self._read("Present_Current", normalize=False)
        return np.array([c[m] for m in MOTORS], float) * AMPS_PER_UNIT

    def voltage(self) -> np.ndarray:
        v = self._read("Present_Voltage", normalize=False)
        return np.array([v[m] for m in MOTORS], float) / 10.0

    def torque_enabled(self) -> bool:
        t = self._read("Torque_Enable", normalize=False)
        return all(t[m] for m in MOTORS)

    def hold(self) -> None:
        """Torque on with every goal at the present position, so nothing jumps."""
        q = self.q()
        self._write("Goal_Position", {m: float(v) for m, v in zip(MOTORS, q)})
        time.sleep(0.05)
        self.bus.enable_torque()

    def relax(self) -> None:
        self.bus.disable_torque()

    def write_goals(self, goals: dict[str, float]) -> None:
        self._write("Goal_Position", goals)
