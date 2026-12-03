"""The arm's own MuJoCo model (Menagerie's SO-101, `SO101/mujoco`): its links, jaws and wrist camera mount, posed at a
joint reading. The desk guard (clearance.py) reads how low each part comes from it, and the camera's rays (locate.py)
start from its wrist camera. Nothing is simulated: only its kinematics are run."""

from __future__ import annotations

from pathlib import Path

ARM_XML = Path(__file__).resolve().parents[3] / "SO101" / "mujoco" / "so101.xml"
WRIST_CAMERA = "wrist_cam"


def build():
    import mujoco

    return mujoco.MjModel.from_xml_path(str(ARM_XML))
