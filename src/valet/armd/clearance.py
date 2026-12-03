"""How low the gripper, its jaws and the wrist camera come for a joint reading, from the arm's MuJoCo model. armd
refuses a move that would drive any of them into the desk. The jaw tips alone are not enough: after a half turn of
the wrist the camera hangs below the jaws (a flip set the camera down on the desk). Spoons taped to the jaws are not in the
model: the Mover adds their tips (motion.py).
"""

from __future__ import annotations

import numpy as np

from .kinematics import MOTORS

BODIES = {"wrist": "the wrist", "gripper": "the gripper", "camera_mount": "the wrist camera", "moving_jaw_so101_v1": "the moving jaw"}
# How close to the desk any part may come.
FLOOR_M = 0.003


class Clearance:
    def __init__(self, table_z: float):
        import mujoco

        from .armmodel import build

        self.mj = mujoco
        self.table_z = table_z
        self.model = build()
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in MOTORS]
        body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(self.model.nbody)]
        self.geoms: list[tuple[int, str, np.ndarray | None]] = []
        for g in range(self.model.ngeom):
            body = body_names[self.model.geom_bodyid[g]]
            if body not in BODIES:
                continue
            # A plain int: `x in (enum, ...)` compares enum == numpy int, which is always False (the boxes, spheres
            # and capsules on the jaws were left out).
            t = int(self.model.geom_type[g])
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[g]
                a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                verts = self.model.mesh_vert[a:a + n].copy()
                self.geoms.append((g, BODIES[body], verts))
            elif t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                self.geoms.append((g, BODIES[body], None))
        self._corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

    def lowest(self, q_deg: np.ndarray) -> tuple[float, str]:
        """How high above the desk the lowest point of the wrist, gripper, jaws and camera is, and which part it is."""
        m, d, mj = self.model, self.data, self.mj
        # The gripper's 0-100 is taken as degrees too: it spans the model's jaw range.
        d.qpos[self.qadr] = np.radians(np.asarray(q_deg, float)[: len(self.qadr)])
        mj.mj_kinematics(m, d)
        best, part = np.inf, ""
        for gid, name, verts in self.geoms:
            pos, rot, size = d.geom_xpos[gid], d.geom_xmat[gid].reshape(3, 3), m.geom_size[gid]
            t = int(m.geom_type[gid])
            if verts is not None:
                z = float(np.min(pos[2] + verts @ rot[2]))
            elif t == mj.mjtGeom.mjGEOM_BOX:
                z = float(np.min(pos[2] + (self._corners * size) @ rot[2]))
            elif t == mj.mjtGeom.mjGEOM_SPHERE:
                z = float(pos[2] - size[0])
            else:  # capsule or cylinder: the axis ends, less the radius
                z = float(pos[2] - abs(rot[2, 2]) * size[1] - size[0])
            if z < best:
                best, part = z, name
        return best - self.table_z, part
