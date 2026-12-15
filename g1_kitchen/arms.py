"""Arm IK for SONIC: solve the 14 arm joints so the palm sites reach world poses, given the
pelvis pose the robot has and the leg/waist angles the planner is asking for. SONIC's tracker
then follows the resulting joint reference like any other motion (encoder mode 0)."""
from __future__ import annotations

import mujoco
import numpy as np

from g1_kitchen.scene import g1_spec

ARM = {"left": slice(15, 22), "right": slice(22, 29)}  # joint indices (MuJoCo order, 0 = left hip pitch)
# A mid-range arm pose the IK leans toward (mirrored: roll, yaw and wrist roll/yaw flip sign).
# Without it each arm kept whatever branch it reached the box in, and in a squat the far arm
# reached with a folded elbow that then hit its 2.09 rad limit as the box came up.
_REST = np.array([-0.8, 0.1, 0.0, 1.0, 0.0, 0.3, 0.0])
REST = {"left": _REST, "right": _REST * np.array([1, -1, -1, 1, -1, 1, -1])}


class ArmIK:
    def __init__(self):
        self.m = g1_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.site = {s: self.m.site(f"{s}_palm").id for s in ARM}
        self.lo, self.hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]  # 29 hinge joints after the free joint

    def palm(self, qpos36, side):
        self.d.qpos[:] = qpos36
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site[side]].copy(), self.d.site_xmat[self.site[side]].reshape(3, 3).copy()

    def solve(self, qpos36, targets: dict, iters=40, rot_w=0.15, damp=0.05, roll_w=None, rest_w=0.05):
        """targets: side -> (pos (3,), R (3,3) or None). Returns qpos36 with arm joints solved and
        the worst position error (m). With ``roll_w``, ``rot_w`` holds only the palm normal (all a
        squeeze needs) and the rest of the orientation (where the fingers point) gets the weaker
        ``roll_w``: holding the full palm pose in a squat cost the right palm 15 cm of position."""
        q = np.array(qpos36, dtype=np.float64)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        err_max = 0.0
        for _ in range(iters):
            self.d.qpos[:] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            err_max = 0.0
            for side, (pos, R) in targets.items():
                sid = self.site[side]
                e = pos - self.d.site_xpos[sid]
                err_max = max(err_max, float(np.linalg.norm(e)))
                mujoco.mj_jacSite(self.m, self.d, jacp, jacr, sid)
                cols = np.arange(ARM[side].start, ARM[side].stop) + 6  # dof index = 6 + joint index
                J, E = jacp[:, cols], e
                if R is not None:
                    C = self.d.site_xmat[sid].reshape(3, 3)
                    er = 0.5 * sum(np.cross(C[:, k], R[:, k]) for k in range(3))
                    if roll_w is None:
                        J = np.vstack([J, rot_w * jacr[:, cols]])
                        E = np.concatenate([e, rot_w * er])
                    else:  # palm normal = site y
                        P = np.eye(3) - np.outer(C[:, 1], C[:, 1])
                        J = np.vstack([J, rot_w * P @ jacr[:, cols], roll_w * jacr[:, cols]])
                        E = np.concatenate([e, rot_w * np.cross(C[:, 1], R[:, 1]), roll_w * er])
                j = ARM[side]
                qa = q[7 + j.start : 7 + j.stop]
                dq = np.linalg.solve(J.T @ J + (damp**2 + rest_w**2) * np.eye(7), J.T @ E + rest_w**2 * (REST[side] - qa))
                q[7 + j.start : 7 + j.stop] = np.clip(q[7 + j.start : 7 + j.stop] + dq, self.lo[j], self.hi[j])
        return q, err_max


def grasp_frame(inward, fingers):
    """Rotation of a palm site whose normal (-y left / +y right in the wrist frame) points along
    ``inward`` and whose fingers (+x) point along ``fingers``. Returns (R_left, R_right) helpers."""
    f = fingers - inward * (fingers @ inward)
    f /= np.linalg.norm(f)
    return f, inward


def palm_R(side, inward, fingers):
    f, n = grasp_frame(np.asarray(inward, float) / np.linalg.norm(inward), np.asarray(fingers, float))
    y = -n if side == "left" else n  # left palm normal is -y
    z = np.cross(f, y)
    return np.column_stack([f, y, z])
