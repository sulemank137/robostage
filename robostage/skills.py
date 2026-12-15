"""Whole-body skills on top of SONIC: squat, two-hand box pick, carry, place.

Legs and balance stay with SONIC's planner (IDLE / SQUAT / SLOW_WALK modes); the arm part of
the reference comes from arm IK (arms.py) toward palm targets, rate-limited so the tracker gets a
smooth motion. While the hands work, ArmPD drives the arm joints instead of SONIC's soft arm PD.
The box is held by palm pressure and friction only: no weld, no attachment."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from robostage.arms import ArmIK, palm_R
from robostage.body import ARMS, Cmd, IDLE, SQUAT
from vlnce_eval.g1.planner import FRAME_RATE_HZ

ARM_RATE = 2.0  # rad/s cap on the arm reference
OPEN_M = 0.07  # palm clearance outside the box faces before and after the grip


class Grip:
    """Two-palm friction grip, the way a person carries a box with flat hands. The 29-DoF G1 has
    rubber hands without fingers, so each palm presses one side of the box with a commanded force
    (ArmPD turns it into joint torques, J^T F) and contact friction holds the box. Nothing attaches
    it: if the squeeze is too weak or the palms are not opposed, the box slips."""

    MIN_N = 5.0  # each palm must measure this much before the lift
    SQUEEZE_N = 12.0  # per palm; the 0.4 kg box needs ~1.3 N at friction 1.5, and 30 N twisted the 5 N m wrists
    RAMP_N_S = 60.0

    def __init__(self, model, data, box: str):
        self.m, self.d = model, data
        self.box = model.body(box).id
        self.mass = float(model.body_subtreemass[self.box])
        self.hand = {s: {model.body(f"g1/{s}_wrist_{j}_link").id for j in ("roll", "pitch", "yaw")}
                     for s in ("left", "right")}
        self.f, self.goal, self.forces = 0.0, 0.0, None

    def palm_forces(self):
        """Per hand, the contact force pressing the box's sides (along its y axis): a wrist that
        rests on the lid does not count."""
        f, out = np.zeros(6), {s: 0.0 for s in self.hand}
        side = self.d.xmat[self.box].reshape(3, 3)[:, 1]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for s, ids in self.hand.items():
                if (b1 == self.box and b2 in ids) or (b2 == self.box and b1 in ids):
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    out[s] += abs(f[0] * (c.frame[:3] @ side))
        return out

    def press(self, newtons):
        self.goal = newtons

    def update(self, pd, dt):
        """Ramp the squeeze toward its goal and hand ArmPD its size, plus half the box weight as
        an upward feed-forward per palm while squeezing."""
        self.f += float(np.clip(self.goal - self.f, -self.RAMP_N_S * dt, self.RAMP_N_S * dt))
        pd.squeeze, pd.carry = self.f, 9.81 * self.mass / 2 * min(self.f / self.SQUEEZE_N, 1.0)

    def close(self) -> bool:
        """True once both palms measure MIN_N on the box's sides."""
        self.forces = self.palm_forces()
        return min(self.forces.values()) >= self.MIN_N

    def open(self):
        self.goal = 0.0

    @property
    def closed(self):
        return self.goal > 0


class ArmPD:
    """Arm torques while the hands work. SONIC's arm PD (Kp 14-17 N m/rad, tuned for swinging arms)
    sags under a squeeze and lets the box slide. This is a stiffer PD on the same arm reference
    plus gravity compensation (qfrc_bias) plus each palm's commanded force through its Jacobian.
    Legs and waist stay on SONIC."""

    KP = np.array([80, 80, 80, 80, 40, 15, 15] * 2, float)
    KD = np.array([4, 4, 4, 3, 1.5, 0.8, 0.8] * 2, float)

    def __init__(self, body):
        m = body.model
        jids = [m.actuator(body.ca + i).trnid[0] for i in range(15, 29)]
        self.b, self.qa = body, np.array([m.jnt_qposadr[j] for j in jids])
        self.dof = np.array([m.jnt_dofadr[j] for j in jids])
        self.site = {s: m.site(f"g1/{s}_palm").id for s in ("left", "right")}
        self.squeeze, self.carry = 0.0, 0.0  # N per palm, along its normal / straight up (Grip sets them)
        self.jac = np.zeros((3, m.nv))

    def __call__(self):
        b, d = self.b, self.b.data
        if b.arms is None:
            return None  # SONIC's own arm swing
        tau = self.KP * (b.arms - d.qpos[self.qa]) - self.KD * d.qvel[self.dof] + d.qfrc_bias[self.dof]
        if self.squeeze or self.carry:  # every physics step, so it follows the palms while walking
            for k, (s, sign) in enumerate((("left", -1.0), ("right", 1.0))):  # palm normal -y / +y (scene.py)
                n = sign * d.site_xmat[self.site[s]].reshape(3, 3)[:, 1]
                f = self.squeeze * n + np.array([0.0, 0.0, self.carry])
                mujoco.mj_jacSite(b.model, d, self.jac, None, self.site[s])
                tau[7 * k:7 * k + 7] += self.jac[:, self.dof[7 * k:7 * k + 7]].T @ f
        return tau


def heading(body):
    x, y, yaw = body.xy_yaw
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x, y, body.qpos[2]]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Hands:
    def __init__(self, body, on_frame=None, grip_ctl: Grip | None = None):
        self.body, self.ik, self.on_frame, self.grip_ctl = body, ArmIK(), on_frame, grip_ctl
        self.rot_w = 0.4  # palm orientation weight in IK: loose for reaching, firm while holding
        self.roll_w = None  # while holding: rot_w keeps only the palm normal, roll_w the finger direction
        m = body.model
        self.palm = {s: m.site(f"g1/{s}_palm").id for s in ("left", "right")}
        self.pd = ArmPD(body)
        body.arm_torque = self.pd

    def run(self, cmd, seconds, targets=None, release=False):
        """Step ``seconds`` under ``cmd``. targets() -> {side: (pos, R)} in world, re-evaluated each
        frame; None holds the arm reference; release=True eases back to the planner's arms."""
        b = self.body
        for _ in range(max(1, round(seconds * FRAME_RATE_HZ))):
            planner_arms = np.asarray(b.gait.pose[ARMS], float)
            cur = planner_arms if b.arms is None else b.arms
            if targets is not None:
                t = targets()
                self.last = _local(b, t)
                q, _ = self.ik.solve(b.qpos, t, rot_w=self.rot_w, roll_w=self.roll_w)
                goal = q[ARMS]
            elif release:
                goal = planner_arms
            else:
                goal = cur
            step = ARM_RATE / FRAME_RATE_HZ
            b.arms = cur + np.clip(goal - cur, -step, step)
            b.step(cmd)
            if self.grip_ctl is not None:
                self.grip_ctl.update(self.pd, 1.0 / FRAME_RATE_HZ)
            if self.on_frame:
                self.on_frame()
            if b.fallen:
                return False
        if release:
            b.arms = None
        return True


# Pick geometry, from a 24-trial sweep (3 approach directions x 2 heading offsets, flat floor,
# 12/14): stand-off 0.34 + squat 0.52 + grip 90 % up the box picked 6/6; the earlier 0.30 + full
# squat + 82 % picked 3/6. At 0.30 SONIC squares its staggered feet during a full squat and the
# knee shoves the box over (it flipped on a 1 deg heading difference).
STAND_OFF_M = 0.34  # pelvis to box centre, standing, before the squat
PICK_SQUAT_M = 0.52  # pelvis height in the pick squat (SONIC's default squat is ~0.45, knees further out)
GRIP_Z_FRAC = 0.9  # palm height on the box faces, fraction of the box height
# Stand still before each squat. After a straight walk-in the feet stay staggered, and SONIC
# starts the squat with a step that kicked the box at 0.4-1.0 m/s (ankle contact, head-on
# approaches); after a 1.5 s stand the head-on pick went from failing to passing.
SETTLE_S = 1.5
BUMP_M = 0.12  # pick_box gives up instead of shuffling after a box pushed farther than this
REACH_M = 0.47  # farthest box centre ahead of the squatting pelvis that both palms still grip


def facing(box_R, yaw):
    """The box frame turned 180 deg about z if needed so its +x points along the robot heading
    (box_targets puts the left palm on the box's +y face)."""
    if box_R[0, 0] * math.cos(yaw) + box_R[1, 0] * math.sin(yaw) < 0:
        return box_R @ np.diag([-1.0, -1.0, 1.0])
    return box_R


def approach_pose(box_pos, box_R, robot_xy, dist=STAND_OFF_M):
    """Where to stand to grip the box's long (y) faces: on its x axis, on the robot's side,
    ``dist`` from its centre."""
    ax = box_R[:2, 0] / np.linalg.norm(box_R[:2, 0])
    d = -ax if ax @ (np.asarray(robot_xy) - box_pos[:2]) < 0 else ax  # from box towards robot side
    x, y = box_pos[:2] + dist * d
    return float(x), float(y), math.atan2(-d[1], -d[0])


def step_to(body, x, y, yaw, on_frame=None, tol=0.03, tries=4) -> bool:
    """Side-step / shuffle onto (x, y) facing ``yaw``: SONIC's walk ends a few cm to ~0.15 m off,
    which is too much for a two-palm grip on a 26 cm box."""
    for _ in range(tries):
        px, py, pyaw = body.xy_yaw
        if math.hypot(x - px, y - py) < tol and abs((yaw - pyaw + math.pi) % (2 * math.pi) - math.pi) < math.radians(4):
            return True
        # No brake here, on purpose: the overshoot (~5 cm on the usual 0.35 m shuffle) is what puts the
        # pelvis ~0.25 m from the box, inside the ~3 cm window where the squat can still reach it.
        if not (body.walk_to(x, y, speed=0.25, tol=tol, timeout_s=6, on_frame=on_frame, facing=yaw)
                and body.turn_to(yaw, on_frame=on_frame)):
            return False
    return not body.fallen


def box_targets(box_pos, box_R, half, gap, z_frac=GRIP_Z_FRAC, x_off=-0.05):
    """Palm targets on the box's two side faces (box local ±y), ``gap`` outside the faces (negative
    = inside, i.e. squeezing). Fingers point along box +x tilted down. ``x_off`` < 0 grips the faces
    nearer the robot: 5 cm more reach, and the torso weld does not care where the hands are."""
    out = {}
    for side, sy in (("left", 1), ("right", -1)):
        local = np.array([x_off, sy * (half[1] + gap), -half[2] + 2 * half[2] * z_frac])
        inward = box_R @ np.array([0, -sy, 0.0])
        out[side] = (box_pos + box_R @ local, palm_R(side, inward, box_R @ np.array([0.4, 0, -1.0])))
    return out


def _local(body, world):
    p0, R0 = heading(body)
    return {s: (R0.T @ (p - p0), R0.T @ R) for s, (p, R) in world.items()}


def _offset(local, d):
    return {s: (p + np.asarray(d), R) for s, (p, R) in local.items()}


def move(hands, cmd, seconds, a, b):
    """Run ``cmd`` while the palm targets go from heading-frame pose set ``a`` to ``b`` (smoothstep);
    heading frame = pelvis position, yaw only, so the hands ride with the pelvis up and down."""
    n, i = max(1, round(seconds * FRAME_RATE_HZ)), {"k": 0}

    def targets():
        i["k"] = min(i["k"] + 1, n)
        u = i["k"] / n
        w = u * u * (3 - 2 * u)
        p, R = heading(hands.body)
        return {s: (p + R @ ((1 - w) * a[s][0] + w * b[s][0]), R @ b[s][1]) for s in b}

    return hands.run(cmd, seconds, targets)


def move_world(hands, cmd, seconds, a, b):
    """Like move(), with both pose sets in the world frame (independent of where the pelvis goes)."""
    n, i = max(1, round(seconds * FRAME_RATE_HZ)), {"k": 0}

    def targets():
        i["k"] = min(i["k"] + 1, n)
        u = i["k"] / n
        w = u * u * (3 - 2 * u)
        return {s: ((1 - w) * a[s][0] + w * b[s][0], b[s][1]) for s in b}

    return hands.run(cmd, seconds, targets)


def pick_box(hands, box_pose, half, yaw, depth=PICK_SQUAT_M):
    """Squat in front of the box (robot already facing it), grip it with both palms, lift it clear
    of the knees, stand up. box_pose() -> (pos, R). Returns the carry pose (heading frame) or None."""
    carry = _pick_box(hands, box_pose, half, yaw, depth)
    if carry is None and not hands.body.fallen:
        # Every failed pick ends standing with the planner's arms. In run m7 a failed grip left the
        # arms in the reach pose, the torso bent ~35 deg for the rest of the run, the head camera
        # looked at the floor and a 0.6 m walk back went 1.4 m.
        let_go(hands)
    return carry


def _pick_box(hands, box_pose, half, yaw, depth):
    raw = box_pose
    box_pose = lambda: (raw()[0], facing(raw()[1], yaw))  # noqa: E731
    squat, stand = Cmd(SQUAT, 0.0, yaw, yaw, depth), Cmd(IDLE, 0.0, yaw, yaw)
    start = box_pose()[0][:2].copy()
    for _ in range(3):
        if not hands.run(stand, SETTLE_S):
            return None
        x, y, _ = hands.body.xy_yaw  # standing; the pelvis comes back here when the robot stands up
        if not hands.run(squat, 2.0):
            return None
        # The hips slide back 0.10-0.25 m in a squat; if the box ended up out of reach, stand,
        # shuffle the difference forward and squat again (stepping that close upright kicks it).
        p0, R0 = heading(hands.body)
        short = (R0.T @ (box_pose()[0] - p0))[0] - REACH_M
        if short <= 0:
            break
        # Never chase a box the feet already pushed: in run m3 each shuffle overshot, pushed it on,
        # and the box ended 0.58 m away on its side against the wall. Up to 8 cm (run m2) still picked.
        if np.hypot(*(box_pose()[0][:2] - start)) > BUMP_M:
            hands.run(stand, 1.0)
            return None
        if not (hands.run(stand, 1.2) and step_to(hands.body, x + (short + 0.02) * math.cos(yaw),
                                                   y + (short + 0.02) * math.sin(yaw), yaw, hands.on_frame)):
            return None
    else:
        return None  # still out of reach after three tries
    if not hands.run(squat, 1.6, lambda: box_targets(*box_pose(), half, OPEN_M)):
        return None
    # Palms onto the faces, at the box's pose now (the hand that lands first then pushes the box
    # into the other one instead of chasing it), then press: a force, not a position.
    face = box_targets(*box_pose(), half, -0.005)
    if not hands.run(squat, 1.0, lambda: face):
        return None
    g = hands.grip_ctl
    g.press(g.SQUEEZE_N)
    if not hands.run(squat, 1.0, lambda: face) or not g.close():
        g.open()
        hands.run(squat, 0.6, lambda: box_targets(*box_pose(), half, OPEN_M))
        return None
    # Palms square to the box faces while it is held, and they keep their pitch: at roll weight 0.1
    # the hands tipped forward 6-8 deg on the lift and the box (stuck to them) leaned 10-16 deg by
    # the put-down, landed on an edge and fell over once (12/15). 0.4: 3-8 deg, 8/8 placed upright.
    hands.rot_w, hands.roll_w = 0.8, 0.4
    # Lift in the world frame (the hips keep sliding back in the squat; pelvis-relative targets
    # dragged the top back while the bottom was still on the floor, and it tipped), and slide the
    # box sideways to the middle: the robot squats 3-6 cm off-centre, and the far arm then ran
    # its elbow into the joint limit and let go.
    p0, R0 = heading(hands.body)
    mid = sum(R0.T @ (p - p0) for p, _ in face.values()) / 2
    shift = R0 @ np.array([0.0, -mid[1], 0.10])
    up = {s: (p + shift, R) for s, (p, R) in face.items()}
    if not move_world(hands, squat, 1.2, face, up):
        return None
    lift = _local(hands.body, up)
    out = {s: (np.array([0.34, p[1], 0.04]), R) for s, (p, R) in lift.items()}
    carry = {s: (np.array([0.32, p[1], 0.10]), R) for s, (p, R) in lift.items()}
    ok = (move(hands, stand, 3.0, lift, out)
          and move(hands, stand, 1.0, out, carry)
          and hands.run(stand, 1.0))  # let SONIC settle with the payload before any step
    hands.grip = lift
    return carry if ok else None


def place_box(hands, carry, yaw, box_pose, half):
    """Squat until the box is just above the floor, lower it the rest of the way with the arms, stop
    squeezing, open the hands, stand up."""
    raw = box_pose
    box_pose = lambda: (raw()[0], facing(raw()[1], yaw))  # noqa: E731
    # The squat lowers the box with the pelvis. A fixed full squat set it down hard when the grip
    # held it low (run p4: the palms slid down the faces and it tipped), so stop the squat with
    # the box 4 cm above the floor.
    depth = float(np.clip(hands.body.qpos[2] - (box_pose()[0][2] - half[2]) + 0.04, 0.45, 0.65))
    squat, stand = Cmd(SQUAT, 0.0, yaw, yaw, depth), Cmd(IDLE, 0.0, yaw, yaw)
    out = {s: (np.array([0.40, p[1], 0.04]), R) for s, (p, R) in hands.grip.items()}
    if not (move(hands, stand, 1.0, carry, out) and move(hands, squat, 2.5, out, out)):
        return False
    # lower the hands until the box's bottom is 1 cm into the floor (the floor stops it)
    drop = box_pose()[0][2] - half[2] + 0.01
    if not move(hands, squat, 1.2, out, _offset(out, [0, 0, -drop])):
        return False
    hands.grip_ctl.open()  # squeeze ramps to zero; the box now stands on its own
    if not hands.run(squat, 0.8):
        return False
    opened = _local(hands.body, box_targets(*box_pose(), half, OPEN_M))
    wide = _local(hands.body, box_targets(*box_pose(), half, OPEN_M + 0.10))
    clear = _offset(wide, [-0.25, 0, 0])
    back = {s: (np.array([0.10, (1 if s == "left" else -1) * 0.24, 0.12]), R) for s, (p, R) in clear.items()}
    return (move(hands, squat, 0.5, hands.last, opened)
            and move(hands, squat, 0.6, opened, wide)
            and move(hands, squat, 0.8, wide, clear)
            and move(hands, squat, 0.8, clear, back)
            and _loose(hands)
            and hands.run(stand, 2.0, release=True))


def _loose(hands):
    hands.rot_w, hands.roll_w = 0.4, None
    return True


def holding(hands, box_pose, half):
    """Whether the box is still between the palms: off the floor and pressed by both palms.
    Nothing attaches it, so a bump (a fridge door during a turn, in run p2) can knock it out."""
    return box_pose()[0][2] > half[2] + 0.15 and min(hands.grip_ctl.palm_forces().values()) > 1.0


def let_go(hands):
    """After the box was lost: stop squeezing and bring the arms back to SONIC."""
    hands.grip_ctl.open()
    yaw = hands.body.xy_yaw[2]
    return _loose(hands) and hands.run(Cmd(IDLE, 0.0, yaw, yaw), 1.0, release=True)
