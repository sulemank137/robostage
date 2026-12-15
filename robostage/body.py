"""SONIC-tracked G1 inside a larger MuJoCo scene (a RoboCasa kitchen).

Alpamayo's ``vlnce_eval.g1.physics.SimulatedBody`` assumes the robot owns the whole model
(qpos[:] is the robot). Here the G1 is one subtree among kitchen fixtures and objects, so the
same loop runs on slices of qpos/qvel/ctrl. Planner, tracker and PD torques are reused as-is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from vlnce_eval.g1.physics import (
    FALL_HEIGHT_M,
    FALL_TILT_RAD,
    PHYSICS_STEPS_PER_TICK,
    SETTLE_S,
    _slerp,
)
from vlnce_eval.g1.planner import (
    CONTEXT_FRAMES,
    FRAME_RATE_HZ,
    IDLE,
    SLOW_WALK,
    Command,
    Gait,
    SonicPlanner,
    yaw_of,
)
from vlnce_eval.g1.tracker import (
    CONTROL_RATE_HZ,
    REFERENCE_FRAMES,
    REFERENCE_STEP_S,
    SonicTracker,
    tilt_rad,
    torques,
)

PREFIX = "g1/"
SQUAT = 4  # another SONIC LocomotionMode value (localmotion_kplanner.hpp)
ARMS = slice(22, 36)  # the 14 arm joints inside a (36,) pose
WAIST_YAW_ROLL = slice(19, 21)


@dataclass(frozen=True)
class Cmd(Command):
    """Command plus the planner's height input (squat depth, pelvis metres; -1 = mode default)."""

    height: float = -1.0

    def differs(self, other) -> bool:
        return super().differs(other) or getattr(other, "height", -1.0) != self.height


class Planner(SonicPlanner):
    """SonicPlanner with the ONNX ``height`` input wired to ``Cmd.height`` (upstream passes -1)."""

    def plan(self, context, command):
        run, h = self._session.run, np.array([getattr(command, "height", -1.0)], np.float32)
        still = command.speed == 0 and command.mode not in (IDLE, SLOW_WALK)  # static modes walk off
        # with a unit movement direction; the deploy runtime sends a zero vector for "stay"
        extra = {"height": h, **({"movement_direction": np.zeros((1, 3), np.float32)} if still else {})}
        self._session.run = lambda names, feed: run(names, {**feed, **extra})
        try:
            return super().plan(context, command)
        finally:
            self._session.run = run


class G1Body:
    """Walks the G1 with the SONIC planner + tracker; everything else in the model just simulates."""

    def __init__(self, model, data, planner: SonicPlanner, tracker: SonicTracker, x, y, yaw):
        self.model, self.data = model, data
        free = model.joint(PREFIX + "floating_base_joint")
        self.qa, self.va = int(free.qposadr[0]), int(free.dofadr[0])
        self.ca = int(model.actuator(PREFIX + "left_hip_pitch_joint").id)
        jids = [model.actuator(self.ca + i).trnid[0] for i in range(29)]
        self.limit = model.jnt_actfrcrange[jids, 1].copy()
        self.tracker = tracker
        self.gait = Gait(planner, x, y, yaw)
        self.past = [self.gait.pose.copy(), self.gait.pose.copy()]
        self.behind = 0.0
        self.arms = None  # (14,) arm joint reference replacing the planner's (arms.py IK), or None
        self.arm_torque = None  # callable -> (14,) arm torques replacing SONIC's soft arm PD, or None
        tracker.reset()
        self.qpos[:] = self.gait.pose
        self.qvel[:] = 0
        mujoco.mj_forward(model, data)
        for _ in range(int(SETTLE_S * CONTROL_RATE_HZ)):
            self._tick(0.0)

    # views into the full state
    @property
    def qpos(self):
        return self.data.qpos[self.qa : self.qa + 36]

    @property
    def qvel(self):
        return self.data.qvel[self.va : self.va + 35]

    @property
    def xy_yaw(self):
        q = self.qpos
        return float(q[0]), float(q[1]), yaw_of(q)

    @property
    def fallen(self) -> bool:
        q = self.qpos  # squats take the pelvis to ~0.45 m, so only a lower pelvis counts as down
        return bool(q[2] < FALL_HEIGHT_M - 0.15 or tilt_rad(q[3:7]) > FALL_TILT_RAD)

    def step(self, command: Command) -> None:
        """Advance 1/30 s under ``command`` (same timing as Alpamayo's SimulatedBody.step)."""
        self.past = [self.past[1], self.gait.pose.copy()]
        self.gait.step(command)
        self.behind += 1.0 / FRAME_RATE_HZ
        tick = 1.0 / CONTROL_RATE_HZ
        while self.behind >= tick - 1e-9:
            self._tick(-self.behind)
            self.behind -= tick

    def walk_to(self, x, y, speed=0.5, tol=0.15, timeout_s=30.0, on_frame=None, facing=None, brake=0.0) -> bool:
        """Walk to (x, y), facing the travel direction unless ``facing`` (yaw) is given (then it
        side-steps or backs up). ``brake``: stop commanding this far early (SONIC keeps stepping for
        0.1-0.3 m after the stop). Returns False on a fall."""
        for _ in range(int(timeout_s * FRAME_RATE_HZ)):
            px, py, _ = self.xy_yaw
            dx, dy = x - px, y - py
            if math.hypot(dx, dy) < tol + brake:
                break
            h = math.atan2(dy, dx)
            self.step(Command(SLOW_WALK, speed, h, h if facing is None else facing))
            if on_frame:
                on_frame()
            if self.fallen:
                return False
        return self.stand(0.4, on_frame=on_frame)

    def turn_to(self, yaw, tol=math.radians(4), timeout_s=4.0, on_frame=None, tries=3) -> bool:
        """Turn on the spot to ``yaw`` (IDLE mode: a walking turn steps forward, into the counter
        the robot usually faces). Measured: SONIC lags the command (hold it at least 0.5 s), stops
        13-25 % short of the heading it is given, ignores errors of ~10 deg, and settles back ~4 deg
        once the command stops. So: command 1.25x what is left (at least 25 deg), stop at the
        target, settle, and try again until within ``tol``."""
        err = lambda: (yaw - self.xy_yaw[2] + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
        for _ in range(tries):
            if abs(err()) < tol:
                break
            sign = math.copysign(1.0, err())
            aim = self.xy_yaw[2] + sign * max(1.25 * abs(err()), math.radians(25))
            for i in range(int(timeout_s * FRAME_RATE_HZ)):
                if i >= FRAME_RATE_HZ // 2 and sign * err() < 0:
                    break
                self.step(Command(IDLE, 0.0, aim, aim))
                if on_frame:
                    on_frame()
                if self.fallen:
                    return False
            if not self.stand(0.6, on_frame=on_frame):
                return False
        return True

    def stand(self, seconds=1.0, on_frame=None, yaw=None) -> bool:
        yaw = self.xy_yaw[2] if yaw is None else yaw
        for _ in range(int(seconds * FRAME_RATE_HZ)):
            self.step(Command(IDLE, 0.0, yaw, yaw))
            if on_frame:
                on_frame()
        return not self.fallen

    def _tick(self, at_s: float) -> None:
        times = at_s + REFERENCE_STEP_S * np.arange(REFERENCE_FRAMES)
        ref = np.stack([self._reference(t) for t in times])
        later = np.stack([self._reference(t + 1.0 / CONTROL_RATE_HZ)[7:] for t in times])
        vel = (later - ref[:, 7:]) * CONTROL_RATE_HZ
        target = self.tracker.targets(self.qpos, self.qvel, ref, vel)
        for _ in range(PHYSICS_STEPS_PER_TICK):
            tau = torques(target, self.qpos, self.qvel, self.limit)
            arm = self.arm_torque() if self.arm_torque is not None else None
            if arm is not None:  # legs and waist stay on SONIC; the arms on skills.ArmPD
                tau[15:29] = np.clip(arm, -self.limit[15:29], self.limit[15:29])
            self.data.ctrl[self.ca : self.ca + 29] = tau
            mujoco.mj_step(self.model, self.data)

    def _reference(self, at_s: float) -> np.ndarray:
        plan = self.gait.plan
        pos = at_s * FRAME_RATE_HZ + len(self.past)
        last = len(self.past) + len(plan) - 1
        pos = min(max(pos, 0.0), float(last))
        lo = min(int(pos), last - 1)
        w = pos - lo
        a, b = (self.past[i] if i < len(self.past) else plan[i - len(self.past)] for i in (lo, lo + 1))
        pose = (1.0 - w) * a + w * b
        pose[3:7] = _slerp(np.asarray(a[3:7], np.float64), np.asarray(b[3:7], np.float64), w)
        if self.arms is not None:
            pose[ARMS] = self.arms
            pose[WAIST_YAW_ROLL] = 0.0  # the squat reference twists the torso ~6 deg (14 measured): the left hand then falls short
        return pose
