"""RoboStage plugin: run XPolicyLab policies (VLAs and other manipulation policies) on RoboStage's G1.

XPolicyLab (https://github.com/XPolicyLab/XPolicyLab, Apache-2.0) serves 50+ manipulation policies
behind one websocket policy server; RoboDojo uses it for its leaderboard. Here RoboStage is the
environment side of that protocol: ``G1Env`` is XPolicyLab's TASK_ENV (get_obs / take_action /
is_episode_end) over the SONIC-balanced G1, and each policy's own ``deploy.eval_one_episode`` runs
the episode, as it does in RoboDojo.

- Observation: the head camera (the real G1 D455 pose, RGB) and both arms' 7 joint angles, in
  XPolicyLab's standard format. The 29-DoF G1 has rubber hands without fingers, so each "ee"
  (gripper) value is a placeholder 0 and the ee part of an action is ignored.
- Action: ``joint`` only, 14 arm joint targets per control step (30 Hz). SONIC keeps the legs and
  waist balancing; the arms follow the targets through skills.ArmPD (stiff PD + gravity
  compensation), rate-limited to skills.ARM_RATE so a jump in the targets cannot throw the robot.
  ``ee`` actions (end-effector poses) are not wired yet.
- A policy only does something useful on the G1 if it was trained on G1 data: XPolicyLab's
  checkpoints are for arms (Piper, ARX X5, Franka, ...). This plugin is the path to run, compare
  and (with recorded G1 data) fine-tune them; it does not make an arm checkpoint work on a humanoid.

    python -m robostage_xpolicylab serve demo_policy --port 8765          # policy server (any env)
    MUJOCO_GL=egl python -m robostage_xpolicylab run demo_policy --url ws://localhost:8765 \\
        --instruction "raise both arms" --seconds 5 --out runs/xpolicylab/demo.mp4
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOT = "robostage_g1"  # env_cfg_type and robot name in env_cfg/ (XPolicyLab looks them up there)
CAMERA = "g1/head"


def xpolicylab_root() -> Path:
    return Path(os.environ.get("XPOLICYLAB_ROOT", HERE.parents[1] / "third_party" / "XPolicyLab")).resolve()


def workspace() -> Path:
    """XPolicyLab reads robot dimensions from ``env_cfg/`` next to its checkout (the RoboDojo
    workspace layout). Link this plugin's env_cfg there if there is none; never edit one that
    exists, only check that it registers the G1. Returns the workspace (the checkout's parent)."""
    root = xpolicylab_root()
    if not (root / "policy").is_dir():
        raise FileNotFoundError(f"no XPolicyLab checkout at {root} (set XPOLICYLAB_ROOT)")
    cfg = root.parent / "env_cfg"
    if not cfg.exists():
        cfg.symlink_to(HERE / "env_cfg", target_is_directory=True)
    elif not (cfg / f"{ROBOT}.yml").exists() or ROBOT not in json.loads((cfg / "robot" / "_robot_info.json").read_text()):
        raise RuntimeError(f"{cfg} exists but does not register {ROBOT}: copy {HERE / 'env_cfg'}/{ROBOT}.yml and "
                           f"sim/robostage.yml into it and add the {ROBOT} entry to robot/_robot_info.json")
    for p in (str(root), str(root.parent)):  # client_server/ lives in the checkout, the XPolicyLab package beside it
        if p not in sys.path:
            sys.path.insert(0, p)
    return root.parent


def serve(policy, port, python=sys.executable, log=None, **overrides):
    """Start ``policy``'s XPolicyLab policy server for the G1 (a subprocess; kill it when done).
    ``python``: the interpreter of the policy's own environment. ``overrides``: deploy.yml keys,
    e.g. ckpt_name=..., gpu_id=0."""
    ws = workspace()
    root = xpolicylab_root()
    kv = {"env_cfg_type": ROBOT, "action_type": "joint", **overrides}
    cmd = [python, str(root / "setup_policy_server.py"), "--config_path", str(root / "policy" / policy / "deploy.yml"),
           "--port", str(port), "--overrides", *(f"{k}={v}" for k, v in kv.items())]
    env = {**os.environ, "PYTHONUNBUFFERED": "1",  # the log is complete even when the server is killed
           "PYTHONPATH": os.pathsep.join([str(ws), str(root), os.environ.get("PYTHONPATH", "")])}
    out = open(log, "w") if log else None
    return subprocess.Popen(cmd, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT if out else None)


def wait_port(host, port, timeout_s=120.0, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"policy server exited with code {proc.returncode}")
        with socket.socket() as s:
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(0.5)
    raise TimeoutError(f"no policy server on {host}:{port} after {timeout_s:.0f} s")


class G1Env:
    """XPolicyLab's TASK_ENV over RoboStage's SONIC-balanced G1, one environment (no batch)."""

    def __init__(self, body, instruction, seconds, size=(480, 640), action_type="joint", on_frame=None):
        if action_type != "joint":
            raise NotImplementedError("only joint actions are wired; ee (end-effector pose) actions are not yet")
        from robostage.body import ARMS
        from robostage.skills import ARM_RATE, ArmPD
        from vlnce_eval.g1.planner import FRAME_RATE_HZ

        self.body, self.instruction, self.on_frame = body, instruction, on_frame
        self.action_type, self.batch_size = action_type, 1
        self.robot_action_dim_info = json.loads((HERE / "env_cfg" / "robot" / "_robot_info.json").read_text())[ROBOT]
        self.hz, self.limit, self.steps = FRAME_RATE_HZ, round(seconds * FRAME_RATE_HZ), 0
        self.max_step = ARM_RATE / FRAME_RATE_HZ
        m = body.model
        jids = [m.actuator(body.ca + i).trnid[0] for i in range(15, 29)]  # 14 arm joints, left then right
        self.lo, self.hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        self.renderer = mujoco.Renderer(m, *size)
        fovy = math.radians(m.cam_fovy[m.camera(CAMERA).id])
        f = size[0] / 2 / math.tan(fovy / 2)
        self.K = np.array([[f, 0, size[1] / 2], [0, f, size[0] / 2], [0, 0, 1.0]])
        self.yaw = body.xy_yaw[2]
        body.arm_torque = ArmPD(body)
        body.arms = np.array(body.qpos[ARMS], float)
        self.goal = body.arms.copy()

    def get_obs(self, env_idx=0):
        self.renderer.update_scene(self.body.data, camera=CAMERA)
        rgb = self.renderer.render()
        q = np.asarray(self.body.qpos, np.float32)
        ee = np.zeros(1, np.float32)  # no fingers on this G1 (module docstring)
        return {"data_format_version": "v1.0", "instruction": self.instruction, "env_idx": env_idx,
                "additional_info": {"frequency": self.hz},
                "vision": {"cam_head": {"color": rgb, "intrinsic_matrix": self.K, "shape": rgb.shape[:2]}},
                "state": {"left_arm_joint_state": q[22:29], "left_ee_joint_state": ee,
                          "right_arm_joint_state": q[29:36], "right_ee_joint_state": ee,
                          "mobile": {"base_pose": q[0:7]}}}

    def take_action(self, action):
        from robostage.body import IDLE, Cmd

        b = self.body
        self.goal = np.clip(np.concatenate([action["left_arm_joint_state"], action["right_arm_joint_state"]]),
                            self.lo, self.hi)
        b.arms = b.arms + np.clip(self.goal - b.arms, -self.max_step, self.max_step)
        b.step(Cmd(IDLE, 0.0, self.yaw, self.yaw))  # legs and waist: SONIC stands and balances
        self.steps += 1
        if self.on_frame:
            self.on_frame()

    def is_episode_end(self):
        return self.steps >= self.limit or self.body.fallen


def make_body(stage="floor", start=(0.0, 0.0, 0.0)):
    """A G1 on ``stage`` under SONIC (GEAR-SONIC weights: robostage.agent.SONIC_WEIGHTS)."""
    from robostage.agent import SONIC_WEIGHTS
    from robostage.body import G1Body, Planner
    from robostage.registry import load
    from vlnce_eval.g1.tracker import SonicTracker

    model, data, info = load("stages", stage)(robot="g1")
    body = G1Body(model, data, Planner(SONIC_WEIGHTS / "planner_sonic.onnx"),
                  SonicTracker(SONIC_WEIGHTS / "model_encoder.onnx", SONIC_WEIGHTS / "model_decoder.onnx"),
                  *info.get("start", start))
    return body


def run(policy, url, instruction, seconds=10.0, stage="floor", out=None, size="960x540", body=None):
    """Run ``policy`` (its XPolicyLab policy server must already listen at ``url``) on the G1 for
    ``seconds`` or until it falls. Writes a video to ``out`` (chase camera, the head camera the
    policy sees inset). Returns what happened."""
    workspace()
    from client_server.ws import WsModelClient

    deploy = importlib.import_module(f"XPolicyLab.policy.{policy}.deploy")
    body = body or make_body(stage)
    enc, frame = None, None
    if out:
        w, h = (int(v) for v in size.split("x"))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", out], stdin=subprocess.PIPE)
        chase, head, cam = mujoco.Renderer(body.model, h, w), mujoco.Renderer(body.model, h // 3, w // 3), mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 2.6, -12.0, 155.0

        def frame():
            cam.lookat[:] = [*body.qpos[:2], 0.9]
            chase.update_scene(body.data, cam)
            img = chase.render().copy()
            head.update_scene(body.data, camera=CAMERA)
            img[12:12 + h // 3, 12:12 + w // 3] = head.render()
            enc.stdin.write(img.tobytes())

    env = G1Env(body, instruction, seconds, on_frame=frame)
    client = WsModelClient(url=url, evaluation_id=f"robostage-{uuid4().hex[:8]}", trial_id="robostage-0")
    q0 = env.goal.copy()
    try:
        deploy.eval_one_episode(TASK_ENV=env, model_client=client)
    finally:
        client.close()
        if enc:
            enc.stdin.close()
            enc.wait()
    arms = np.asarray(body.qpos[22:36])
    return {"policy": policy, "video": out, "steps": env.steps, "seconds": round(env.steps / env.hz, 2),
            "fallen": body.fallen, "pelvis_z": round(float(body.qpos[2]), 3),
            "arm_start": np.round(q0, 3).tolist(), "arm_goal": np.round(env.goal, 3).tolist(),
            "arm_error_rad": round(float(np.abs(arms - env.goal).max()), 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="start a policy server for the G1 (foreground)")
    s.add_argument("policy")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--python", default=sys.executable, help="interpreter of the policy's environment")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="deploy.yml override")
    r = sub.add_parser("run", help="run a policy on the G1 against a running server")
    r.add_argument("policy")
    r.add_argument("--url", default="ws://localhost:8765")
    r.add_argument("--instruction", default="")
    r.add_argument("--seconds", type=float, default=10.0)
    r.add_argument("--stage", default="floor")
    r.add_argument("--out", default="runs/xpolicylab/run.mp4")
    r.add_argument("--size", default="960x540")
    a = ap.parse_args()
    if a.cmd == "serve":
        sys.exit(serve(a.policy, a.port, a.python, **dict(kv.split("=", 1) for kv in a.set)).wait())
    print(json.dumps(run(a.policy, a.url, a.instruction, a.seconds, a.stage, a.out, a.size)))
