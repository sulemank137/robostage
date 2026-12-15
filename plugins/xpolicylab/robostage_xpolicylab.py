"""RoboStage plugin: run XPolicyLab policies (VLAs and other manipulation policies) on RoboStage's G1.

XPolicyLab (https://github.com/XPolicyLab/XPolicyLab, Apache-2.0) serves 50+ manipulation policies
behind one websocket policy server; RoboDojo uses it for its leaderboard. Here RoboStage is the
environment side of that protocol: ``G1Env`` is XPolicyLab's TASK_ENV (get_obs / take_action /
is_episode_end) over the SONIC-balanced G1, and each policy's own ``deploy.eval_one_episode`` runs
the episode, as it does in RoboDojo.

- Observation: three 640x480 RGB cameras, the G1's stock head D435 (cam_head) and a camera on
  each wrist (cam_left_wrist, cam_right_wrist; D405-like, mount assumed: see robostage.scene), and
  both arms' 7 joint angles, in XPolicyLab's standard format.
- Action: ``joint`` only, 14 arm joint targets per control step (30 Hz). SONIC keeps the legs and
  waist balancing; the arms follow the targets through skills.ArmPD (stiff PD + gravity
  compensation), rate-limited to skills.ARM_RATE so a jump in the targets cannot throw the robot.
  ``ee`` actions (end-effector poses) are not wired yet.
- Gripper: the 29-DoF G1 has rubber hands without fingers; it holds a box by pressing it between
  both palms (skills.Grip). The "ee" (gripper) value is that squeeze, 0 = open, 1 = Grip.SQUEEZE_N
  per palm; the two palms squeeze together (the mean of left and right is used).
- A policy only does something useful on the G1 if it was trained on G1 data: XPolicyLab's
  checkpoints are for arms (Piper, ARX X5, Franka, ...). ``record`` makes that data: a scripted
  expert lifts a box off a table (the ``table`` stage, box pose randomised) by sending actions
  through ``G1Env``, which saves each successful episode in XPolicyLab's trajectory format
  (data/<bench>/<task>/robostage_g1/data/episode_NNNNNNN.hdf5 next to the checkout, where its
  policies' process_data scripts look). ``replay`` plays an episode's actions back.

    python -m robostage_xpolicylab serve demo_policy --port 8765          # policy server (any env)
    MUJOCO_GL=egl python -m robostage_xpolicylab run demo_policy --url ws://localhost:8765 \\
        --instruction "raise both arms" --seconds 5 --out runs/xpolicylab/demo.mp4
    MUJOCO_GL=egl python -m robostage_xpolicylab record --episodes 20 --video runs/xpolicylab/lift.mp4
    MUJOCO_GL=egl python -m robostage_xpolicylab replay <episode.hdf5>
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
CAMERAS = {"cam_head": "g1/ego", "cam_left_wrist": "g1/left_wrist", "cam_right_wrist": "g1/right_wrist"}  # robostage.scene
VIS = mujoco.MjvOption()
VIS.geomgroup[0] = 0  # visuals only: the palm pads and other collision geoms are group 0
ARM_KEYS = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")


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

    def __init__(self, body, instruction, seconds, size=(480, 640), action_type="joint", on_frame=None, record=False):
        if action_type != "joint":
            raise NotImplementedError("only joint actions are wired; ee (end-effector pose) actions are not yet")
        from robostage.body import ARMS
        from robostage.skills import ARM_RATE, ArmPD, Grip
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
        f = {k: size[0] / 2 / math.tan(math.radians(m.cam_fovy[m.camera(c).id]) / 2) for k, c in CAMERAS.items()}
        self.K = {k: np.array([[f[k], 0, size[1] / 2], [0, f[k], size[0] / 2], [0, 0, 1.0]]) for k in CAMERAS}
        self.yaw = body.xy_yaw[2]
        self.pd, self.squeeze_n = ArmPD(body), Grip.SQUEEZE_N
        body.arm_torque = self.pd
        self.ee = 0.0
        body.arms = np.array(body.qpos[ARMS], float)
        self.goal = body.arms.copy()
        self.obs = (-1, None)  # (step, observation) of the last get_obs
        self.rec = [] if record else None  # (observation, action) per control step

    def get_obs(self, env_idx=0):
        vision = {}
        for k, cam in CAMERAS.items():
            self.renderer.update_scene(self.body.data, camera=cam, scene_option=VIS)
            rgb = self.renderer.render()
            vision[k] = {"color": rgb, "intrinsic_matrix": self.K[k], "shape": rgb.shape[:2]}
        q = np.asarray(self.body.qpos, np.float32)
        ee = np.array([self.ee], np.float32)  # the palm squeeze, 0..1 (module docstring)
        obs = {"data_format_version": "v1.0", "instruction": self.instruction, "env_idx": env_idx,
               "additional_info": {"frequency": self.hz},
               "vision": vision,
               "state": {"left_arm_joint_state": q[22:29], "left_ee_joint_state": ee,
                         "right_arm_joint_state": q[29:36], "right_ee_joint_state": ee,
                         "mobile": {"base_pose": q[0:7]}}}
        self.obs = (self.steps, obs)
        return obs

    def take_action(self, action):
        from robostage.body import IDLE, Cmd

        b = self.body
        if self.rec is not None:  # the observation this action answers (policies call get_obs first)
            obs = self.obs[1] if self.obs[0] == self.steps else self.get_obs()
            self.rec.append((obs, {k: np.asarray(action[k], np.float32).copy() for k in ARM_KEYS}))
        self.goal = np.clip(np.concatenate([action["left_arm_joint_state"], action["right_arm_joint_state"]]),
                            self.lo, self.hi)
        b.arms = b.arms + np.clip(self.goal - b.arms, -self.max_step, self.max_step)
        self.ee = float(np.clip((action["left_ee_joint_state"][0] + action["right_ee_joint_state"][0]) / 2, 0, 1))
        self.pd.squeeze = self.ee * self.squeeze_n  # both palms press along their normals (skills.ArmPD)
        b.step(Cmd(IDLE, 0.0, self.yaw, self.yaw))  # legs and waist: SONIC stands and balances
        self.steps += 1
        if self.on_frame:
            self.on_frame()

    def is_episode_end(self):
        return self.steps >= self.limit or self.body.fallen

    def save(self, path, **attrs):
        """Write the recorded episode in XPolicyLab's trajectory format (README, Trajectory Data
        Format): per step the observation in state/ and vision/, the action it was answered with
        in action/ (same keys, plural), JPEG frames through XPolicyLab's own encoder."""
        import h5py
        from XPolicyLab.utils.process_data import encode_image_bit

        obs = [o for o, _ in self.rec]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f["data_format_version"], f["instruction"] = "v1.0", self.instruction
            f["additional_info/frequency"] = self.hz
            for k in CAMERAS:
                jpegs = [encode_image_bit(o["vision"][k]["color"]) for o in obs]
                # fixed width like XPolicyLab's own writers (JPEGs end in FF D9, so no trailing NUL is
                # lost); gzip takes the padding out of the file
                f.create_dataset(f"vision/{k}/colors", data=np.array(jpegs, dtype=f"S{max(map(len, jpegs))}"),
                                 compression="gzip", compression_opts=1)
                f[f"vision/{k}/intrinsic_matrix"] = self.K[k]
                f[f"vision/{k}/shape"] = np.array(obs[0]["vision"][k]["color"].shape)
            for k in ARM_KEYS:
                f[f"state/{k}s"] = np.stack([o["state"][k] for o in obs])
                f[f"action/{k}s"] = np.stack([a[k] for _, a in self.rec])
            f["state/mobile/base_poses"] = np.stack([o["state"]["mobile"]["base_pose"] for o in obs])
            f.attrs.update({"sim": True, "simulator": "robostage", "robot": ROBOT, **attrs})  # sim: bool, ACT reads it


def make_body(stage="floor", start=(0.0, 0.0, 0.0), **stage_kw):
    """A G1 on ``stage`` under SONIC (GEAR-SONIC weights: robostage.agent.SONIC_WEIGHTS).
    Returns the body and the stage's info."""
    from robostage.agent import SONIC_WEIGHTS
    from robostage.body import G1Body, Planner
    from robostage.registry import load
    from vlnce_eval.g1.tracker import SonicTracker

    model, data, info = load("stages", stage)(robot="g1", **stage_kw)
    body = G1Body(model, data, Planner(SONIC_WEIGHTS / "planner_sonic.onnx"),
                  SonicTracker(SONIC_WEIGHTS / "model_encoder.onnx", SONIC_WEIGHTS / "model_decoder.onnx"),
                  *info.get("start", start))
    return body, info


class Video:
    """Chase camera with the head camera (what the policy sees) inset, piped to ffmpeg."""

    def __init__(self, body, out, size="960x540"):
        self.w, self.h = (int(v) for v in size.split("x"))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self.enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                     f"{self.w}x{self.h}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18",
                                     out], stdin=subprocess.PIPE)
        self.body, self.cam = body, mujoco.MjvCamera()
        self.chase = mujoco.Renderer(body.model, self.h, self.w)
        self.head = mujoco.Renderer(body.model, self.h // 3, self.w // 3)
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.6, -12.0, 155.0

    def __call__(self):
        self.cam.lookat[:] = [*self.body.qpos[:2], 0.9]
        self.chase.update_scene(self.body.data, self.cam, VIS)
        img = self.chase.render().copy()
        self.head.update_scene(self.body.data, camera=CAMERAS["cam_head"], scene_option=VIS)
        img[12:12 + self.h // 3, 12:12 + self.w // 3] = self.head.render()
        self.enc.stdin.write(img.tobytes())

    def close(self):
        self.enc.stdin.close()
        self.enc.wait()


def run(policy, url, instruction, seconds=10.0, stage="floor", out=None, size="960x540", body=None):
    """Run ``policy`` (its XPolicyLab policy server must already listen at ``url``) on the G1 for
    ``seconds`` or until it falls. Writes a video to ``out`` (chase camera, the head camera the
    policy sees inset). Returns what happened."""
    workspace()
    from client_server.ws import WsModelClient

    deploy = importlib.import_module(f"XPolicyLab.policy.{policy}.deploy")
    body = body or make_body(stage)[0]
    video = Video(body, out, size) if out else None
    env = G1Env(body, instruction, seconds, on_frame=video)
    client = WsModelClient(url=url, evaluation_id=f"robostage-{uuid4().hex[:8]}", trial_id="robostage-0")
    q0 = env.goal.copy()
    try:
        deploy.eval_one_episode(TASK_ENV=env, model_client=client)
    finally:
        client.close()
        if video:
            video.close()
    arms = np.asarray(body.qpos[22:36])
    return {"policy": policy, "video": out, "steps": env.steps, "seconds": round(env.steps / env.hz, 2),
            "fallen": body.fallen, "pelvis_z": round(float(body.qpos[2]), 3),
            "arm_start": np.round(q0, 3).tolist(), "arm_goal": np.round(env.goal, 3).tolist(),
            "arm_error_rad": round(float(np.abs(arms - env.goal).max()), 3)}


LIFT = "lift the box off the table with both hands"


def lift_expert(env, box, half):
    """Scripted demonstration on the table stage: palms above the box's two sides, down beside
    them, onto the faces, squeeze, lift 12 cm, hold (8 s). The box pose comes from the simulator;
    the actions go through ``env`` exactly as a policy's would. False if the G1 fell."""
    from robostage.arms import ArmIK
    from robostage.body import ARMS
    from robostage.skills import OPEN_M, box_targets

    d, bid, ik = env.body.data, env.body.model.body(box).id, ArmIK()

    def palms(gap, dz=0.0):  # palm poses on the box's +-y faces, half-way up, 2 cm toward the robot
        t = box_targets(d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy(), half, gap, z_frac=0.5, x_off=-0.02)
        return {s: (p + [0, 0, dz], R) for s, (p, R) in t.items()}

    def act(targets, seconds, ee):
        for _ in range(round(seconds * env.hz)):
            q = ik.solve(env.body.qpos, targets() if callable(targets) else targets, rot_w=0.4)[0][ARMS]
            env.take_action({"left_arm_joint_state": q[:7], "left_ee_joint_state": [ee],
                             "right_arm_joint_state": q[7:], "right_ee_joint_state": [ee]})
            if env.body.fallen:
                return False
        return True

    if not (act(lambda: palms(OPEN_M, 0.12), 2.0, 0.0) and act(lambda: palms(OPEN_M), 1.0, 0.0)):
        return False
    face = palms(-0.005)  # fixed: the palm that lands first pushes the box into the other one
    up = {s: (p + [0, 0, 0.12], R) for s, (p, R) in face.items()}
    return act(face, 1.0, 0.0) and act(face, 1.0, 1.0) and act(up, 1.5, 1.0) and act(up, 1.5, 1.0)


def box_lift(body, info, z0):
    """How far the box rose (m) and how far it leans (degrees)."""
    b = body.model.body(info["box"]).id
    return float(body.data.xpos[b][2] - z0), math.degrees(math.acos(min(1.0, body.data.xmat[b][8])))


def record(episodes=10, task="lift_box", bench="RoboStage", seed=0, out=None, video=None):
    """Record ``episodes`` successful expert lifts (box pose randomised: x 0.37-0.43 m, y +-5 cm,
    yaw +-15 deg) as XPolicyLab episodes, appending to ``out`` (default: the workspace's
    data/<bench>/<task>/robostage_g1/data). A lift counts if the box rose 6 cm or more and leans
    under 15 degrees. ``video``: chase video of the first attempt."""
    ws = workspace()
    out = Path(out) if out else ws / "data" / bench / task / ROBOT / "data"
    n0 = len(list(out.glob("episode_*.hdf5"))) if out.exists() else 0
    rng = np.random.default_rng(seed)
    saved, tried = [], 0
    while len(saved) < episodes and tried < 2 * episodes:
        tried += 1
        box = (0.40 + rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05), math.radians(rng.uniform(-15, 15)))
        body, info = make_body("table", box=box)
        z0 = float(body.data.xpos[body.model.body(info["box"]).id][2])
        vid = Video(body, video) if video and tried == 1 else None
        env = G1Env(body, LIFT, seconds=60, record=True, on_frame=vid)
        ok = lift_expert(env, info["box"], info["box_half"])
        if vid:
            vid.close()
        dz, tilt = box_lift(body, info, z0)
        row = {"attempt": tried, "box": np.round(box, 3).tolist(), "steps": env.steps, "lift_m": round(dz, 3),
               "tilt_deg": round(tilt, 1), "fallen": body.fallen}
        if ok and dz >= 0.06 and tilt < 15:
            row["saved"] = str(out / f"episode_{n0 + len(saved):07d}.hdf5")
            env.save(row["saved"], task=task, box=np.array(box), seed=seed, attempt=tried, lift_m=dz)
            saved.append(row["saved"])
        print(json.dumps(row), flush=True)
    return {"dir": str(out), "saved": len(saved), "tried": tried}


def replay(path, video=None):
    """Play a recorded episode's actions back on the same table stage, open loop. Returns how far
    the box rose against what the episode recorded."""
    workspace()
    from XPolicyLab.utils.load_file import load_hdf5

    ep = load_hdf5(path)
    attrs = ep["_attrs"]
    body, info = make_body("table", box=tuple(attrs["box"]))
    z0 = float(body.data.xpos[body.model.body(info["box"]).id][2])
    vid = Video(body, video) if video else None
    env = G1Env(body, ep["instruction"], seconds=60, on_frame=vid)
    steps = len(ep["action"]["left_arm_joint_states"])
    for t in range(steps):
        env.take_action({k: ep["action"][k + "s"][t] for k in ARM_KEYS})
    if vid:
        vid.close()
    dz, tilt = box_lift(body, info, z0)
    return {"episode": str(path), "steps": steps, "lift_m": round(dz, 4), "recorded_lift_m": round(float(attrs["lift_m"]), 4),
            "tilt_deg": round(tilt, 1), "fallen": body.fallen}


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
    c = sub.add_parser("record", help="record expert table lifts as XPolicyLab episodes")
    c.add_argument("--episodes", type=int, default=10)
    c.add_argument("--task", default="lift_box")
    c.add_argument("--bench", default="RoboStage")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default=None, help="episode directory (default: XPolicyLab workspace data/...)")
    c.add_argument("--video", default=None, help="chase video of the first attempt")
    p = sub.add_parser("replay", help="play an episode's actions back")
    p.add_argument("episode")
    p.add_argument("--video", default=None)
    a = ap.parse_args()
    if a.cmd == "serve":
        sys.exit(serve(a.policy, a.port, a.python, **dict(kv.split("=", 1) for kv in a.set)).wait())
    if a.cmd == "record":
        print(json.dumps(record(a.episodes, a.task, a.bench, a.seed, a.out, a.video)))
    elif a.cmd == "replay":
        print(json.dumps(replay(a.episode, a.video)))
    else:
        print(json.dumps(run(a.policy, a.url, a.instruction, a.seconds, a.stage, a.out, a.size)))
