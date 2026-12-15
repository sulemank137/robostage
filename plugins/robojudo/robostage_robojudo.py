"""RoboStage plugin for RoboJuDo (github.com/HansZ8/RoboJuDo): its humanoids (Unitree G1, H1) and
whole-body policies (BeyondMimic, ASAP, ProtoMotions tracker, Unitree locomotion) on a RoboStage
stage, rendered offscreen to a video. RoboJuDo and its model files are installed from RoboJuDo's own repo, never
bundled here.

    MUJOCO_GL=egl python -m robostage_robojudo g1_beyondmimic --policy Dance_wose --seconds 20
    MUJOCO_GL=egl python -m robostage_robojudo g1_asap_loco --walk 1.0,0 --seconds 14   # ASAP walks forward
    python -m robostage_robojudo --list          # RoboJuDo configs: one robot + one policy each
"""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mujoco
import robojudo.pipeline
from robojudo.config import cfg_registry
from robojudo.config.config_manager import ConfigManager
from robojudo.config.global_path import ASSETS_DIR
from robojudo.environment import Environment, env_registry
from robojudo.environment.mujoco_env import MujocoEnv

from robostage.registry import load


def attach_mjcf(xml):
    """A robot plugin from a MuJoCo model file: attaches its root body to a stage's MjSpec."""
    def attach(scene):
        robot = mujoco.MjSpec.from_file(str(xml))
        robot.meshdir = str(Path(xml).parent / robot.meshdir)
        scene.worldbody.add_frame().attach_body(robot.worldbody.first_body(), "", "")
        scene.option.iterations, scene.option.solver = robot.option.iterations, robot.option.solver
        return scene
    return attach


attach_g1 = attach_mjcf(ASSETS_DIR / "robots/g1/g1_29dof_rev_1_0.xml")
attach_h1 = attach_mjcf(ASSETS_DIR / "robots/h1/h1.xml")


@env_registry.register
class StageEnv(MujocoEnv):
    """RoboJuDo's MujocoEnv (same PD loop and physics) on a RoboStage stage, without its viewer."""
    stage = "floor"

    def __init__(self, cfg_env, device="cpu"):
        Environment.__init__(self, cfg_env=cfg_env, device=device)
        self.sim_duration, self.sim_dt, self.sim_decimation = cfg_env.sim_duration, cfg_env.sim_dt, cfg_env.sim_decimation
        self.control_dt = self.sim_dt * self.sim_decimation
        self.model, self.data, _ = load("stages", self.stage)(robot=attach_mjcf(cfg_env.xml))
        # ponytail: MujocoEnv reads the base from qpos[:7] and the joints from the last num_dofs of
        # qpos, so the robot must be the stage's only jointed body; index by joint name for props.
        assert self.model.nq == 7 + self.num_dofs, f"stage {self.stage!r} has jointed bodies besides the robot"
        self.model.opt.timestep = self.sim_dt
        mujoco.mj_step(self.model, self.data)
        self.viewer = SimpleNamespace(cam=SimpleNamespace(), is_alive=False, close=lambda: None)  # step() sets cam.lookat
        self.visualizer, self.random_heading = None, cfg_env.random_heading
        self._apply_random_heading()
        self.update()

    def reborn(self, init_qpos=None):
        if init_qpos is None and self.model.nkey == 0:  # MujocoEnv resets to keyframe 0; the G1 file has none
            mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
        else:
            super().reborn(init_qpos)


def policy_cfg(robot, name):
    """RoboJuDo's own settings for a policy model (state estimator or not, clip length, ...), taken
    from any RoboJuDo config for the same robot that uses it."""
    for c in sorted(cfg_registry.types):
        try:
            cfg = ConfigManager(config_name=c).get_cfg()
        except Exception:  # noqa: BLE001  some configs need real-robot packages
            continue
        for p in [getattr(cfg, "policy", None), *getattr(cfg, "policies", [])]:
            # skip a copy that reads its motion from a controller (g1_beyondmimic_with_ctrl's Dance_wose
            # sorts first and needs a BeyondMimicCtrl the run does not have)
            if cfg.robot == robot and getattr(p, "policy_name", None) == name and \
                    getattr(p, "use_motion_from_model", True) is not False:
                return p
    raise KeyError(f"no RoboJuDo config for {robot} uses a policy named {name!r}")


def run(config, stage="floor", policy=None, seconds=20.0, out="runs/robojudo.mp4", size="960x540", policy_set=None,
        walk=None):
    """Run a RoboJuDo config (robot + policy) on a stage for ``seconds`` or until its motion clip
    ends; write the video to ``out``.
    policy: another policy model by name (e.g. a BeyondMimic clip: Dance_wose, Waltz, Violin), with
    the settings RoboJuDo's own configs give it. policy_set: policy fields to override, e.g.
    {"motion_path": ..., "motion_index": 3} for the ProtoMotions tracker. walk: (forward, turn) stick
    values in -1..1 held for the whole run, for the locomotion policies that read a joystick (ASAP: 1 =
    0.5 m/s); the first step also presses Left, ASAP's stand/walk toggle."""
    cfg = ConfigManager(config_name=config).get_cfg()
    update = {"env": cfg.env.model_copy(update={"env_type": "StageEnv"}),
              "ctrl": [c for c in cfg.ctrl if c.ctrl_type not in ("KeyboardCtrl", "JoystickCtrl")]}  # no person here
    if policy:
        update["policy"] = policy_cfg(cfg.robot, policy)
    if policy_set:
        update["policy"] = update.get("policy", cfg.policy).model_copy(update=policy_set)
    cfg = cfg.model_copy(update=update)
    StageEnv.stage = stage
    pipe = getattr(robojudo.pipeline, cfg.pipeline_type)(cfg=cfg)
    if walk:  # a scripted joystick in place of a person
        get, n = pipe.ctrl_manager.get_ctrl_data, [0]

        def scripted(env_data):
            cd = get(env_data)
            cd["JoystickCtrl"] = {"axes": {"LeftX": 0.0, "LeftY": walk[0], "RightX": walk[1], "RightY": 0.0},
                                  "button_event": [{"type": "button", "pressed": True, "name": "Left"}] * (n[0] == 0)}
            n[0] += 1
            return cd
        pipe.ctrl_manager.get_ctrl_data = scripted
    m, d = pipe.env.model, pipe.env.data
    w, h = (int(v) for v in size.split("x"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(pipe.freq), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", out],
                           stdin=subprocess.PIPE)
    renderer, cam = mujoco.Renderer(m, h, w), mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth, cam.lookat[:] = 3.2, -12.0, 150.0, d.qpos[:3]
    z_min, steps, xy0 = 9.0, 0, d.qpos[:2].copy()
    inner = pipe._inner_policy() if hasattr(pipe, "_inner_policy") else None
    for steps in range(1, round(seconds * pipe.freq) + 1):
        pipe.step()
        # Stop when the clip ends: RoboJuDo then blends from its last frame back to its first pose
        # over 5 s (the G1 fell 2-4 s into that blend after Jump, Violin and Waltz, 12/15; after Jump
        # also with RoboJuDo's own G1 model file), or a tracker switches to holding its default pose.
        if getattr(pipe, "_blend_out_active", False) or getattr(inner, "_default_pose_mode", False):
            break
        cam.lookat[:] += 0.05 * (d.qpos[:3] - cam.lookat)  # follow the pelvis, smoothed
        renderer.update_scene(d, cam)
        enc.stdin.write(renderer.render().tobytes())
        z_min = min(z_min, float(d.qpos[2]))
    enc.stdin.close()
    enc.wait()
    return {"video": out, "seconds": round(steps / pipe.freq, 2), "pelvis_z_min": round(z_min, 3),
            "moved_m": round(float(((d.qpos[:2] - xy0) ** 2).sum() ** 0.5), 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="g1_beyondmimic", help="a RoboJuDo config name (--list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stage", default="floor")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--out", default="runs/robojudo.mp4")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a policy setting, e.g. --set motion_path=/abs/clip.pt --set motion_index=3")
    ap.add_argument("--walk", default=None, metavar="FORWARD,TURN", help="hold the joystick, e.g. 0.8,0.1")
    a = ap.parse_args()
    sets = dict(kv.split("=", 1) for kv in a.set)
    for k, v in sets.items():
        try:
            sets[k] = json.loads(v)
        except ValueError:
            pass  # a plain string, e.g. a path
    if a.list:
        from robojudo.config import cfg_registry
        print("\n".join(sorted(cfg_registry.types)))
    else:
        walk = [float(v) for v in a.walk.split(",")] + [0.0] if a.walk else None
        print(run(a.config, a.stage, a.policy, a.seconds, a.out, a.size, sets, walk))
