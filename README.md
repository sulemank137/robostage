# RoboStage

A task harness for humanoid robots, in MuJoCo simulation. A frontier model plans and checks; faster
models move the body. In the kitchen mission Claude turns one sentence into a plan and hands each
step to the model built for it: NVIDIA Alpamayo 2 navigates, NVIDIA GEAR-SONIC drives the whole body
(29 joint targets at 50 Hz) and a grasp skill picks up and sets down. In run m6 a Claude decision
took 4.0 s (median of 24), far too slow to drive the joints itself.

Most of the work is the harness around the models. Action tools are refused until there is a plan,
and a refusal says why. Every tool returns the head-camera image and a localization line, a holding
check runs after every move with a box, and a failed pick stands the robot back up. Most of these
rules came from a run that failed ([the runs](docs/kitchen_mission.md#the-runs-behind-the-video)).

Robots, stages, controllers, navigators, skills and the orchestrator are plugins: install a package
that declares them and RoboStage can use them.

![The G1 sets the second grocery box down beside the first, in front of the fridge](docs/kitchen_m6.webp)

*Run m6, 2x speed: the G1 picks up the second grocery box and sets it down beside the first, in
front of the fridge. Re-rendered from the run's saved states with `robostage.render_chase`.*

## What runs today

- **[The kitchen mission](docs/kitchen_mission.md).** A G1 gets one sentence (bring two grocery
  boxes to the fridge, then go to the coffee machine) in a RoboCasa kitchen. Claude plans and
  checks; NVIDIA Alpamayo 2 Edge for Robotics navigates, NVIDIA GEAR-SONIC drives the whole body
  and this repo's grasp skill picks up and sets down. Run m6: both boxes upright, side by side
  0.56 m apart in front of the fridge; 25 Claude turns, 21 hand-offs, 125 s simulated, $0.28 of
  Claude at list price.
- **[RoboJuDo plugin](docs/robojudo.md).** Community whole-body policies (BeyondMimic, ASAP,
  ProtoMotions, Unitree locomotion) on the G1 and the H1, on the `floor` stage. ASAP's locomotion
  policy walks the G1 3.9 m in 14 s from a scripted joystick.
- **[XPolicyLab plugin](docs/xpolicylab.md).** Runs XPolicyLab's manipulation policies (pi0.5,
  GR00T N1.7, SmolVLA, ...) on the G1's arms through each policy's own episode code, and records G1
  episodes in XPolicyLab's format: 50 two-handed box lifts on the `table` stage, 1.6 GB. Its
  checkpoints are trained on arm robots, so this is the path to fine-tuning on G1 data, not a
  ready G1 policy.

Simulation only, a research demo. The Alpamayo weights are non-commercial ([Licences](#licences)).

## Plugins

```bash
python -m robostage.registry      # what is installed (here with the RoboJuDo and XPolicyLab plugins)
```

```
robots        g1 (robostage.scene:attach_g1)  robojudo_g1 (robostage_robojudo:attach_g1)  robojudo_h1 (robostage_robojudo:attach_h1)
stages        floor (robostage.floor:build)  kitchen (robostage.kitchen:build)  table (robostage.floor:table)
controllers   robojudo (robostage_robojudo:run)  sonic (robostage.body:G1Body)
navigators    alpamayo (robostage.nav:Navigator)
skills        grasp (robostage.skills)  xpolicylab (robostage_xpolicylab:run)
orchestrators claude (robostage.agent:run)
```

A plugin package adds its own entry points under the same groups in its `pyproject.toml`, for
example `[project.entry-points."robostage.stages"]` / `dance_floor = "my_package.stage:build"`;
`robostage.registry.load("stages", "dance_floor")` returns it.

Stages today: `floor` (empty, any robot), `table` (the floor with a table and a box, for recording
G1 manipulation data) and `kitchen` (the mission, SONIC's G1).

## Setup

Python 3.11 env for the simulation, plus Alpamayo's own Python 3.12 env (its pins conflict with
RoboCasa's). `setup_env.sh` clones robosuite, RoboCasa and Alpamayo at the commits this was built
on:

`pip install -e .` on its own is not enough: the G1 body is built on `vlnce_eval`, the evaluation
package inside the Alpamayo checkout, and the script installs it. MuJoCo is pinned to 3.3.1, the
version every number here was measured on (4.x fails at the floor stage's lights). Checked 12/15
from a clean clone into a new conda env: the script takes about 2 minutes and `check_pick.py` passes.

```bash
./setup_env.sh                                   # conda env robostage
conda activate robostage
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets --type tex tex_generative fixtures_lw objs_lw

cd third_party/alpamayo2-edge-robotics            # Alpamayo, per its README
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --extra flash
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('nvidia/Alpamayo2-Edge-Robotics', revision='633166207f038c0f2f986b98bb2237e081f07c0d', local_dir='.work/Alpamayo2-Edge-Robotics')"
```

SONIC: clone https://github.com/NVlabs/GR00T-WholeBodyControl to `~/GR00T-WholeBodyControl`
(or set `SONIC_ROOT`) and download `planner_sonic.onnx`, `model_encoder.onnx`,
`model_decoder.onnx` from https://huggingface.co/nvidia/GEAR-SONIC (revision
`6733128a3d8a523b1418b06bca3cdf61c8b0987f`, the one Alpamayo pins; set `SONIC_WEIGHTS`).

Claude: `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Run

```bash
# terminal 1
third_party/alpamayo2-edge-robotics/.venv/bin/python -m robostage.alpamayo_server \
    third_party/alpamayo2-edge-robotics/.work/Alpamayo2-Edge-Robotics
# terminal 2: the mission in the video (kitchen layout 52, style 3; x, y, yaw in the kitchen frame)
MUJOCO_GL=egl python -m robostage.agent "Two grocery delivery boxes were left on the kitchen floor. \
    Bring both to the fridge and set them down side by side in front of it. Then go to the coffee machine." \
    --parcel 1.85,-1.45,1.5708 --parcel 1.0,-3.3,0 --start=2.35,-3.3,2.0944 --out runs/mission
# any task, any RoboCasa layout
MUJOCO_GL=egl python -m robostage.agent "Go to the coffee machine." --layout 52 --style 3
```

What a run writes, how to re-render it from any camera, the seven runs behind the video and how the
pieces fit together: [docs/kitchen_mission.md](docs/kitchen_mission.md).

## Contributing

Plugins, fixes for the open problems and new guards are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).

## Licences

Nothing below is redistributed in this repository; each part is downloaded from its source under
its own licence.

| Part | Licence |
|---|---|
| This repository's code | Apache-2.0 (LICENSE, NOTICE) |
| Alpamayo 2 Edge for Robotics code | Apache-2.0 |
| Alpamayo 2 Edge for Robotics weights | NVIDIA OneWay Noncommercial License: non-commercial, academic research only |
| Alpamayo G1 sample data (not used here) | CC BY-NC-SA 4.0 |
| GEAR-SONIC code / weights | Apache-2.0 / NVIDIA Open Model License |
| RoboCasa code / assets | MIT / CC BY 4.0 (credit: RoboCasa, UT Austin; RoboCasa365) |
| robosuite | MIT |
| MuJoCo | Apache-2.0 |
| Unitree G1 MJCF + meshes | loaded from your GR00T-WholeBodyControl checkout (`gear_sonic_deploy/g1`), not included here. Unitree's own G1 model repos (unitree_mujoco, unitree_ros) are BSD-3-Clause; SONIC's notices do not list the file separately. The head D435 mount pose (`g1/ego`) is copied from Unitree's `g1_29dof.urdf` (BSD-3-Clause). |
| Claude | Anthropic API, Anthropic commercial terms |
| RoboJuDo (optional plugin, installed separately) | CC BY 4.0 (its LICENSE file; the README badge reads CC BY 4.0 but links to CC BY-NC 4.0) |
| Policy and motion files shipped inside RoboJuDo | no per-file licence. Code they come from: BeyondMimic MIT, ASAP MIT, ProtoMotions Apache-2.0, Unitree rl_gym BSD-3-Clause. Checked 12/15: the ASAP locomotion model (`model_6600.onnx`) is the same file as in the ASAP repo (MIT); the Unitree `policy_lstm_1.pt` is not the file Unitree publishes in unitree_rl_gym, so its origin is unconfirmed; the BeyondMimic `Dance_wose` clip tracks a LAFAN1 motion (Ubisoft La Forge, CC BY-NC-ND 4.0: non-commercial, no derivatives). Not redistributed here; check each source before any commercial use |
| mujoco-python-viewer (installed by RoboJuDo) | BSD-2-Clause |
| XPolicyLab (optional plugin, installed separately) | Apache-2.0 (its LICENSE file) |
| Policies served through XPolicyLab | each policy's own upstream code and checkpoint licence, which differ; check each before use |

Because of the Alpamayo weights licence, this demo is for non-commercial research use.
