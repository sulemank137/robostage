# RoboStage

A humanoid simulation playground in MuJoCo. Robots, stages, controllers, navigators, skills and the
orchestrator are plugins: install a package that declares them and RoboStage can use them.
Claude orchestrates: it plans a task and hands each step to the model built for it.

```bash
python -m robostage.registry      # what is installed (here with the RoboJuDo and XPolicyLab plugins below)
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
G1 manipulation data, below) and `kitchen` (the mission below, SONIC's G1). Planned: training
XPolicyLab policies on the recorded G1 data, more orchestrators behind the same tools (other
frontier and open models), and a real-G1 plugin that runs the same task code on the robot for
paired sim/real results; then a dance stage and a skill-building pipeline (motion clip -> retarget
-> BeyondMimic training -> a new skill).

## RoboJuDo plugin: other humanoids, whole-body policies

`plugins/robojudo` is a separate package (`robostage-robojudo`) and the worked example of a plugin.
It runs the robots and policies of [RoboJuDo](https://github.com/HansZ8/RoboJuDo) on a RoboStage
stage, offscreen, and writes a video. Its environment is RoboJuDo's own MuJoCo environment (same PD
loop and physics) on the stage's model instead of the robot file, without the viewer window: the
same 6 s jump run gave the same lowest pelvis height, 0.084 m, either way. RoboJuDo is not vendored;
install it from its repo.

```bash
git clone https://github.com/HansZ8/RoboJuDo third_party/RoboJuDo
pip install -e third_party/RoboJuDo
(cd third_party/RoboJuDo && git submodule update --init third_party/mujoco_viewer && python submodule_install.py)
pip install --no-deps -e plugins/robojudo

python -m robostage_robojudo --list                      # RoboJuDo configs: one robot + one policy each
MUJOCO_GL=egl python -m robostage_robojudo g1_beyondmimic --policy Dance_wose --seconds 40 --out runs/robojudo/dance.mp4
MUJOCO_GL=egl python -m robostage_robojudo g1_asap_loco --walk 1.0,0 --seconds 14  # stick FORWARD,TURN held
MUJOCO_GL=egl python -m robostage_robojudo h1 --seconds 10                       # swap the humanoid
MUJOCO_GL=egl python -m robostage_robojudo g1_protomotions_tracker \
    --set motion_path=$PWD/third_party/RoboJuDo/assets/motions/g1/g1_bones_seed_mini.pt --set motion_index=1
MUJOCO_GL=egl python plugins/robojudo/check_robojudo.py  # G1 jump clip to the end, ASAP walk, H1 stand, ~1 min
```

`--policy` picks another model of the same family by name and takes its settings (state estimator
or not, clip length) from whichever RoboJuDo config uses it. A run stops when its motion clip ends:
after a clip RoboJuDo blends back to the clip's first pose over 5 s, and the G1 fell 2-4 s into
that blend after Jump, Violin and Waltz (after Jump also with RoboJuDo's own G1 model file).

What ran on the floor stage (12/15, CPU, ~200 policy steps a second offscreen):

| Config | Robot | Policy | Result |
|---|---|---|---|
| `g1_beyondmimic --policy Dance_wose` | G1 | BeyondMimic | 40 s (the clip has no set end), lowest pelvis 0.58 m |
| `g1_beyondmimic --policy Waltz` | G1 | BeyondMimic | clip played to its end, 17.0 s, lowest pelvis 0.75 m |
| `g1_beyondmimic --policy Violin` | G1 | BeyondMimic | 10.0 s, 0.78 m |
| `g1_beyondmimic` (Jump_wose) | G1 | BeyondMimic | 2.8 s, 0.72 m |
| `g1_asap` | G1 | ASAP | 4.0 s, 0.56 m |
| `g1_asap_loco --walk 1.0,0` | G1 | ASAP locomotion, scripted joystick | 14 s, 3.9 m forward, 0.70 m |
| `g1_protomotions_tracker`, motion 1 | G1 | ProtoMotions tracker | 8.7 s, 0.72 m |
| `g1` | G1 | Unitree locomotion, standing (not tried with `--walk`) | 10 s, 0.76 m |
| `h1` | H1 | Unitree locomotion, standing | 10 s, 1.00 m |

Not running yet: `g1_twist` (RoboJuDo feeds TWIST from a live teleop stream over redis, not a
clip), and `g1_h2h`, `h1_h2h`, `g1_kungfubot2` (they need RoboJuDo's optional `phc` submodule,
whose licence GitHub cannot identify; not installed until it is checked). RoboJuDo lists a Fourier
GR1T1 too, but its repo ships no GR1 model file. The plugin's environment needs the robot to be
the stage's only jointed body, so it runs on `floor`, not yet in the kitchen with its boxes.

## XPolicyLab plugin: VLAs and other manipulation policies on the G1

`plugins/xpolicylab` (`robostage-xpolicylab`) runs policies from
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) on RoboStage's G1. XPolicyLab wraps 50+
manipulation policies (pi0.5, GR00T N1.7, SmolVLA, OpenVLA-OFT, ...) behind one websocket policy
server and is the policy side of the [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)
benchmark. RoboStage is the environment side of the same protocol: each policy's own
`deploy.eval_one_episode` runs the episode against `G1Env`, as it does against RoboDojo's simulator.

- Observation: three 640x480 RGB cameras and both arms' 7 joint angles, in XPolicyLab's standard
  format. `cam_head` is the G1's stock head D435 where Unitree's G1 URDF mounts it (looking down at
  the hands); `cam_left_wrist` / `cam_right_wrist` are D405-like wrist cameras at an assumed mount
  (on each wrist, looking along the fingers), not one measured on a real robot.
- Gripper: this G1 has no fingers; it holds a box between its palms. Each gripper value is that
  squeeze, 0 (open) to 1 (12 N per palm); the two palms squeeze together.
- Action: 14 arm joint targets per 30 Hz step (`joint` actions; `ee` poses are not wired yet).
  SONIC keeps the legs balancing while the arms follow the targets, rate-limited to 2 rad/s.
- XPolicyLab's checkpoints are trained on arms (Piper, ARX X5, Franka, ...), not on the G1. The
  plugin runs any of them on the G1 and is the path to fine-tune them on G1 data; it does not make
  an arm checkpoint work on a humanoid.

XPolicyLab is not vendored. It looks up robots in an `env_cfg/` folder next to its checkout; the
plugin links its own there (`robostage_g1`: 2 arms x 7 joints, 1 gripper value each) and leaves an
existing one (a RoboDojo workspace) alone, asking you to add the entry.

```bash
git clone --depth 1 https://github.com/XPolicyLab/XPolicyLab third_party/XPolicyLab
pip install --no-deps -e plugins/xpolicylab && pip install "websockets>=14" msgpack msgpack-numpy pydantic h5py

python -m robostage_xpolicylab serve demo_policy --port 8765      # a policy server; --python <its env's python>
MUJOCO_GL=egl python -m robostage_xpolicylab run demo_policy --url ws://localhost:8765 \
    --instruction "hold both arms down" --seconds 5 --out runs/xpolicylab/demo.mp4
MUJOCO_GL=egl python plugins/xpolicylab/check_xpolicylab.py      # end to end with demo_policy, ~1 min
```

The check (12/15): XPolicyLab's `demo_policy` server answers each observation with zero joint
targets in 2-step chunks; over 3 s the G1 sent 90 observations, got 45 action chunks, stayed up
(pelvis 0.786 m) and its arms reached the targets. It then records one episode (below), reads it
back with XPolicyLab's own loaders and replays it.

### Recording G1 data in XPolicyLab's format

```bash
MUJOCO_GL=egl python -m robostage_xpolicylab record --episodes 50 --video runs/xpolicylab/lift_ep0.mp4
MUJOCO_GL=egl python -m robostage_xpolicylab replay third_party/data/RoboStage/lift_box/robostage_g1/data/episode_0000000.hdf5
```

The task, on the `table` stage: the G1 stands at a 72 cm table and lifts an 18 x 26 x 18 cm, 0.4 kg
box with both palms ("lift the box off the table with both hands"). The box is placed at random,
x 0.37-0.43 m, y +-5 cm, turned +-15 degrees. A scripted expert solves it with inverse kinematics
(palms above the box, down beside it, onto its sides, squeeze, lift 12 cm, hold; 8 s, 240 steps at
30 Hz) and sends every action through `G1Env`, the same path a policy's actions take. An episode
is saved only if the box rose 6 cm or more and leans less than 15 degrees.

Each episode is one HDF5 file in XPolicyLab's trajectory format, where its policies' data scripts
look for it (`data/<bench>/<task>/robostage_g1/data/episode_NNNNNNN.hdf5` next to the checkout):
JPEG frames of the three cameras (XPolicyLab's own encoder) with their intrinsics, per-step arm
joint angles and gripper values in `state/`, the targets sent at each step in `action/`, and the
pelvis pose.

Recorded 12/15 (seed 0): 50 episodes saved from 57 tries in 465 s, 1.6 GB. Saved lifts were
7.1-10.0 cm with the box leaning at most 4.1 degrees; the G1 never fell. The 7 misses left the box
on the table (it rose at most 1.4 cm), all with the box turned 11-15 degrees clockwise. Checks on
the files: XPolicyLab's `load_hdf5` and `pack_robot_state` give 240 x 16 state and action arrays
(7 joints and 1 gripper value per arm); its ACT data script (`policy/ACT/detr/process_data.py`)
converted two episodes with all three cameras; replaying an episode's actions lifts the box
0.0896 m, as recorded.

Not covered yet: no policy has been trained on this data; the G1 stands still (XPolicyLab policies
output arm and gripper actions only, so a pick from the floor, which needs a squat and steps, is
not recorded); the expert is scripted, so all episodes share one style of motion.

## The kitchen mission: Claude orchestrates, NVIDIA models do the work

A Unitree G1 humanoid gets one sentence ("Two grocery delivery boxes were left on the kitchen
floor. Bring both to the fridge and set them down side by side in front of it. Then go to the
coffee machine.") and carries it out in a simulated RoboCasa kitchen.

Claude is the orchestrator. It never drives a joint. From the robot's head camera and a one-line
localization readout it writes a plan, assigns every step to one of three models, calls them one
step at a time, checks the camera after each call and corrects or re-plans when a model falls short:

| Model | Does | Tools Claude calls | Runs |
|---|---|---|---|
| Claude (`claude-opus-5-5`, Anthropic API) | plans, assigns, checks, corrects | `plan`, `look` | Anthropic API |
| NVIDIA Alpamayo 2 Edge for Robotics | vision-language navigation: chest-camera frames + instruction -> 8 waypoints, until it decides it has arrived | `navigate("Walk to the coffee machine.")` | local GPU (8 GB is enough) |
| NVIDIA GEAR-SONIC (planner + tracker, ONNX) | whole-body control: 29 joint targets at 50 Hz, balance in every move; walk, turn, sidestep, squat | `turn`, `walk`, `sidestep` | local CPU |
| Grasp skill (this repo, on SONIC's squat) | arm IK + palm-force control: squat, press a box between both palms, lift, set down | `pick_up_box`, `put_down_box` | local CPU |

The world is a RoboCasa kitchen in MuJoCo, with the robosuite robot swapped for SONIC's G1.

`plan` takes the steps with one model each. Every other call names the step it serves, so a run's
log (`events.jsonl`) shows which model did what for which step, and the film draws the plan board
from it.

This is a research demo, in simulation only. Two shortcuts read the simulator where a real robot
would use its sensors: `pick_up_box` / `put_down_box` take the box's pose from it, and the
localization line (distance and bearing to the fridge, coffee machine and stove fronts after every
call) stands in for the G1's lidar map. Claude decides when to call what, from the head camera and
that line.

The grip is physical. The 29-DoF G1 has rubber hands without fingers, so it holds a box the way a
person carries one with flat hands: each palm presses one side with a commanded force (12 N; 12-15 N
measured) and contact friction (palm pads 1.5, cardboard 1.0) holds the 0.4 kg box. Nothing attaches
it. It can slip, and a bump can knock it out of the hands; the agent checks after every move and
tells Claude when that happens.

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

Each run writes `events.jsonl` (the plan, Claude's notes, every tool call with its plan step and
result, each Alpamayo prediction with its waypoints, usage and cost), `states.npy` and `forces.npy`
(simulation state and each palm's force on the box, per recorded frame), `nav/` (what Alpamayo saw
for each prediction) and `frames/` (`c*.jpg` live camera, `h*.jpg` head camera).

To re-render a run from any camera, with Alpamayo's predicted path drawn on the floor:

```bash
MUJOCO_GL=egl python -m robostage.render_chase runs/mission --size 960x600 \
    --close A-B,C-D --reveal E-F          # box close-ups and wide shots over these frame ranges
python -m robostage.compose runs/mission -o run.mp4                # quick captioned cut
```

The LinkedIn film was cut from those renders with a separate compositor that is not part of this
repository.

## The runs behind the video

Seven runs of the mission above, same start, on 12/15. Each failure led to the fix in the right
column; the video is run m6, and m7 re-ran the mission after the rename.

| Run | What happened | Fix |
|---|---|---|
| m1 | Claude never called `navigate`; after the first put-down, `pick_up_box` re-picked that box instead of the one Claude faced | box choice weighs bearing at 2 m per radian; 1 m reach; refusals say how far the box is |
| m2 | both boxes set down upright, then Claude called `navigate` facing one of them; Alpamayo walked through both and the robot fell | `navigate` refuses with a box within 0.8 m ahead; the prompt says to face the goal first |
| m3 | a knee bump in the squat pushed the second box 0.58 m into the wall, onto its side | the squat stops instead of shuffling after a box pushed more than 12 cm |
| m4 | the same bump, 0.54 m, box on its side | box centre of mass at 0.13 m (tips at 35 degrees instead of 20) |
| m5 | the first pick worked; carrying that box out of the alcove, Claude lost the fridge and a counter knocked the box out of the hands (it stood, and Claude picked it up again) | localization line after every call |
| m6 | both boxes upright, side by side 0.56 m apart in front of the fridge; Alpamayo stopped off target at the coffee machine and Claude lined the robot up with GEAR-SONIC. 25 Claude turns, 21 hand-offs (Alpamayo x2, GEAR-SONIC x15, grasp skill x4), 125 s simulated, $0.28 of Claude at list price | - |
| m7 | after the rename to RoboStage, a knee touch in the squat knocked the first box Claude tried onto its side (0.8 m/s); the arms then stayed in the reach pose, the torso bent about 35 degrees, and Claude stopped and reported it. $0.11 | a failed pick now stands up and lowers the arms (`check_pick.py --fail-grip`). The knee touch itself is still open: it did not happen from m7's start pose on a flat floor |

## How it fits together

- `robostage/kitchen.py` builds a RoboCasa kitchen env, takes its MJCF, removes the robosuite
  robot and attaches SONIC's `g1_29dof.xml`. RoboCasa's collision geoms (group 0) are hidden in
  every render; textures are capped at 1024 px so the kitchen and Alpamayo share an 8 GB GPU.
- `robostage/body.py` runs the SONIC planner + tracker loop from Alpamayo's evaluation code
  (`vlnce_eval.g1`) on the G1's slice of the kitchen state.
- `robostage/nav.py` sends nav-camera frames to the Alpamayo server and follows the first four
  moving segments of each prediction (NVIDIA's rule); a prediction with no movement is STOP.
- The nav camera is the camera Alpamayo was trained with (level, 120 degrees, 0.88 m). Claude
  and the video use the G1 head camera pose from NVIDIA's D455 hand-eye calibration.
- `robostage/agent.py` is a plain Messages API tool loop (adaptive thinking, prompt caching: each
  turn re-sends the whole episode with its images). Every tool returns the new head-camera image
  plus the localization line, and Claude decides the next step from them. Without that line (run
  m5) Claude lost the fridge after backing a box out of an alcove, with the box blocking the lower
  half of the view, and walked the box into a counter. Action tools are refused until `plan` has been called.
  `pick_up_box` takes the box most straight ahead within 1 m (2 m of distance per radian of
  bearing): at 0.5 m per radian, run m1 re-picked the box it had already set down 35 degrees to the
  right instead of the one Claude faced. Its 1 m reach leaves the walk up to a box to Alpamayo.
- `robostage/skills.py` is the pick and place. Things that cost time to find out (sweeps run with
  `check_pick.py`, dates 12/14-12/15):
  - SONIC's squat (LocomotionMode 4) needs a zero `movement_direction`, or it walks off at about
    0.4 m/s (`body.Planner`). `Cmd.height` sets the squat's pelvis height.
  - Pick geometry: stand 0.34 m from the box centre, squat to a 0.52 m pelvis, grip 90 % up the
    box. That picked 6/6 in a 3-approach x 2-heading sweep; the earlier 0.30 m + full squat picked
    3/6, because the knee shoved the box over while SONIC squared the feet in the squat.
  - Stand still 1.5 s before each squat. After a straight walk-in the feet stay staggered and the
    squat opened with a step that kicked the box. The head-on pick that failed without the pause
    passes with it; in a 16-start head-on sweep one start still kicked it during the walk-in.
  - The palms press a force, not a position: ArmPD adds J^T F along each palm normal plus half the
    box's weight, on top of joint PD and gravity compensation. 30 N twisted the 5 N m wrists; 12 N
    holds. With MuJoCo's default pyramidal cone the box crept 13 cm through the palms over a carry;
    elliptic cones with `impratio` 10 (`scene.py`) cut that to under 1 cm.
  - While holding, the arm IK keeps the palms' pitch too (roll weight 0.4). At 0.1 the hands tipped
    forward on the lift, the box leaned 10-16 degrees by the put-down, landed on one edge and fell
    over; at 0.4 it leans 3-8 degrees and stood upright 8/8.
  - Putting down, the squat stops with the box about 4 cm above the floor (a fixed full squat drove
    it into the floor and tipped it), the arms lower it the rest of the way, the squeeze ramps to
    zero, and the hands open sideways and back away.
  - After every `turn`, `walk` and `sidestep` with the box, `holding()` checks it is still off the
    floor and pressed by both palms. In run p2 the fridge door knocked it out during a turn and the
    put-down still reported success; now the tool result tells Claude, and the prompt tells it to
    back away from furniture before turning (the box's far corner is 0.53 m from the pelvis,
    measured; the prompt says 0.7 m, for margin).
  - While the robot carries the box, the box blocks Alpamayo's chest-height nav camera, so
    `navigate` refuses and Claude steers with `turn`, `walk` and `sidestep`.
  - `navigate` also refuses to start with a box on the floor within 0.8 m straight ahead (read from
    the simulator, standing in for a depth check). In run m2 Claude called it right after a
    put-down, still facing the box, with the coffee machine behind the robot; Alpamayo walked
    forward through both boxes and the robot fell. The prompt now also says to face the goal first.
  - The box (0.18 x 0.26 x 0.50 m, 0.4 kg) has its centre of mass 0.13 m above the floor, like a
    grocery box with the contents settled at the bottom. At mid-height it tipped at 20 degrees of
    lean, and in runs m3 and m4 a knee bump in the squat pushed box B 0.5 m and laid it on its side.
    At 0.13 m it tips at 35 degrees. Flat-floor check after the change: 8/8 starts picked, carried
    and set down upright (2-7 degrees of lean in the palms), including one that had failed before.
  - The squat never chases a pushed box: if the box has moved more than 12 cm since the pick
    began, `pick_box` stands up and gives up instead of shuffling forward. SONIC's smallest step
    is about 0.2 m, so a 3 cm "shuffle" became a 0.3 m lurch into the box (run m2).
  - Limits: the left knee grazes the box in most squats at the 0.34 m stand-off, and a pick can
    still fail on a bump; the tool says how far the box was pushed and whether it still stands, and
    Claude retries.
- SONIC keeps stepping after the stop command and ignores small heading errors. `turn` is closed
  loop: it commands 1.25x what is left (at least 25 degrees), settles and retries until within
  4 degrees (measured +90 -> +90.2, -100 -> -100.3, +25 -> +22.7). `walk` goes at 0.35 m/s and
  stops commanding up to 0.15 m early (0.08 m backing up, half the distance for short moves); moves
  of 0.2-1 m land within about 0.1 m, shorter ones barely move. `sidestep` strafes with the heading
  held; 0.2-0.5 m land within about 0.1 m while holding the box.
- `check_pick.py` is the regression check on a flat floor: walk up, pick up, carry 1 m and a 90
  degree turn, put down upright. It prints the palm forces, the slip and tilt of the box in the
  palms, and any bump before the grip (speed, which link, the stance). `--fail-grip` makes the
  grip fail and checks the robot ends standing with its arms back down.
- `render_chase.py` re-renders a run from `states.npy` with a robot camera chosen offline (clear of
  counters, front three-quarter, one smooth path, pulled in front of anything the smoothing swung it
  through). Clearance rays start at the pelvis and at knee height, with the robot and the boxes
  taken out of the ray's geom groups; rays started 0.55 m out (to clear the robot) jumped over a
  counter the robot stood 0.47 m from, and in run m6 the camera went behind the hidden wall with the
  stove in front of the robot. It draws Alpamayo's latest predicted waypoints on the floor while it
  drives, and renders close-ups on the box being handled (`--close`) and wide shots after put-downs
  (`--reveal`).
  `replay.py` re-runs a recorded episode's tool calls without Claude, for runs made before the agent
  saved states; replays drift (ONNX threads, GPU), so it stops at the first mismatch.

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
