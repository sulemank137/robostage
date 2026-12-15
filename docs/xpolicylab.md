# XPolicyLab plugin: VLAs and other manipulation policies on the G1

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

## Recording G1 data in XPolicyLab's format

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
