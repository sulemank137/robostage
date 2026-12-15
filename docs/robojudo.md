# RoboJuDo plugin: other humanoids, whole-body policies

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
