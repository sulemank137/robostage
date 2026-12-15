"""Check: on RoboStage's floor stage, RoboJuDo's G1 plays its BeyondMimic jump clip to the end
(2.8 s) without falling and the run stops there, a clip picked by name (--policy Dance_wose) runs,
ASAP's locomotion policy walks the G1 forward on a scripted joystick (--walk), and its H1 stands.
    MUJOCO_GL=egl python plugins/robojudo/check_robojudo.py      # ~1 min on a CPU
"""
from robostage_robojudo import run

g1 = run("g1_beyondmimic", seconds=10, out="runs/robojudo/check_g1_jump.mp4", size="640x360")
assert g1["seconds"] < 3 and g1["pelvis_z_min"] > 0.6, f"G1 jump: {g1}"
dance = run("g1_beyondmimic", policy="Dance_wose", seconds=2, out="runs/robojudo/check_g1_dance.mp4",
            size="640x360")
assert dance["pelvis_z_min"] > 0.6, f"G1 dance: {dance}"
walk = run("g1_asap_loco", seconds=8, out="runs/robojudo/check_g1_walk.mp4", size="640x360", walk=(1.0, 0.0))
assert walk["moved_m"] > 1.5 and walk["pelvis_z_min"] > 0.6, f"G1 walk: {walk}"
h1 = run("h1", seconds=4, out="runs/robojudo/check_h1.mp4", size="640x360")
assert h1["pelvis_z_min"] > 0.9, f"H1 stand: {h1}"
print("OK", g1, dance, walk, h1)
